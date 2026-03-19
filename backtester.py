"""Backtesting Engine — Ultra Advanced.

Walk-forward analysis, Monte Carlo simulation, realistic binary-options
outcome model (expiry-based), slippage modeling, spread deduction,
risk-of-ruin calculation, out-of-sample validation, and confidence intervals.
"""

import time
import random
import math
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import config
from candle_builder import CandleBuilder, MultiTimeframeCandleBuilder, Candle


@dataclass
class BacktestTrade:
    """A simulated trade from backtesting."""
    index: int
    timestamp: float
    direction: str
    entry_price: float
    exit_price: float
    result: str          # "WIN" / "LOSS" / "TIE"
    score: float
    quality: str
    confluence: int
    pnl: float = 0.0
    expiry_candles: int = 1
    slippage: float = 0.0
    spread_cost: float = 0.0


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo equity simulation."""
    median_final_equity: float = 0.0
    p5_final_equity: float = 0.0       # 5th percentile (worst case)
    p95_final_equity: float = 0.0      # 95th percentile (best case)
    prob_profit: float = 0.0           # probability of ending in profit
    prob_ruin: float = 0.0             # probability of ruin (balance < 10% start)
    median_max_drawdown: float = 0.0
    worst_drawdown: float = 0.0
    best_final: float = 0.0
    worst_final: float = 0.0


@dataclass
class WalkForwardResult:
    """Results from walk-forward analysis."""
    folds: int = 0
    in_sample_wr: list = field(default_factory=list)
    out_of_sample_wr: list = field(default_factory=list)
    avg_is_wr: float = 0.0
    avg_oos_wr: float = 0.0
    oos_degradation: float = 0.0       # how much worse OOS is vs IS
    is_robust: bool = False            # OOS degradation < 10%


@dataclass
class BacktestResult:
    """Comprehensive backtest results."""
    total_signals: int = 0
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    avg_score: float = 0.0
    best_trade_pnl: float = 0.0
    worst_trade_pnl: float = 0.0
    profit_factor: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0         # penalizes only downside volatility
    calmar_ratio: float = 0.0          # return / max drawdown
    expectancy: float = 0.0            # avg PnL per trade
    risk_of_ruin: float = 0.0          # probability of losing entire balance
    total_spread_cost: float = 0.0
    total_slippage_cost: float = 0.0
    confidence_95_lower: float = 0.0   # 95% CI lower bound for win rate
    confidence_95_upper: float = 0.0   # 95% CI upper bound for win rate
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)
    hourly_stats: dict = field(default_factory=dict)
    quality_stats: dict = field(default_factory=dict)
    regime_stats: dict = field(default_factory=dict)
    direction_stats: dict = field(default_factory=dict)
    monte_carlo: MonteCarloResult = field(default_factory=MonteCarloResult)
    walk_forward: WalkForwardResult = field(default_factory=WalkForwardResult)


class Backtester:
    """Ultra-advanced backtesting engine."""

    def __init__(self, initial_balance: float = 1000.0, trade_amount: float = 10.0,
                 payout_pct: float = 0.80, spread_pips: float = 1.0,
                 slippage_pips: float = 0.5, expiry_candles: int = 1,
                 monte_carlo_runs: int = 1000):
        self._initial_balance = initial_balance
        self._trade_amount = trade_amount
        self._payout_pct = payout_pct
        self._spread_pips = spread_pips
        self._slippage_pips = slippage_pips
        self._expiry_candles = max(1, expiry_candles)
        self._mc_runs = monte_carlo_runs

    def run(self, candles: list[Candle], timeframe_seconds: int = 60,
            walk_forward: bool = True) -> BacktestResult:
        """Run full backtest with walk-forward and Monte Carlo.

        Args:
            candles: Historical candle data
            timeframe_seconds: Candle timeframe in seconds
            walk_forward: Enable walk-forward analysis (slower but more accurate)
        """
        min_needed = config.MIN_CANDLES_FOR_ANALYSIS + self._expiry_candles + 10
        if len(candles) < min_needed:
            print(f"[BACKTEST] Not enough candles ({len(candles)}), need {min_needed}")
            return BacktestResult()

        # Run the base backtest
        result = self._run_backtest(candles, timeframe_seconds)

        # Walk-forward analysis
        if walk_forward and len(candles) > min_needed * 3:
            result.walk_forward = self._walk_forward_analysis(
                candles, timeframe_seconds, n_folds=5)

        # Monte Carlo simulation on the trade outcomes
        if result.total_trades >= 10:
            result.monte_carlo = self._monte_carlo_simulation(result)

        # Statistical confidence intervals
        if result.total_trades > 0:
            self._compute_confidence_intervals(result)
            self._compute_risk_of_ruin(result)

        return result

    def _run_backtest(self, candles: list[Candle],
                       timeframe_seconds: int) -> BacktestResult:
        """Core backtest logic with realistic outcome model."""
        cb = CandleBuilder(timeframe_seconds=timeframe_seconds)
        mtf = MultiTimeframeCandleBuilder(timeframes=[timeframe_seconds])
        mtf._primary = cb

        from signal_engine import SignalEngine

        result = BacktestResult()
        balance = self._initial_balance
        peak_balance = balance
        max_dd = 0.0
        consecutive_wins = 0
        consecutive_losses = 0
        pnl_list = []

        # Precompute pip value (approximate for 5-digit pairs)
        if candles:
            sample_price = candles[len(candles) // 2].close
            pip_value = 0.0001 if sample_price < 50 else 0.01  # forex vs JPY-like

        # Use a single engine and grow the candle buffer (realistic)
        engine = None

        for i in range(len(candles)):
            candle = candles[i]
            cb._candles.append(candle)

            if len(cb._candles) < config.MIN_CANDLES_FOR_ANALYSIS:
                continue

            # Create engine once, reuse (realistic — bot does this)
            if engine is None:
                engine = SignalEngine(cb, mtf_builder=mtf)
            else:
                engine._cb = cb

            signal = engine.analyze()
            if signal is None:
                continue

            result.total_signals += 1

            # ── Realistic expiry-based outcome ──
            # Look ahead `expiry_candles` candles for the exit price
            exit_idx = i + self._expiry_candles
            if exit_idx >= len(candles):
                break

            # Exit at the CLOSE of the expiry candle
            exit_candle = candles[exit_idx]
            raw_exit = exit_candle.close

            # Apply spread cost (half-spread on entry, half on exit)
            spread_cost = self._spread_pips * pip_value
            # Random slippage (normal distribution, mean=0, std=slippage_pips)
            slippage = abs(random.gauss(0, self._slippage_pips * pip_value))

            # Adjusted entry/exit for spread and slippage
            if signal.direction == "BUY":
                adj_entry = candle.close + spread_cost / 2 + slippage
                adj_exit = raw_exit - spread_cost / 2
                won = adj_exit > adj_entry
                is_tie = abs(adj_exit - adj_entry) < pip_value * 0.1
            else:
                adj_entry = candle.close - spread_cost / 2 - slippage
                adj_exit = raw_exit + spread_cost / 2
                won = adj_exit < adj_entry
                is_tie = abs(adj_exit - adj_entry) < pip_value * 0.1

            if is_tie:
                trade_result = "TIE"
                trade_pnl = 0.0
                result.ties += 1
            elif won:
                trade_result = "WIN"
                trade_pnl = self._trade_amount * self._payout_pct
            else:
                trade_result = "LOSS"
                trade_pnl = -self._trade_amount

            balance += trade_pnl
            pnl_list.append(trade_pnl)

            trade = BacktestTrade(
                index=i,
                timestamp=candle.timestamp,
                direction=signal.direction,
                entry_price=adj_entry,
                exit_price=adj_exit,
                result=trade_result,
                score=signal.score,
                quality=signal.quality,
                confluence=signal.confluence,
                pnl=trade_pnl,
                expiry_candles=self._expiry_candles,
                slippage=slippage,
                spread_cost=spread_cost,
            )
            result.trades.append(trade)
            result.total_trades += 1
            result.total_spread_cost += spread_cost
            result.total_slippage_cost += slippage

            if trade_result == "WIN":
                result.wins += 1
                consecutive_wins += 1
                consecutive_losses = 0
                result.max_consecutive_wins = max(
                    result.max_consecutive_wins, consecutive_wins)
            elif trade_result == "LOSS":
                result.losses += 1
                consecutive_losses += 1
                consecutive_wins = 0
                result.max_consecutive_losses = max(
                    result.max_consecutive_losses, consecutive_losses)

            result.equity_curve.append(balance)
            peak_balance = max(peak_balance, balance)
            dd = ((peak_balance - balance) / peak_balance * 100
                  if peak_balance > 0 else 0)
            max_dd = max(max_dd, dd)

            # ── Dimensional stats ──
            hour = (datetime.fromtimestamp(candle.timestamp).strftime("%H:00")
                    if candle.timestamp > 0 else f"candle_{i}")
            _inc_stats(result.hourly_stats, hour, trade_result)
            _inc_stats(result.quality_stats, signal.quality, trade_result)
            _inc_stats(result.regime_stats, signal.regime, trade_result)
            _inc_stats(result.direction_stats, signal.direction, trade_result)

        # ── Final calculations ──
        if result.total_trades > 0:
            result.win_rate = (result.wins / result.total_trades) * 100
            scores = [t.score for t in result.trades]
            result.avg_score = float(np.mean(scores))
            pnls = [t.pnl for t in result.trades]
            result.best_trade_pnl = max(pnls)
            result.worst_trade_pnl = min(pnls)
            result.expectancy = float(np.mean(pnls))

            total_win_amt = sum(t.pnl for t in result.trades if t.result == "WIN")
            total_loss_amt = abs(sum(t.pnl for t in result.trades if t.result == "LOSS"))
            result.profit_factor = (total_win_amt / total_loss_amt
                                     if total_loss_amt > 0 else float('inf'))

            if len(pnl_list) > 1:
                pnl_arr = np.array(pnl_list)
                mean_pnl = float(np.mean(pnl_arr))
                std_pnl = float(np.std(pnl_arr, ddof=1))
                result.sharpe_ratio = mean_pnl / std_pnl if std_pnl > 0 else 0

                # Sortino ratio (only downside deviation)
                downside = pnl_arr[pnl_arr < 0]
                if len(downside) > 0:
                    downside_std = float(np.std(downside, ddof=1))
                    result.sortino_ratio = (mean_pnl / downside_std
                                             if downside_std > 0 else 0)

        result.total_pnl = balance - self._initial_balance
        result.max_drawdown = max_dd

        # Calmar ratio
        if max_dd > 0 and result.total_trades > 0:
            annualized_return = result.total_pnl  # simplified
            result.calmar_ratio = annualized_return / (max_dd / 100 * self._initial_balance)

        return result

    def _walk_forward_analysis(self, candles: list[Candle],
                                timeframe_seconds: int,
                                n_folds: int = 5) -> WalkForwardResult:
        """Walk-forward / rolling-window out-of-sample analysis.

        Splits data into N folds. For each fold, trains on all prior folds
        (in-sample) and tests on the current fold (out-of-sample).
        """
        wf = WalkForwardResult(folds=n_folds)
        fold_size = len(candles) // (n_folds + 1)  # +1 for initial training set

        if fold_size < config.MIN_CANDLES_FOR_ANALYSIS + 20:
            return wf

        for fold in range(1, n_folds + 1):
            # In-sample: everything up to this fold
            is_end = fold_size * fold
            is_candles = candles[:is_end]

            # Out-of-sample: this fold's data
            oos_start = is_end
            oos_end = min(is_end + fold_size, len(candles))
            oos_candles = candles[oos_start:oos_end]

            if len(oos_candles) < config.MIN_CANDLES_FOR_ANALYSIS + 10:
                continue

            # Run backtest on IS data (to get "trained" win rate)
            is_result = self._run_backtest(is_candles, timeframe_seconds)
            is_wr = is_result.win_rate if is_result.total_trades > 0 else 0

            # Run backtest on OOS data (to see real performance)
            # Feed IS candles first so the engine has history context
            combined = is_candles + oos_candles
            full_result = self._run_backtest(combined, timeframe_seconds)

            # OOS trades are only those with index >= is_end
            oos_trades = [t for t in full_result.trades if t.index >= is_end]
            if oos_trades:
                oos_wins = sum(1 for t in oos_trades if t.result == "WIN")
                oos_wr = (oos_wins / len(oos_trades)) * 100
            else:
                oos_wr = 0

            wf.in_sample_wr.append(is_wr)
            wf.out_of_sample_wr.append(oos_wr)

        if wf.in_sample_wr and wf.out_of_sample_wr:
            wf.avg_is_wr = float(np.mean(wf.in_sample_wr))
            wf.avg_oos_wr = float(np.mean(wf.out_of_sample_wr))
            wf.oos_degradation = wf.avg_is_wr - wf.avg_oos_wr
            wf.is_robust = abs(wf.oos_degradation) < 10.0

        return wf

    def _monte_carlo_simulation(self, result: BacktestResult) -> MonteCarloResult:
        """Monte Carlo: shuffle trade outcomes to get confidence bands.

        Randomly reorders the actual trade results N times to produce
        a distribution of possible equity paths.
        """
        mc = MonteCarloResult()
        pnls = [t.pnl for t in result.trades]
        n = len(pnls)
        if n < 5:
            return mc

        final_equities = []
        max_drawdowns = []

        for _ in range(self._mc_runs):
            shuffled = random.sample(pnls, n)
            equity = self._initial_balance
            peak = equity
            run_max_dd = 0.0

            for p in shuffled:
                equity += p
                if equity > peak:
                    peak = equity
                dd = ((peak - equity) / peak * 100) if peak > 0 else 0
                run_max_dd = max(run_max_dd, dd)

            final_equities.append(equity)
            max_drawdowns.append(run_max_dd)

        finals = np.array(final_equities)
        mc.median_final_equity = float(np.median(finals))
        mc.p5_final_equity = float(np.percentile(finals, 5))
        mc.p95_final_equity = float(np.percentile(finals, 95))
        mc.prob_profit = float(np.mean(finals > self._initial_balance))
        mc.prob_ruin = float(np.mean(finals < self._initial_balance * 0.1))
        mc.median_max_drawdown = float(np.median(max_drawdowns))
        mc.worst_drawdown = float(np.max(max_drawdowns))
        mc.best_final = float(np.max(finals))
        mc.worst_final = float(np.min(finals))

        return mc

    def _compute_confidence_intervals(self, result: BacktestResult):
        """Wilson score confidence interval for win rate."""
        n = result.total_trades
        if n == 0:
            return
        p = result.wins / n
        z = 1.96  # 95% confidence
        denom = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denom
        spread = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
        result.confidence_95_lower = max(0, (center - spread)) * 100
        result.confidence_95_upper = min(1, (center + spread)) * 100

    def _compute_risk_of_ruin(self, result: BacktestResult):
        """Risk of ruin for binary options: R = ((1 - edge) / (1 + edge))^units.

        Edge = (win_rate * payout_ratio) - (1 - win_rate)
        Units = initial_balance / trade_amount
        """
        if result.total_trades < 10:
            return
        p = result.wins / result.total_trades
        edge = p * self._payout_pct - (1 - p)
        if edge <= 0:
            result.risk_of_ruin = 100.0  # negative edge = guaranteed ruin
            return
        if edge >= 1:
            result.risk_of_ruin = 0.0
            return
        units = self._initial_balance / self._trade_amount
        ratio = (1 - edge) / (1 + edge)
        result.risk_of_ruin = min(100.0, max(0, ratio ** units * 100))

    def run_on_collected_data(self, candle_builder: CandleBuilder,
                               timeframe_seconds: int = 60) -> BacktestResult:
        """Run backtest on currently collected candle data."""
        candles = list(candle_builder.candles)
        if not candles:
            print("[BACKTEST] No candles available for backtesting")
            return BacktestResult()
        return self.run(candles, timeframe_seconds)

    @staticmethod
    def print_report(result: BacktestResult):
        """Print a comprehensive backtest report."""
        from colorama import Fore, Style

        print(f"\n{'='*70}")
        print(f"  {Fore.CYAN}ULTRA-ADVANCED BACKTEST REPORT{Style.RESET_ALL}")
        print(f"{'='*70}")
        print(f"  Total Signals: {result.total_signals}  |  "
              f"Total Trades: {result.total_trades}")

        if result.total_trades == 0:
            print(f"  {Fore.YELLOW}No trades generated{Style.RESET_ALL}")
            return

        wr_c = (Fore.GREEN if result.win_rate >= 60
                else Fore.YELLOW if result.win_rate >= 50 else Fore.RED)
        print(f"\n  {Fore.CYAN}── Core Metrics ──{Style.RESET_ALL}")
        print(f"  Win Rate:       {wr_c}{result.win_rate:.1f}%{Style.RESET_ALL} "
              f"({result.wins}W / {result.losses}L / {result.ties}T)")
        print(f"  95% CI:         [{result.confidence_95_lower:.1f}% — "
              f"{result.confidence_95_upper:.1f}%]")
        pnl_c = Fore.GREEN if result.total_pnl >= 0 else Fore.RED
        print(f"  Net P&L:        {pnl_c}${result.total_pnl:.2f}{Style.RESET_ALL}")
        print(f"  Expectancy:     ${result.expectancy:.2f} per trade")
        print(f"  Profit Factor:  {result.profit_factor:.2f}")

        print(f"\n  {Fore.CYAN}── Risk Metrics ──{Style.RESET_ALL}")
        print(f"  Max Drawdown:   {Fore.RED}{result.max_drawdown:.1f}%{Style.RESET_ALL}")
        print(f"  Sharpe Ratio:   {result.sharpe_ratio:.2f}")
        print(f"  Sortino Ratio:  {result.sortino_ratio:.2f}")
        print(f"  Calmar Ratio:   {result.calmar_ratio:.2f}")
        ror_c = Fore.GREEN if result.risk_of_ruin < 5 else Fore.RED
        print(f"  Risk of Ruin:   {ror_c}{result.risk_of_ruin:.1f}%{Style.RESET_ALL}")
        print(f"  Spread Cost:    ${result.total_spread_cost:.4f}")
        print(f"  Slippage Cost:  ${result.total_slippage_cost:.4f}")

        print(f"\n  {Fore.CYAN}── Streak Analysis ──{Style.RESET_ALL}")
        print(f"  Max Consec Wins:   {Fore.GREEN}{result.max_consecutive_wins}{Style.RESET_ALL}")
        print(f"  Max Consec Losses: {Fore.RED}{result.max_consecutive_losses}{Style.RESET_ALL}")

        # Monte Carlo
        mc = result.monte_carlo
        if mc.median_final_equity > 0:
            print(f"\n  {Fore.CYAN}── Monte Carlo ({Backtester._default_mc_runs()} runs) ──{Style.RESET_ALL}")
            print(f"  Median Final Equity: ${mc.median_final_equity:.2f}")
            print(f"  5th Percentile:      ${mc.p5_final_equity:.2f}  (worst case)")
            print(f"  95th Percentile:     ${mc.p95_final_equity:.2f}  (best case)")
            prob_c = Fore.GREEN if mc.prob_profit >= 0.7 else Fore.RED
            print(f"  Prob of Profit:      {prob_c}{mc.prob_profit * 100:.1f}%{Style.RESET_ALL}")
            ruin_c = Fore.GREEN if mc.prob_ruin < 0.05 else Fore.RED
            print(f"  Prob of Ruin:        {ruin_c}{mc.prob_ruin * 100:.1f}%{Style.RESET_ALL}")
            print(f"  Median Max DD:       {mc.median_max_drawdown:.1f}%")

        # Walk-forward
        wf = result.walk_forward
        if wf.folds > 0 and wf.out_of_sample_wr:
            print(f"\n  {Fore.CYAN}── Walk-Forward Analysis ({wf.folds} folds) ──{Style.RESET_ALL}")
            print(f"  Avg In-Sample WR:    {wf.avg_is_wr:.1f}%")
            oos_c = Fore.GREEN if wf.avg_oos_wr >= 55 else Fore.RED
            print(f"  Avg Out-of-Sample:   {oos_c}{wf.avg_oos_wr:.1f}%{Style.RESET_ALL}")
            deg_c = Fore.GREEN if wf.is_robust else Fore.RED
            print(f"  OOS Degradation:     {deg_c}{wf.oos_degradation:.1f}%{Style.RESET_ALL}")
            robust_str = (f"{Fore.GREEN}YES{Style.RESET_ALL}" if wf.is_robust
                         else f"{Fore.RED}NO{Style.RESET_ALL}")
            print(f"  Strategy Robust:     {robust_str}")
            for fold_i, (is_wr, oos_wr) in enumerate(
                    zip(wf.in_sample_wr, wf.out_of_sample_wr), 1):
                print(f"    Fold {fold_i}: IS={is_wr:.1f}% → OOS={oos_wr:.1f}%")

        # Quality breakdown
        if result.quality_stats:
            print(f"\n  {Fore.CYAN}── Quality Breakdown ──{Style.RESET_ALL}")
            for grade in sorted(result.quality_stats.keys()):
                s = result.quality_stats[grade]
                total = s["wins"] + s["losses"]
                wr = (s["wins"] / total * 100) if total > 0 else 0
                bar = "█" * int(wr / 5)
                print(f"    Grade {grade}: {wr:.0f}% [{bar}] "
                      f"({s['wins']}W/{s['losses']}L)")

        # Regime breakdown
        if result.regime_stats:
            print(f"\n  {Fore.CYAN}── Regime Breakdown ──{Style.RESET_ALL}")
            for regime, s in result.regime_stats.items():
                total = s["wins"] + s["losses"]
                wr = (s["wins"] / total * 100) if total > 0 else 0
                print(f"    {regime:14s}: {wr:.0f}% ({total} trades)")

        # Hourly
        if result.hourly_stats:
            print(f"\n  {Fore.CYAN}── Hourly Performance ──{Style.RESET_ALL}")
            for hour in sorted(result.hourly_stats.keys()):
                s = result.hourly_stats[hour]
                total = s["wins"] + s["losses"]
                wr = (s["wins"] / total * 100) if total > 0 else 0
                bar = "█" * int(wr / 5)
                print(f"    {hour}: {wr:.0f}% [{bar}] ({total} trades)")

        print(f"{'='*70}\n")

    @staticmethod
    def _default_mc_runs():
        return 1000


def _inc_stats(stats_dict: dict, key: str, result: str):
    """Increment a wins/losses stats bucket."""
    if key not in stats_dict:
        stats_dict[key] = {"wins": 0, "losses": 0}
    if result == "WIN":
        stats_dict[key]["wins"] += 1
    elif result == "LOSS":
        stats_dict[key]["losses"] += 1
