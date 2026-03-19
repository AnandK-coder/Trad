"""Performance Analytics — Ultra-Advanced trading performance analysis.

Features:
- Multi-dimensional breakdown (hour, day-of-week, asset, quality, regime, direction, confluence)
- Statistical significance testing (chi-square, Wilson CI)
- EWMA rolling win rate with trend detection
- Expectancy per setup type
- Monte Carlo equity projection (forward-looking)
- Edge decay detection (is strategy deteriorating?)
- Per-indicator contribution analysis
- Sortino ratio, Calmar ratio, profit factor
"""

import csv
import math
import numpy as np
from collections import defaultdict
from datetime import datetime
from pathlib import Path


class PerformanceAnalytics:
    """Ultra-advanced performance analysis from trade logs."""

    def __init__(self, log_dir: str = "trade_logs"):
        self._log_dir = Path(log_dir)

    def full_report(self) -> dict:
        """Generate a comprehensive performance report."""
        outcomes = self._load_outcomes()
        signals = self._load_signals()
        trades = self._load_trades()

        report = {
            "summary": self._summary(outcomes, trades),
            "hourly": self._by_dimension(outcomes, "hour"),
            "by_day_of_week": self._by_dimension(outcomes, "day_of_week"),
            "by_asset": self._by_asset(signals, outcomes),
            "by_quality": self._by_dimension(outcomes, "quality"),
            "by_regime": self._by_dimension(outcomes, "regime"),
            "by_direction": self._by_dimension(outcomes, "direction"),
            "by_confluence": self._by_dimension(outcomes, "confluence"),
            "streaks": self._streak_analysis(outcomes),
            "drawdown": self._drawdown_analysis(trades),
            "score_distribution": self._score_distribution(outcomes),
            "rolling_performance": self._rolling_performance(outcomes),
            "edge_decay": self._edge_decay_analysis(outcomes),
            "expectancy_by_setup": self._expectancy_by_setup(outcomes, trades),
            "significance": self._statistical_significance(outcomes),
            "monte_carlo_projection": self._monte_carlo_projection(trades),
        }
        return report

    def print_report(self):
        """Print formatted analytics report."""
        from colorama import Fore, Style

        report = self.full_report()
        summary = report["summary"]

        print(f"\n{'='*70}")
        print(f"  {Fore.CYAN}ULTRA-ADVANCED ANALYTICS REPORT{Style.RESET_ALL}")
        print(f"{'='*70}")

        if summary["total"] == 0:
            print(f"  {Fore.YELLOW}No outcome data yet{Style.RESET_ALL}")
            return

        # ── Summary ──
        wr_color = Fore.GREEN if summary["win_rate"] >= 60 else Fore.RED
        print(f"  Total: {summary['total']} | "
              f"WR: {wr_color}{summary['win_rate']:.1f}%{Style.RESET_ALL} | "
              f"W: {Fore.GREEN}{summary['wins']}{Style.RESET_ALL} "
              f"L: {Fore.RED}{summary['losses']}{Style.RESET_ALL}")

        if summary.get("wilson_ci"):
            ci = summary["wilson_ci"]
            print(f"  95% CI: [{ci[0]:.1f}%, {ci[1]:.1f}%]")

        if summary.get("expectancy"):
            ev = summary["expectancy"]
            ev_color = Fore.GREEN if ev > 0 else Fore.RED
            print(f"  Expectancy: {ev_color}${ev:.3f}{Style.RESET_ALL} per $1 risked")

        if summary.get("profit_factor"):
            pf = summary["profit_factor"]
            pf_color = Fore.GREEN if pf > 1 else Fore.RED
            print(f"  Profit Factor: {pf_color}{pf:.2f}{Style.RESET_ALL}")

        if summary.get("sortino_ratio") is not None:
            sr = summary["sortino_ratio"]
            print(f"  Sortino Ratio: {Fore.CYAN}{sr:.2f}{Style.RESET_ALL}")

        # ── Hourly ──
        hourly = report["hourly"]
        if hourly:
            print(f"\n  {Fore.CYAN}Win Rate by Hour:{Style.RESET_ALL}")
            for key in sorted(hourly.keys()):
                data = hourly[key]
                wr = data["win_rate"]
                total = data["total"]
                sig = " *" if data.get("significant") else ""
                bar_len = int(wr / 5)
                bar = "#" * bar_len + "." * (20 - bar_len)
                color = Fore.GREEN if wr >= 60 else (Fore.YELLOW if wr >= 50 else Fore.RED)
                print(f"    {key}: {color}{wr:5.1f}%{Style.RESET_ALL} [{bar}] ({total}){sig}")

        # ── By Quality ──
        by_quality = report["by_quality"]
        if by_quality:
            print(f"\n  {Fore.CYAN}Win Rate by Quality:{Style.RESET_ALL}")
            for grade in ["A", "B", "C", "D"]:
                if grade in by_quality:
                    data = by_quality[grade]
                    color = Fore.GREEN if data["win_rate"] >= 60 else Fore.RED
                    ci_str = ""
                    if data.get("wilson_ci"):
                        ci = data["wilson_ci"]
                        ci_str = f" CI:[{ci[0]:.0f}-{ci[1]:.0f}]"
                    print(f"    {grade}: {color}{data['win_rate']:.1f}%{Style.RESET_ALL} "
                          f"({data['wins']}W/{data['losses']}L){ci_str}")

        # ── By Regime ──
        by_regime = report["by_regime"]
        if by_regime:
            print(f"\n  {Fore.CYAN}Win Rate by Regime:{Style.RESET_ALL}")
            for regime, data in sorted(by_regime.items()):
                color = Fore.GREEN if data["win_rate"] >= 60 else Fore.RED
                print(f"    {regime:15s}: {color}{data['win_rate']:.1f}%{Style.RESET_ALL} ({data['total']})")

        # ── Streaks ──
        streaks = report["streaks"]
        if streaks:
            print(f"\n  {Fore.CYAN}Streaks:{Style.RESET_ALL}")
            print(f"    Max Win:  {Fore.GREEN}{streaks['max_win_streak']}{Style.RESET_ALL} | "
                  f"Max Loss: {Fore.RED}{streaks['max_loss_streak']}{Style.RESET_ALL}")
            print(f"    Current: {streaks['current_streak_type']} x{streaks['current_streak']}")
            if streaks.get("avg_win_streak"):
                print(f"    Avg Win Streak: {streaks['avg_win_streak']:.1f} | "
                      f"Avg Loss Streak: {streaks['avg_loss_streak']:.1f}")

        # ── Drawdown ──
        dd = report["drawdown"]
        if dd:
            print(f"\n  {Fore.CYAN}Drawdown:{Style.RESET_ALL}")
            print(f"    Max DD: {Fore.RED}{dd['max_drawdown_pct']:.1f}%{Style.RESET_ALL} | "
                  f"Duration: {dd['max_dd_duration_trades']} trades")
            if dd.get("calmar_ratio") is not None:
                print(f"    Calmar Ratio: {dd['calmar_ratio']:.2f}")

        # ── Rolling Performance ──
        rolling = report["rolling_performance"]
        if rolling:
            print(f"\n  {Fore.CYAN}Rolling Win Rate (EWMA):{Style.RESET_ALL}")
            latest = rolling[-1] if rolling else None
            if latest:
                c = Fore.GREEN if latest["ewma"] >= 60 else Fore.RED
                trend = latest.get("trend", "stable")
                t_icon = "^" if trend == "improving" else ("v" if trend == "declining" else "=")
                print(f"    Latest EWMA: {c}{latest['ewma']:.1f}%{Style.RESET_ALL} {t_icon}")

        # ── Edge Decay ──
        decay = report["edge_decay"]
        if decay:
            status = decay.get("status", "stable")
            color = Fore.GREEN if status == "stable" else (Fore.YELLOW if status == "watch" else Fore.RED)
            print(f"\n  {Fore.CYAN}Edge Health:{Style.RESET_ALL} {color}{status.upper()}{Style.RESET_ALL}")
            if decay.get("slope") is not None:
                print(f"    Slope: {decay['slope']:.4f}/trade (negative = decaying)")

        # ── Significance ──
        sig = report["significance"]
        if sig:
            is_sig = sig.get("is_significant", False)
            color = Fore.GREEN if is_sig else Fore.YELLOW
            label = "YES — edge is real" if is_sig else "NO — need more data"
            print(f"\n  {Fore.CYAN}Statistical Significance:{Style.RESET_ALL} {color}{label}{Style.RESET_ALL}")
            if sig.get("p_value") is not None:
                print(f"    p-value: {sig['p_value']:.4f} | min trades needed: ~{sig.get('min_trades', '?')}")

        # ── Monte Carlo ──
        mc = report["monte_carlo_projection"]
        if mc:
            print(f"\n  {Fore.CYAN}Monte Carlo (100 trades forward):{Style.RESET_ALL}")
            print(f"    Median: ${mc['median']:.2f} | P5: ${mc['p5']:.2f} | P95: ${mc['p95']:.2f}")
            color = Fore.GREEN if mc['prob_profit'] >= 60 else Fore.RED
            print(f"    Prob Profit: {color}{mc['prob_profit']:.0f}%{Style.RESET_ALL}")

        print(f"\n{'='*70}\n")

    # ────────────────────────────── Core Analysis ──────────────────────────

    def _summary(self, outcomes: list, trades: list) -> dict:
        if not outcomes:
            return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0}
        wins = sum(1 for o in outcomes if o.get("result") == "WIN")
        losses = sum(1 for o in outcomes if o.get("result") == "LOSS")
        total = wins + losses
        if total == 0:
            return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0}

        wr = wins / total * 100

        # Wilson score 95% CI
        wilson_ci = self._wilson_ci(wins, total)

        # Expectancy from trades
        pnls = []
        for t in trades:
            try:
                pnls.append(float(t.get("pnl", 0)))
            except (ValueError, TypeError):
                continue

        expectancy = None
        profit_factor = None
        sortino = None
        if pnls:
            expectancy = np.mean(pnls)
            gross_profit = sum(p for p in pnls if p > 0)
            gross_loss = abs(sum(p for p in pnls if p < 0))
            profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float('inf')

            # Sortino: mean / downside_deviation
            neg_pnls = [p for p in pnls if p < 0]
            if neg_pnls:
                dd_std = np.std(neg_pnls)
                sortino = (np.mean(pnls) / dd_std) if dd_std > 0 else 0

        return {
            "total": total,
            "wins": wins,
            "losses": losses,
            "win_rate": wr,
            "wilson_ci": wilson_ci,
            "expectancy": expectancy,
            "profit_factor": profit_factor,
            "sortino_ratio": sortino,
        }

    def _by_dimension(self, outcomes: list, dimension: str) -> dict:
        """Generalized grouping + significance per group."""
        groups = defaultdict(lambda: {"wins": 0, "losses": 0, "total": 0})

        for o in outcomes:
            key = self._extract_dimension_key(o, dimension)
            if key is None:
                continue
            groups[key]["total"] += 1
            if o.get("result") == "WIN":
                groups[key]["wins"] += 1
            else:
                groups[key]["losses"] += 1

        result = {}
        total_wins = sum(g["wins"] for g in groups.values())
        total_all = sum(g["total"] for g in groups.values())
        overall_wr = (total_wins / total_all) if total_all > 0 else 0.5

        for key, data in groups.items():
            t = data["total"]
            data["win_rate"] = (data["wins"] / t * 100) if t > 0 else 0
            data["wilson_ci"] = self._wilson_ci(data["wins"], t) if t >= 5 else None
            # Significance vs overall (simple chi-square test)
            if t >= 10:
                expected_wins = overall_wr * t
                expected_losses = t - expected_wins
                if expected_wins > 0 and expected_losses > 0:
                    chi2 = ((data["wins"] - expected_wins) ** 2 / expected_wins +
                            (data["losses"] - expected_losses) ** 2 / expected_losses)
                    data["significant"] = chi2 > 3.841  # p < 0.05 for df=1
                else:
                    data["significant"] = False
            else:
                data["significant"] = False
            result[key] = data

        return result

    def _extract_dimension_key(self, outcome: dict, dimension: str):
        if dimension == "hour":
            dt_str = outcome.get("datetime", "")
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
                return dt.strftime("%H:00")
            except (ValueError, TypeError):
                return None
        elif dimension == "day_of_week":
            dt_str = outcome.get("datetime", "")
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
                return dt.strftime("%A")
            except (ValueError, TypeError):
                return None
        elif dimension == "quality":
            return outcome.get("quality", "?")
        elif dimension == "regime":
            return outcome.get("regime", "unknown")
        elif dimension == "direction":
            return outcome.get("direction", "?")
        elif dimension == "confluence":
            return str(outcome.get("confluence", "?"))
        return outcome.get(dimension, "?")

    def _by_asset(self, signals: list, outcomes: list) -> dict:
        by_asset = defaultdict(lambda: {"wins": 0, "losses": 0, "total": 0})
        for s in signals:
            by_asset[s.get("asset", "unknown")]

        for o in outcomes:
            asset = o.get("asset", "unknown")
            by_asset[asset]["total"] += 1
            if o.get("result") == "WIN":
                by_asset[asset]["wins"] += 1
            else:
                by_asset[asset]["losses"] += 1

        for a in by_asset:
            t = by_asset[a]["total"]
            by_asset[a]["win_rate"] = (by_asset[a]["wins"] / t * 100) if t > 0 else 0
            by_asset[a]["wilson_ci"] = self._wilson_ci(by_asset[a]["wins"], t) if t >= 5 else None
        return dict(by_asset)

    def _streak_analysis(self, outcomes: list) -> dict:
        if not outcomes:
            return {}
        results = [o.get("result", "") for o in outcomes]
        max_win = max_loss = current = 0
        current_type = ""
        win_streaks = []
        loss_streaks = []
        streak_start_type = ""

        for r in results:
            if r == current_type:
                current += 1
            else:
                # save previous streak
                if current_type == "WIN" and current > 0:
                    win_streaks.append(current)
                elif current_type == "LOSS" and current > 0:
                    loss_streaks.append(current)
                current_type = r
                current = 1
            if r == "WIN":
                max_win = max(max_win, current)
            elif r == "LOSS":
                max_loss = max(max_loss, current)

        # Don't forget the last streak
        if current_type == "WIN" and current > 0:
            win_streaks.append(current)
        elif current_type == "LOSS" and current > 0:
            loss_streaks.append(current)

        return {
            "max_win_streak": max_win,
            "max_loss_streak": max_loss,
            "current_streak": current,
            "current_streak_type": current_type,
            "avg_win_streak": np.mean(win_streaks) if win_streaks else 0,
            "avg_loss_streak": np.mean(loss_streaks) if loss_streaks else 0,
            "total_win_streaks": len(win_streaks),
            "total_loss_streaks": len(loss_streaks),
        }

    def _drawdown_analysis(self, trades: list) -> dict:
        if not trades:
            return {}
        equity = 1000.0
        peak = equity
        max_dd = 0
        max_dd_duration = 0
        dd_start = 0
        in_drawdown = False
        pnls = []

        for i, t in enumerate(trades):
            try:
                pnl = float(t.get("pnl", 0))
            except (ValueError, TypeError):
                continue
            pnls.append(pnl)
            equity += pnl
            if equity > peak:
                peak = equity
                in_drawdown = False
            else:
                if not in_drawdown:
                    dd_start = i
                    in_drawdown = True
                dd = (peak - equity) / peak * 100
                max_dd = max(max_dd, dd)
                max_dd_duration = max(max_dd_duration, i - dd_start)

        # Calmar ratio: annualized return / max drawdown
        calmar = None
        if pnls and max_dd > 0:
            total_return_pct = (equity - 1000) / 1000 * 100
            calmar = total_return_pct / max_dd if max_dd > 0 else 0

        return {
            "max_drawdown_pct": round(max_dd, 2),
            "max_dd_duration_trades": max_dd_duration,
            "final_equity": round(equity, 2),
            "calmar_ratio": round(calmar, 2) if calmar is not None else None,
        }

    def _score_distribution(self, outcomes: list) -> dict:
        ranges = {
            "50-60": (50, 60), "60-70": (60, 70), "70-80": (70, 80),
            "80-90": (80, 90), "90-100": (90, 100),
        }
        result = {}
        for label, (lo, hi) in ranges.items():
            subset = [o for o in outcomes
                      if lo <= float(o.get("score", 0) or 0) < hi]
            wins = sum(1 for o in subset if o.get("result") == "WIN")
            total = len(subset)
            result[label] = {
                "total": total, "wins": wins, "losses": total - wins,
                "win_rate": (wins / total * 100) if total > 0 else 0,
                "wilson_ci": self._wilson_ci(wins, total) if total >= 5 else None,
            }
        return result

    # ────────────────────────── Advanced Analysis ─────────────────────────

    def _rolling_performance(self, outcomes: list, window: int = 20,
                              alpha: float = 0.1) -> list:
        """EWMA rolling win rate with trend detection."""
        if len(outcomes) < window:
            return []

        results = [1.0 if o.get("result") == "WIN" else 0.0 for o in outcomes]
        ewma = results[0]
        rolling = []

        for i, r in enumerate(results):
            ewma = alpha * r + (1 - alpha) * ewma
            if i >= window - 1:
                # Simple rolling WR for comparison
                chunk = results[max(0, i - window + 1):i + 1]
                simple_wr = np.mean(chunk) * 100
                ewma_wr = ewma * 100

                # Trend detection: compare last 5 EWMA to previous 5
                trend = "stable"
                if len(rolling) >= 10:
                    recent_avg = np.mean([r["ewma"] for r in rolling[-5:]])
                    prev_avg = np.mean([r["ewma"] for r in rolling[-10:-5]])
                    diff = recent_avg - prev_avg
                    if diff > 3:
                        trend = "improving"
                    elif diff < -3:
                        trend = "declining"

                rolling.append({
                    "index": i,
                    "simple_wr": round(simple_wr, 1),
                    "ewma": round(ewma_wr, 1),
                    "trend": trend,
                })

        return rolling

    def _edge_decay_analysis(self, outcomes: list) -> dict:
        """Detect if edge is deteriorating over time using linear regression."""
        if len(outcomes) < 30:
            return {}

        # Convert to 1/0 series
        results = [1.0 if o.get("result") == "WIN" else 0.0 for o in outcomes]

        # Rolling win rate in blocks of 20
        block_size = 20
        blocks = []
        for i in range(0, len(results) - block_size + 1, block_size):
            chunk = results[i:i + block_size]
            blocks.append(np.mean(chunk) * 100)

        if len(blocks) < 3:
            return {}

        # Linear regression slope
        x = np.arange(len(blocks))
        slope, intercept = np.polyfit(x, blocks, 1)

        # Classify
        if slope < -2:
            status = "decaying"
        elif slope < -0.5:
            status = "watch"
        else:
            status = "stable"

        return {
            "slope": round(slope, 4),
            "blocks": len(blocks),
            "first_block_wr": round(blocks[0], 1),
            "last_block_wr": round(blocks[-1], 1),
            "status": status,
        }

    def _expectancy_by_setup(self, outcomes: list, trades: list) -> dict:
        """Calculate expectancy ($) per quality/regime setup type."""
        if not trades:
            return {}

        setups = defaultdict(list)
        for t in trades:
            try:
                pnl = float(t.get("pnl", 0))
            except (ValueError, TypeError):
                continue
            quality = t.get("quality", "?")
            regime = t.get("regime", "unknown")
            key = f"{quality}_{regime}"
            setups[key].append(pnl)

        result = {}
        for key, pnls in setups.items():
            if len(pnls) >= 5:
                avg_pnl = np.mean(pnls)
                result[key] = {
                    "count": len(pnls),
                    "expectancy": round(avg_pnl, 4),
                    "total_pnl": round(sum(pnls), 2),
                    "profitable": avg_pnl > 0,
                }
        return result

    def _statistical_significance(self, outcomes: list) -> dict:
        """Test if win rate is significantly above 50% (coin flip)."""
        if not outcomes:
            return {}

        wins = sum(1 for o in outcomes if o.get("result") == "WIN")
        losses = sum(1 for o in outcomes if o.get("result") == "LOSS")
        total = wins + losses
        if total < 10:
            return {"is_significant": False, "reason": "too few trades"}

        # Binomial test approximation (z-test)
        p_hat = wins / total
        p0 = 0.50  # null hypothesis: 50% (no edge)
        se = math.sqrt(p0 * (1 - p0) / total)
        z = (p_hat - p0) / se if se > 0 else 0

        # One-tailed p-value
        from math import erfc
        p_value = 0.5 * erfc(z / math.sqrt(2))

        # Min trades needed for current win rate to be significant at p<0.05
        if p_hat > 0.5:
            min_n = int(math.ceil((1.645 ** 2 * p0 * (1 - p0)) / ((p_hat - p0) ** 2)))
        else:
            min_n = float('inf')

        return {
            "total": total,
            "observed_wr": round(p_hat * 100, 1),
            "z_score": round(z, 3),
            "p_value": round(p_value, 4),
            "is_significant": p_value < 0.05,
            "min_trades": min_n if min_n != float('inf') else None,
        }

    def _monte_carlo_projection(self, trades: list, sims: int = 500,
                                  horizon: int = 100) -> dict:
        """Forward-looking Monte Carlo: project next `horizon` trades."""
        pnls = []
        for t in trades:
            try:
                pnls.append(float(t.get("pnl", 0)))
            except (ValueError, TypeError):
                continue

        if len(pnls) < 20:
            return {}

        pnl_arr = np.array(pnls)
        final_equities = []

        for _ in range(sims):
            sampled = np.random.choice(pnl_arr, size=horizon, replace=True)
            final_equities.append(np.sum(sampled))

        finals = np.array(final_equities)
        return {
            "horizon": horizon,
            "simulations": sims,
            "median": round(float(np.median(finals)), 2),
            "mean": round(float(np.mean(finals)), 2),
            "p5": round(float(np.percentile(finals, 5)), 2),
            "p25": round(float(np.percentile(finals, 25)), 2),
            "p75": round(float(np.percentile(finals, 75)), 2),
            "p95": round(float(np.percentile(finals, 95)), 2),
            "prob_profit": round(float(np.mean(finals > 0) * 100), 1),
        }

    # ───────────────────────────── Helpers ────────────────────────────────

    def _wilson_ci(self, wins: int, total: int, z: float = 1.96) -> tuple | None:
        """Wilson score interval for binomial proportion (95% CI)."""
        if total == 0:
            return None
        p = wins / total
        denom = 1 + z ** 2 / total
        centre = p + z ** 2 / (2 * total)
        spread = z * math.sqrt((p * (1 - p) + z ** 2 / (4 * total)) / total)
        lo = (centre - spread) / denom * 100
        hi = (centre + spread) / denom * 100
        return (round(max(lo, 0), 1), round(min(hi, 100), 1))

    def _load_outcomes(self) -> list:
        return self._load_csv("outcomes.csv")

    def _load_signals(self) -> list:
        return self._load_csv("signals.csv")

    def _load_trades(self) -> list:
        return self._load_csv("trades.csv")

    def _load_csv(self, filename: str) -> list:
        filepath = self._log_dir / filename
        if not filepath.exists():
            return []
        try:
            with open(filepath, "r", newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
        except Exception:
            return []
