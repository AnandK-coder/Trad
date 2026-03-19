"""Signal engine — combines all indicators and patterns to generate BUY/SELL signals.

Enhanced with:
- 39 indicator analysis methods
- Multi-timeframe confirmation (5s, 15s, 30s, 60s)
- Market regime detection (trending/ranging/volatile)
- Confluence scoring with 8 agreement groups
- Adaptive thresholds based on market conditions
- Signal quality grading (A/B/C/D) — 12-point system
- Fibonacci retracement proximity
- Price action structure (HH/HL/LH/LL)
- Multi-indicator divergence
- MA ribbon alignment
- Volume confirmation + volume-price analysis
- Candle confirmation filter (body quality + consecutive)
- Supertrend + Squeeze Momentum
- Stochastic RSI + Fisher Transform + MFI
- Linear Regression channel + McGinley Dynamic
- Trend exhaustion detection
- Anti-whipsaw filter
- Signal accuracy self-tracking with win rate
"""

import time
import numpy as np
from dataclasses import dataclass, field
from collections import deque

import config
import indicators as ind
from candle_builder import CandleBuilder, MultiTimeframeCandleBuilder, Candle
from patterns import detect_all_patterns, get_pattern_consensus


@dataclass
class Signal:
    """Represents a trading signal."""
    timestamp: float
    direction: str           # "BUY" or "SELL"
    strength: str            # "STRONG", "MODERATE", "WEAK"
    score: float             # 0-100
    price: float
    quality: str = "C"       # "A", "B", "C", "D"
    regime: str = "unknown"  # "trending", "ranging", "transitional"
    confluence: int = 0      # number of confirming indicator groups
    mtf_agreement: int = 0   # number of timeframes agreeing
    reasons: list[str] = field(default_factory=list)
    indicator_details: dict = field(default_factory=dict)


class SignalEngine:
    """Analyzes candle data and produces trading signals."""

    # Indicator groups for confluence scoring (8 groups)
    _TREND_GROUP = {"ema_cross", "sma_trend", "adx", "ichimoku", "parabolic_sar",
                    "trend_strength", "hull_ma", "aroon", "ma_ribbon", "supertrend",
                    "mcginley", "linear_regression"}
    _MOMENTUM_GROUP = {"rsi", "macd", "stochastic", "cci", "williams_r",
                       "roc", "momentum", "trix", "stoch_rsi"}
    _VOLATILITY_GROUP = {"bollinger", "keltner", "squeeze_momentum"}
    _PATTERN_GROUP = {"candlestick_patterns", "support_resistance", "elder_ray"}
    _STRUCTURE_GROUP = {"price_action", "fibonacci", "multi_divergence"}
    _MTF_GROUP = {"mtf_confirmation"}
    _VOLUME_GROUP = {"volume_context", "mfi", "volume_price"}
    _CONFIRMATION_GROUP = {"candle_strength", "consecutive_candles",
                           "fisher_transform", "dema_tema", "trend_exhaustion"}

    def __init__(self, candle_builder: CandleBuilder, mtf_builder: MultiTimeframeCandleBuilder = None):
        self._cb = candle_builder
        self._mtf = mtf_builder
        self._signals: deque[Signal] = deque(maxlen=config.SIGNAL_HISTORY_LENGTH)
        self._last_signal_time: float = 0
        self._min_signal_interval: float = getattr(config, 'MIN_SIGNAL_COOLDOWN', 10.0)
        self._regime: dict = {"regime": "unknown", "volatility": 0.0,
                              "trend_direction": 0, "confidence": 0.0}
        self._signal_results: deque = deque(maxlen=100)  # track accuracy
        self._wins = 0
        self._losses = 0
        self._total_tracked = 0

    @property
    def signals(self) -> list[Signal]:
        return list(self._signals)

    @property
    def last_signal(self) -> Signal | None:
        return self._signals[-1] if self._signals else None

    @property
    def win_rate(self) -> float:
        """Return the win rate as a percentage (0-100). Returns -1 if not enough data."""
        if self._total_tracked < 1:
            return -1.0
        return (self._wins / self._total_tracked) * 100.0

    @property
    def win_loss_stats(self) -> dict:
        return {"wins": self._wins, "losses": self._losses,
                "total": self._total_tracked, "rate": self.win_rate}

    def track_signal_outcome(self, signal: Signal, outcome_price: float):
        """Track whether a signal was correct based on outcome price."""
        self._total_tracked += 1
        if signal.direction == "BUY":
            if outcome_price > signal.price:
                self._wins += 1
            else:
                self._losses += 1
        else:  # SELL
            if outcome_price < signal.price:
                self._wins += 1
            else:
                self._losses += 1

    def analyze(self) -> Signal | None:
        """Run full analysis on current candles and return a signal if conditions are met."""
        candles = self._cb.candles
        if len(candles) < config.MIN_CANDLES_FOR_ANALYSIS:
            return None

        now = time.time()
        if now - self._last_signal_time < self._min_signal_interval:
            return None

        closes = self._cb.get_closes()
        opens, highs, lows, _ = self._cb.get_ohlc_arrays()
        volumes = self._cb.get_volumes()

        if len(closes) < config.MIN_CANDLES_FOR_ANALYSIS:
            return None

        # Detect market regime first (affects scoring)
        self._regime = ind.detect_market_regime(highs, lows, closes)

        # Collect all indicator signals
        scores = {}
        reasons = []
        details = {}

        details["Regime"] = f"{self._regime['regime'].upper()} (conf:{self._regime.get('confidence', 0):.0%})"

        # --- Original 14 indicators ---
        self._analyze_rsi(closes, scores, reasons, details)
        self._analyze_macd(closes, scores, reasons, details)
        self._analyze_bollinger(closes, scores, reasons, details)
        self._analyze_ema_cross(closes, scores, reasons, details)
        self._analyze_sma_trend(closes, scores, reasons, details)
        self._analyze_stochastic(highs, lows, closes, scores, reasons, details)
        self._analyze_cci(highs, lows, closes, scores, reasons, details)
        self._analyze_williams(highs, lows, closes, scores, reasons, details)
        self._analyze_adx(highs, lows, closes, scores, reasons, details)
        self._analyze_ichimoku(highs, lows, closes, scores, reasons, details)
        self._analyze_psar(highs, lows, scores, reasons, details)
        self._analyze_patterns(candles, scores, reasons, details)
        self._analyze_support_resistance(highs, lows, closes, scores, reasons, details)
        self._analyze_trend_strength(closes, scores, reasons, details)

        # --- New indicators ---
        self._analyze_roc(closes, scores, reasons, details)
        self._analyze_momentum(closes, scores, reasons, details)
        self._analyze_hull_ma(closes, scores, reasons, details)
        self._analyze_dema_tema(closes, scores, reasons, details)
        self._analyze_trix(closes, scores, reasons, details)
        self._analyze_keltner(highs, lows, closes, scores, reasons, details)
        self._analyze_elder_ray(highs, lows, closes, scores, reasons, details)
        self._analyze_aroon(highs, lows, scores, reasons, details)

        # --- Advanced accuracy analyzers ---
        self._analyze_fibonacci(highs, lows, closes, scores, reasons, details)
        self._analyze_price_action(highs, lows, closes, scores, reasons, details)
        self._analyze_multi_divergence(closes, highs, lows, scores, reasons, details)
        self._analyze_ma_ribbon(closes, scores, reasons, details)
        self._analyze_volume_context(volumes, closes, scores, reasons, details)

        # --- New accuracy analyzers ---
        self._analyze_supertrend(highs, lows, closes, scores, reasons, details)
        self._analyze_squeeze_momentum(highs, lows, closes, scores, reasons, details)
        self._analyze_stoch_rsi(closes, scores, reasons, details)
        self._analyze_fisher_transform(highs, lows, scores, reasons, details)
        self._analyze_mfi(highs, lows, closes, volumes, scores, reasons, details)
        self._analyze_mcginley(closes, scores, reasons, details)
        self._analyze_linear_regression(closes, scores, reasons, details)
        self._analyze_candle_strength(opens, highs, lows, closes, scores, reasons, details)
        self._analyze_trend_exhaustion(closes, highs, lows, scores, reasons, details)
        self._analyze_volume_price(closes, volumes, scores, reasons, details)
        self._analyze_consecutive_candles(closes, opens, scores, reasons, details)

        # --- Multi-timeframe confirmation ---
        mtf_agreement = self._analyze_mtf_confirmation(scores, reasons, details)

        # Calculate weighted final score with confluence
        buy_score, sell_score, confluence = self._calculate_weighted_score(scores)

        # Debug: show analysis scores
        print(f"  [Analyze] BUY={buy_score:.1f} SELL={sell_score:.1f} Conf={confluence}/8 MTF={mtf_agreement} Regime={self._regime.get('regime','?')}")

        # Generate signal with adaptive thresholds
        signal = self._generate_signal(buy_score, sell_score, closes[-1],
                                       reasons, details, confluence, scores,
                                       mtf_agreement=mtf_agreement)

        if signal:
            self._signals.append(signal)
            self._last_signal_time = now

        return signal

    # -----------------------------------------------------------------------
    # Original indicator analysis methods
    # -----------------------------------------------------------------------

    def _analyze_rsi(self, closes, scores, reasons, details):
        rsi_values = ind.rsi(closes)
        val = rsi_values[-1] if not np.isnan(rsi_values[-1]) else None
        details["RSI"] = f"{val:.1f}" if val else "N/A"

        if val is not None:
            if val < config.RSI_OVERSOLD:
                scores["rsi"] = 1
                reasons.append(f"RSI oversold ({val:.1f})")
            elif val > config.RSI_OVERBOUGHT:
                scores["rsi"] = -1
                reasons.append(f"RSI overbought ({val:.1f})")
            elif val < 45:
                scores["rsi"] = 0.3
            elif val > 55:
                scores["rsi"] = -0.3
            else:
                scores["rsi"] = 0

            # RSI divergence
            if len(rsi_values) >= 10:
                recent_rsi = rsi_values[-5:]
                recent_close = closes[-5:]
                valid_rsi = recent_rsi[~np.isnan(recent_rsi)]
                if len(valid_rsi) >= 3:
                    if recent_close[-1] < recent_close[0] and valid_rsi[-1] > valid_rsi[0]:
                        scores["rsi"] = max(scores["rsi"], 0.5)
                        reasons.append("RSI bullish divergence")
                    elif recent_close[-1] > recent_close[0] and valid_rsi[-1] < valid_rsi[0]:
                        scores["rsi"] = min(scores["rsi"], -0.5)
                        reasons.append("RSI bearish divergence")

    def _analyze_macd(self, closes, scores, reasons, details):
        macd_line, signal_line, histogram = ind.macd(closes)
        m = macd_line[-1] if not np.isnan(macd_line[-1]) else None
        s = signal_line[-1] if not np.isnan(signal_line[-1]) else None
        h = histogram[-1] if not np.isnan(histogram[-1]) else None
        details["MACD"] = f"M:{m:.5f} S:{s:.5f} H:{h:.5f}" if all(x is not None for x in [m, s, h]) else "N/A"

        if m is not None and s is not None:
            if m > s:
                scores["macd"] = 0.8
                reasons.append("MACD bullish (above signal)")
            else:
                scores["macd"] = -0.8
                reasons.append("MACD bearish (below signal)")

            # Crossover detection
            if len(macd_line) >= 2 and not np.isnan(macd_line[-2]) and not np.isnan(signal_line[-2]):
                prev_diff = macd_line[-2] - signal_line[-2]
                curr_diff = m - s
                if prev_diff <= 0 and curr_diff > 0:
                    scores["macd"] = 1
                    reasons.append("MACD bullish crossover!")
                elif prev_diff >= 0 and curr_diff < 0:
                    scores["macd"] = -1
                    reasons.append("MACD bearish crossover!")

            # Histogram momentum
            if h is not None and len(histogram) >= 2:
                prev_h = histogram[-2] if not np.isnan(histogram[-2]) else None
                if prev_h is not None:
                    if h > 0 and h > prev_h:
                        scores["macd"] = max(scores.get("macd", 0), 0.6)
                    elif h < 0 and h < prev_h:
                        scores["macd"] = min(scores.get("macd", 0), -0.6)

    def _analyze_bollinger(self, closes, scores, reasons, details):
        upper, middle, lower = ind.bollinger_bands(closes)
        u = upper[-1] if not np.isnan(upper[-1]) else None
        m = middle[-1] if not np.isnan(middle[-1]) else None
        l_val = lower[-1] if not np.isnan(lower[-1]) else None
        price = closes[-1]
        details["Bollinger"] = f"U:{u:.5f} M:{m:.5f} L:{l_val:.5f}" if all(x is not None for x in [u, m, l_val]) else "N/A"

        if u is not None and l_val is not None:
            bb_width = u - l_val
            if bb_width > 0:
                position = (price - l_val) / bb_width

                if price <= l_val:
                    scores["bollinger"] = 1
                    reasons.append("Price at Bollinger lower band (oversold)")
                elif price >= u:
                    scores["bollinger"] = -1
                    reasons.append("Price at Bollinger upper band (overbought)")
                elif position < 0.3:
                    scores["bollinger"] = 0.5
                    reasons.append("Price near Bollinger lower band")
                elif position > 0.7:
                    scores["bollinger"] = -0.5
                    reasons.append("Price near Bollinger upper band")
                else:
                    scores["bollinger"] = 0

                if m and bb_width / m < 0.01:
                    reasons.append("Bollinger squeeze detected (breakout imminent)")

    def _analyze_ema_cross(self, closes, scores, reasons, details):
        ema_short = ind.ema(closes, config.EMA_SHORT)
        ema_medium = ind.ema(closes, config.EMA_MEDIUM)
        ema_long_arr = ind.ema(closes, config.EMA_LONG)

        s_val = ema_short[-1] if not np.isnan(ema_short[-1]) else None
        m_val = ema_medium[-1] if not np.isnan(ema_medium[-1]) else None
        l_val = ema_long_arr[-1] if not np.isnan(ema_long_arr[-1]) else None
        details["EMA"] = f"S:{s_val:.5f} M:{m_val:.5f} L:{l_val:.5f}" if all(x is not None for x in [s_val, m_val, l_val]) else "N/A"

        if s_val and m_val:
            if s_val > m_val:
                scores["ema_cross"] = 0.7
            else:
                scores["ema_cross"] = -0.7

            if len(ema_short) >= 2 and not np.isnan(ema_short[-2]) and not np.isnan(ema_medium[-2]):
                if ema_short[-2] <= ema_medium[-2] and s_val > m_val:
                    scores["ema_cross"] = 1
                    reasons.append("EMA golden cross (9/21)!")
                elif ema_short[-2] >= ema_medium[-2] and s_val < m_val:
                    scores["ema_cross"] = -1
                    reasons.append("EMA death cross (9/21)!")

            if l_val:
                if s_val > m_val > l_val:
                    reasons.append("EMAs aligned bullish (9>21>50)")
                    scores["ema_cross"] = max(scores.get("ema_cross", 0), 0.8)
                elif s_val < m_val < l_val:
                    reasons.append("EMAs aligned bearish (9<21<50)")
                    scores["ema_cross"] = min(scores.get("ema_cross", 0), -0.8)

    def _analyze_sma_trend(self, closes, scores, reasons, details):
        sma_short = ind.sma(closes, config.SMA_SHORT)
        sma_long = ind.sma(closes, config.SMA_LONG)

        s_val = sma_short[-1] if not np.isnan(sma_short[-1]) else None
        l_val = sma_long[-1] if not np.isnan(sma_long[-1]) else None
        details["SMA"] = f"S:{s_val:.5f} L:{l_val:.5f}" if all(x is not None for x in [s_val, l_val]) else "N/A"

        if s_val and l_val:
            if s_val > l_val:
                scores["sma_trend"] = 0.6
                reasons.append("SMA trend bullish")
            else:
                scores["sma_trend"] = -0.6
                reasons.append("SMA trend bearish")

    def _analyze_stochastic(self, highs, lows, closes, scores, reasons, details):
        k_vals, d_vals = ind.stochastic(highs, lows, closes)
        k = k_vals[-1] if not np.isnan(k_vals[-1]) else None
        d = d_vals[-1] if not np.isnan(d_vals[-1]) else None
        details["Stochastic"] = f"K:{k:.1f} D:{d:.1f}" if all(x is not None for x in [k, d]) else "N/A"

        if k is not None:
            if k < config.STOCHASTIC_OVERSOLD:
                scores["stochastic"] = 1
                reasons.append(f"Stochastic oversold (K={k:.1f})")
            elif k > config.STOCHASTIC_OVERBOUGHT:
                scores["stochastic"] = -1
                reasons.append(f"Stochastic overbought (K={k:.1f})")
            else:
                scores["stochastic"] = 0

            if k is not None and d is not None:
                if len(k_vals) >= 2 and not np.isnan(k_vals[-2]) and not np.isnan(d_vals[-2]):
                    if k_vals[-2] <= d_vals[-2] and k > d:
                        scores["stochastic"] = max(scores.get("stochastic", 0), 0.8)
                        reasons.append("Stochastic bullish crossover")
                    elif k_vals[-2] >= d_vals[-2] and k < d:
                        scores["stochastic"] = min(scores.get("stochastic", 0), -0.8)
                        reasons.append("Stochastic bearish crossover")

    def _analyze_cci(self, highs, lows, closes, scores, reasons, details):
        cci_vals = ind.cci(highs, lows, closes)
        val = cci_vals[-1] if not np.isnan(cci_vals[-1]) else None
        details["CCI"] = f"{val:.1f}" if val else "N/A"

        if val is not None:
            if val < config.CCI_OVERSOLD:
                scores["cci"] = 1
                reasons.append(f"CCI oversold ({val:.1f})")
            elif val > config.CCI_OVERBOUGHT:
                scores["cci"] = -1
                reasons.append(f"CCI overbought ({val:.1f})")
            else:
                scores["cci"] = 0

    def _analyze_williams(self, highs, lows, closes, scores, reasons, details):
        wr_vals = ind.williams_r(highs, lows, closes)
        val = wr_vals[-1] if not np.isnan(wr_vals[-1]) else None
        details["Williams %R"] = f"{val:.1f}" if val else "N/A"

        if val is not None:
            if val < config.WILLIAMS_R_OVERSOLD:
                scores["williams_r"] = 1
                reasons.append(f"Williams %R oversold ({val:.1f})")
            elif val > config.WILLIAMS_R_OVERBOUGHT:
                scores["williams_r"] = -1
                reasons.append(f"Williams %R overbought ({val:.1f})")
            else:
                scores["williams_r"] = 0

    def _analyze_adx(self, highs, lows, closes, scores, reasons, details):
        adx_vals, plus_di, minus_di = ind.adx(highs, lows, closes)
        adx_v = adx_vals[-1] if not np.isnan(adx_vals[-1]) else None
        pdi = plus_di[-1] if not np.isnan(plus_di[-1]) else None
        mdi = minus_di[-1] if not np.isnan(minus_di[-1]) else None
        details["ADX"] = f"ADX:{adx_v:.1f} +DI:{pdi:.1f} -DI:{mdi:.1f}" if all(x is not None for x in [adx_v, pdi, mdi]) else "N/A"

        if adx_v is not None and adx_v > config.ADX_STRONG_TREND:
            if pdi is not None and mdi is not None:
                if pdi > mdi:
                    scores["adx"] = 0.8
                    reasons.append(f"ADX strong uptrend ({adx_v:.1f})")
                else:
                    scores["adx"] = -0.8
                    reasons.append(f"ADX strong downtrend ({adx_v:.1f})")
            else:
                scores["adx"] = 0
        else:
            scores["adx"] = 0

    def _analyze_ichimoku(self, highs, lows, closes, scores, reasons, details):
        ich = ind.ichimoku(highs, lows, closes)
        tenkan = ich["tenkan_sen"][-1] if not np.isnan(ich["tenkan_sen"][-1]) else None
        kijun = ich["kijun_sen"][-1] if not np.isnan(ich["kijun_sen"][-1]) else None
        span_a = ich["senkou_a"][-1] if not np.isnan(ich["senkou_a"][-1]) else None
        span_b = ich["senkou_b"][-1] if not np.isnan(ich["senkou_b"][-1]) else None
        price = closes[-1]
        details["Ichimoku"] = f"T:{tenkan:.5f} K:{kijun:.5f}" if tenkan and kijun else "N/A"

        if tenkan is not None and kijun is not None:
            if tenkan > kijun:
                scores["ichimoku"] = 0.6
                reasons.append("Ichimoku bullish (Tenkan > Kijun)")
            else:
                scores["ichimoku"] = -0.6
                reasons.append("Ichimoku bearish (Tenkan < Kijun)")

            if span_a is not None and span_b is not None:
                cloud_top = max(span_a, span_b)
                cloud_bottom = min(span_a, span_b)
                if price > cloud_top:
                    scores["ichimoku"] = max(scores.get("ichimoku", 0), 0.8)
                    reasons.append("Price above Ichimoku cloud")
                elif price < cloud_bottom:
                    scores["ichimoku"] = min(scores.get("ichimoku", 0), -0.8)
                    reasons.append("Price below Ichimoku cloud")

    def _analyze_psar(self, highs, lows, scores, reasons, details):
        sar_vals, direction = ind.parabolic_sar(highs, lows)
        d = direction[-1] if len(direction) > 0 else None
        sar = sar_vals[-1] if not np.isnan(sar_vals[-1]) else None
        details["PSAR"] = f"SAR:{sar:.5f} Dir:{'UP' if d == 1 else 'DOWN'}" if sar else "N/A"

        if d is not None:
            if d == 1:
                scores["parabolic_sar"] = 0.7
                reasons.append("Parabolic SAR uptrend")
            else:
                scores["parabolic_sar"] = -0.7
                reasons.append("Parabolic SAR downtrend")

            if len(direction) >= 2:
                if direction[-2] == -1 and direction[-1] == 1:
                    scores["parabolic_sar"] = 1
                    reasons.append("Parabolic SAR flip to uptrend!")
                elif direction[-2] == 1 and direction[-1] == -1:
                    scores["parabolic_sar"] = -1
                    reasons.append("Parabolic SAR flip to downtrend!")

    def _analyze_patterns(self, candles, scores, reasons, details):
        patterns = detect_all_patterns(candles)
        direction, confidence, count = get_pattern_consensus(patterns)

        active_names = [name for name, (d, _r) in patterns.items() if d != 0]
        details["Patterns"] = ", ".join(active_names) if active_names else "None detected"

        if direction != 0 and count > 0:
            # Use confidence directly (weighted by reliability)
            strength = min(confidence * (1 + count * 0.15), 1.0)
            scores["candlestick_patterns"] = direction * strength
            reasons.append(f"Candlestick: {', '.join(active_names[:5])}")

    def _analyze_support_resistance(self, highs, lows, closes, scores, reasons, details):
        supports, resistances = ind.find_support_resistance(highs, lows, closes)
        price = closes[-1]
        details["S/R"] = f"Sup:{[f'{s:.5f}' for s in supports[:3]]} Res:{[f'{r:.5f}' for r in resistances[:3]]}"

        if supports or resistances:
            for s_level in supports:
                dist = (price - s_level) / price * 100
                if 0 < dist < 0.3:
                    scores["support_resistance"] = 0.8
                    reasons.append(f"Near support level ({s_level:.5f})")
                    break

            for r_level in resistances:
                dist = (r_level - price) / price * 100
                if 0 < dist < 0.3:
                    scores["support_resistance"] = scores.get("support_resistance", 0) - 0.8
                    reasons.append(f"Near resistance level ({r_level:.5f})")
                    break

    def _analyze_trend_strength(self, closes, scores, reasons, details):
        ts = ind.trend_strength(closes)
        details["Trend"] = f"{ts['label']} ({ts['strength']:.0f}%)"

        if ts["direction"] != 0:
            strength = ts["strength"] / 100.0
            scores["trend_strength"] = ts["direction"] * strength
            reasons.append(f"Trend: {ts['label']}")

    # -----------------------------------------------------------------------
    # New indicator analysis methods
    # -----------------------------------------------------------------------

    def _analyze_roc(self, closes, scores, reasons, details):
        roc_vals = ind.roc(closes, config.ROC_PERIOD)
        val = roc_vals[-1] if not np.isnan(roc_vals[-1]) else None
        details["ROC"] = f"{val:.3f}%" if val is not None else "N/A"

        if val is not None:
            if val > 1.0:
                scores["roc"] = 0.8
                reasons.append(f"ROC strong bullish ({val:.2f}%)")
            elif val > 0.3:
                scores["roc"] = 0.5
            elif val < -1.0:
                scores["roc"] = -0.8
                reasons.append(f"ROC strong bearish ({val:.2f}%)")
            elif val < -0.3:
                scores["roc"] = -0.5
            else:
                scores["roc"] = 0

            # Zero-line crossover
            if len(roc_vals) >= 2:
                prev = roc_vals[-2] if not np.isnan(roc_vals[-2]) else None
                if prev is not None:
                    if prev <= 0 and val > 0:
                        scores["roc"] = max(scores["roc"], 0.7)
                        reasons.append("ROC crossed above zero")
                    elif prev >= 0 and val < 0:
                        scores["roc"] = min(scores["roc"], -0.7)
                        reasons.append("ROC crossed below zero")

    def _analyze_momentum(self, closes, scores, reasons, details):
        mom_vals = ind.momentum(closes, config.MOMENTUM_PERIOD)
        val = mom_vals[-1] if not np.isnan(mom_vals[-1]) else None
        details["Momentum"] = f"{val:.5f}" if val is not None else "N/A"

        if val is not None:
            avg_price = np.mean(closes[-20:]) if len(closes) >= 20 else closes[-1]
            pct = (val / avg_price * 100) if avg_price != 0 else 0

            if pct > 0.5:
                scores["momentum"] = 0.7
                reasons.append(f"Strong positive momentum")
            elif pct > 0.1:
                scores["momentum"] = 0.4
            elif pct < -0.5:
                scores["momentum"] = -0.7
                reasons.append(f"Strong negative momentum")
            elif pct < -0.1:
                scores["momentum"] = -0.4
            else:
                scores["momentum"] = 0

    def _analyze_hull_ma(self, closes, scores, reasons, details):
        hull = ind.hull_ma(closes, config.HULL_MA_PERIOD)
        val = hull[-1] if not np.isnan(hull[-1]) else None
        price = closes[-1]
        details["Hull MA"] = f"{val:.5f}" if val is not None else "N/A"

        if val is not None:
            if price > val:
                scores["hull_ma"] = 0.6
            else:
                scores["hull_ma"] = -0.6

            # Hull MA slope (direction change)
            if len(hull) >= 3:
                prev1 = hull[-2] if not np.isnan(hull[-2]) else None
                prev2 = hull[-3] if not np.isnan(hull[-3]) else None
                if prev1 is not None and prev2 is not None:
                    if val > prev1 > prev2:
                        scores["hull_ma"] = max(scores["hull_ma"], 0.8)
                        reasons.append("Hull MA accelerating up")
                    elif val < prev1 < prev2:
                        scores["hull_ma"] = min(scores["hull_ma"], -0.8)
                        reasons.append("Hull MA accelerating down")
                    # Slope reversal
                    if prev1 <= prev2 and val > prev1:
                        scores["hull_ma"] = 0.9
                        reasons.append("Hull MA turning bullish!")
                    elif prev1 >= prev2 and val < prev1:
                        scores["hull_ma"] = -0.9
                        reasons.append("Hull MA turning bearish!")

    def _analyze_dema_tema(self, closes, scores, reasons, details):
        dema_vals = ind.dema(closes, config.DEMA_PERIOD)
        tema_vals = ind.tema(closes, config.TEMA_PERIOD)
        dv = dema_vals[-1] if not np.isnan(dema_vals[-1]) else None
        tv = tema_vals[-1] if not np.isnan(tema_vals[-1]) else None
        price = closes[-1]
        details["DEMA/TEMA"] = f"D:{dv:.5f} T:{tv:.5f}" if dv and tv else "N/A"

        if dv is not None and tv is not None:
            # DEMA/TEMA crossover (faster vs slower smoothing)
            if tv > dv and price > tv:
                scores["dema_tema"] = 0.7
                reasons.append("TEMA above DEMA, price above both (bullish)")
            elif tv < dv and price < tv:
                scores["dema_tema"] = -0.7
                reasons.append("TEMA below DEMA, price below both (bearish)")
            elif price > tv:
                scores["dema_tema"] = 0.4
            elif price < tv:
                scores["dema_tema"] = -0.4
            else:
                scores["dema_tema"] = 0

    def _analyze_trix(self, closes, scores, reasons, details):
        trix_vals = ind.trix(closes, config.TRIX_PERIOD)
        val = trix_vals[-1] if not np.isnan(trix_vals[-1]) else None
        details["TRIX"] = f"{val:.4f}" if val is not None else "N/A"

        if val is not None:
            if val > 0:
                scores["trix"] = 0.6
            else:
                scores["trix"] = -0.6

            # Zero-line crossover
            if len(trix_vals) >= 2:
                prev = trix_vals[-2] if not np.isnan(trix_vals[-2]) else None
                if prev is not None:
                    if prev <= 0 and val > 0:
                        scores["trix"] = 0.9
                        reasons.append("TRIX crossed above zero (bullish)")
                    elif prev >= 0 and val < 0:
                        scores["trix"] = -0.9
                        reasons.append("TRIX crossed below zero (bearish)")

    def _analyze_keltner(self, highs, lows, closes, scores, reasons, details):
        upper, middle, lower = ind.keltner_channels(highs, lows, closes)
        u = upper[-1] if not np.isnan(upper[-1]) else None
        m = middle[-1] if not np.isnan(middle[-1]) else None
        lo = lower[-1] if not np.isnan(lower[-1]) else None
        price = closes[-1]
        details["Keltner"] = f"U:{u:.5f} M:{m:.5f} L:{lo:.5f}" if all(x is not None for x in [u, m, lo]) else "N/A"

        if u is not None and lo is not None:
            if price <= lo:
                scores["keltner"] = 0.8
                reasons.append("Price at Keltner lower channel (oversold)")
            elif price >= u:
                scores["keltner"] = -0.8
                reasons.append("Price at Keltner upper channel (overbought)")
            elif price < m:
                scores["keltner"] = 0.3
            elif price > m:
                scores["keltner"] = -0.3
            else:
                scores["keltner"] = 0

    def _analyze_elder_ray(self, highs, lows, closes, scores, reasons, details):
        bull, bear = ind.elder_ray(highs, lows, closes)
        bv = bull[-1] if not np.isnan(bull[-1]) else None
        brv = bear[-1] if not np.isnan(bear[-1]) else None
        details["Elder Ray"] = f"Bull:{bv:.5f} Bear:{brv:.5f}" if bv is not None and brv is not None else "N/A"

        if bv is not None and brv is not None:
            if bv > 0 and brv > 0:
                scores["elder_ray"] = 0.8
                reasons.append("Elder Ray strong bullish")
            elif bv < 0 and brv < 0:
                scores["elder_ray"] = -0.8
                reasons.append("Elder Ray strong bearish")
            elif bv > 0:
                scores["elder_ray"] = 0.4
            elif brv < 0:
                scores["elder_ray"] = -0.4
            else:
                scores["elder_ray"] = 0

            # Reversal detection
            if len(bear) >= 2:
                prev_bear = bear[-2] if not np.isnan(bear[-2]) else None
                if prev_bear is not None and prev_bear < 0 and brv > prev_bear and bv > 0:
                    scores["elder_ray"] = max(scores["elder_ray"], 0.7)
                    reasons.append("Elder Ray bear power recovering")

    def _analyze_aroon(self, highs, lows, scores, reasons, details):
        up, down, osc = ind.aroon(highs, lows)
        u = up[-1] if not np.isnan(up[-1]) else None
        d = down[-1] if not np.isnan(down[-1]) else None
        o = osc[-1] if not np.isnan(osc[-1]) else None
        details["Aroon"] = f"Up:{u:.0f} Dn:{d:.0f} Osc:{o:.0f}" if all(x is not None for x in [u, d, o]) else "N/A"

        if u is not None and d is not None:
            if u > 70 and d < 30:
                scores["aroon"] = 0.8
                reasons.append(f"Aroon strong uptrend (Up:{u:.0f})")
            elif d > 70 and u < 30:
                scores["aroon"] = -0.8
                reasons.append(f"Aroon strong downtrend (Dn:{d:.0f})")
            elif u > d:
                scores["aroon"] = 0.4
            elif d > u:
                scores["aroon"] = -0.4
            else:
                scores["aroon"] = 0

            # Aroon crossover
            if len(up) >= 2 and not np.isnan(up[-2]) and not np.isnan(down[-2]):
                if up[-2] <= down[-2] and u > d:
                    scores["aroon"] = max(scores["aroon"], 0.7)
                    reasons.append("Aroon bullish crossover")
                elif up[-2] >= down[-2] and d > u:
                    scores["aroon"] = min(scores["aroon"], -0.7)
                    reasons.append("Aroon bearish crossover")

    # -----------------------------------------------------------------------
    # Advanced accuracy analysis methods
    # -----------------------------------------------------------------------

    def _analyze_fibonacci(self, highs, lows, closes, scores, reasons, details):
        """Check if price is near Fibonacci retracement levels."""
        lookback = min(50, len(closes))
        if lookback < 10:
            return
        fib = ind.fibonacci_levels(highs[-lookback:], lows[-lookback:])
        levels = fib.get('levels', {})
        if not levels:
            return
        price = closes[-1]
        sh = fib['swing_high']
        sl = fib['swing_low']
        price_range = sh - sl
        if price_range <= 0:
            return

        details["Fibonacci"] = f"H:{sh:.5f} L:{sl:.5f}"

        # Key reversal levels: 0.382, 0.5, 0.618
        key_levels = [
            (levels.get('0.382', 0), '38.2%'), (levels.get('0.5', 0), '50%'),
            (levels.get('0.618', 0), '61.8%'), (levels.get('0.236', 0), '23.6%'),
        ]
        proximity_threshold = price_range * 0.02  # within 2% of range

        for level, name in key_levels:
            if level == 0:
                continue
            dist = abs(price - level)
            if dist < proximity_threshold:
                if price >= level and len(closes) >= 2 and closes[-1] > closes[-2]:
                    # Price at/above support and bouncing UP → BUY
                    scores["fibonacci"] = 0.7
                    reasons.append(f"Price bouncing off Fib {name} support ({level:.5f})")
                elif price <= level and len(closes) >= 2 and closes[-1] < closes[-2]:
                    # Price at/below resistance and falling → SELL
                    scores["fibonacci"] = -0.7
                    reasons.append(f"Price rejected at Fib {name} resistance ({level:.5f})")
                break

        # Trend continuation: price above 50% = bullish structure
        if "fibonacci" not in scores:
            mid = levels.get('0.5', 0)
            if mid and price > mid:
                scores["fibonacci"] = 0.3
            elif mid and price < mid:
                scores["fibonacci"] = -0.3
            else:
                scores["fibonacci"] = 0

    def _analyze_price_action(self, highs, lows, closes, scores, reasons, details):
        """Detect HH/HL (uptrend) or LH/LL (downtrend) structure."""
        if len(closes) < 15:
            return
        pa = ind.price_action_structure(highs, lows)
        pa_dir = pa['direction']
        pa_str = pa['strength']
        pa_pat = pa['pattern']
        details["Price Action"] = f"{pa_pat} (str:{pa_str:.0%})"

        if pa_dir == 1 and pa_str >= 0.7:
            scores["price_action"] = 0.9
            reasons.append(f"Strong uptrend structure ({pa_pat})")
        elif pa_dir == 1 and pa_str >= 0.4:
            scores["price_action"] = 0.6
            reasons.append(f"Uptrend structure ({pa_pat})")
        elif pa_dir == -1 and pa_str >= 0.7:
            scores["price_action"] = -0.9
            reasons.append(f"Strong downtrend structure ({pa_pat})")
        elif pa_dir == -1 and pa_str >= 0.4:
            scores["price_action"] = -0.6
            reasons.append(f"Downtrend structure ({pa_pat})")
        else:
            scores["price_action"] = 0

    def _analyze_multi_divergence(self, closes, highs, lows, scores, reasons, details):
        """Check for multi-indicator divergence (RSI + MACD + Stochastic)."""
        if len(closes) < 20:
            return
        div = ind.multi_divergence(closes, highs, lows)
        div_type = div['type']
        div_count = div['count']
        div_dir = div['direction']
        details["Multi-Div"] = f"{div_type.capitalize()} ({div_count} indicators)"

        if div_type == "bullish" and div_count >= 3:
            scores["multi_divergence"] = 1.0
            reasons.append(f"Triple bullish divergence ({div_count} indicators)!")
        elif div_type == "bullish" and div_count >= 2:
            scores["multi_divergence"] = 0.8
            reasons.append(f"Double bullish divergence ({div_count} indicators)")
        elif div_type == "bearish" and div_count >= 3:
            scores["multi_divergence"] = -1.0
            reasons.append(f"Triple bearish divergence ({div_count} indicators)!")
        elif div_type == "bearish" and div_count >= 2:
            scores["multi_divergence"] = -0.8
            reasons.append(f"Double bearish divergence ({div_count} indicators)")
        else:
            scores["multi_divergence"] = 0

    def _analyze_ma_ribbon(self, closes, scores, reasons, details):
        """Analyze MA ribbon alignment for trend clarity."""
        if len(closes) < 60:
            return
        ribbon = ind.ma_ribbon(closes)
        alignment = ribbon['alignment']
        direction = ribbon['direction']
        details["MA Ribbon"] = f"Align:{alignment:.0%} Dir:{'UP' if direction > 0 else 'DOWN' if direction < 0 else 'FLAT'}"

        if alignment > 0.8 and direction > 0:
            scores["ma_ribbon"] = 0.9
            reasons.append(f"MA ribbon fully aligned bullish ({alignment:.0%})")
        elif alignment > 0.6 and direction > 0:
            scores["ma_ribbon"] = 0.6
            reasons.append(f"MA ribbon aligned bullish ({alignment:.0%})")
        elif alignment > 0.8 and direction < 0:
            scores["ma_ribbon"] = -0.9
            reasons.append(f"MA ribbon fully aligned bearish ({alignment:.0%})")
        elif alignment > 0.6 and direction < 0:
            scores["ma_ribbon"] = -0.6
            reasons.append(f"MA ribbon aligned bearish ({alignment:.0%})")
        else:
            scores["ma_ribbon"] = 0

    def _analyze_volume_context(self, volumes, closes, scores, reasons, details):
        """Check volume confirmation — directional based on recent price move."""
        if volumes is None or len(volumes) < 10:
            return
        rel_vol = ind.relative_volume(volumes)
        details["Volume"] = f"RelVol:{rel_vol:.2f}x"

        # Determine recent price direction to make volume directional
        price_dir = 0
        if len(closes) >= 5:
            if closes[-1] > closes[-5]:
                price_dir = 1  # price rising
            elif closes[-1] < closes[-5]:
                price_dir = -1  # price falling

        # High volume confirms current direction, low volume = weak/neutral
        if rel_vol > 2.0:
            scores["volume_context"] = price_dir * 0.5
            reasons.append(f"Very high volume ({rel_vol:.1f}x avg) — strong confirmation")
        elif rel_vol > 1.5:
            scores["volume_context"] = price_dir * 0.3
            reasons.append(f"High volume ({rel_vol:.1f}x avg)")
        elif rel_vol < 0.5:
            # Low volume = weak move, slight counter-direction penalty
            scores["volume_context"] = -price_dir * 0.2
            reasons.append(f"Low volume ({rel_vol:.1f}x avg) — weak move")
        else:
            scores["volume_context"] = 0

    # -----------------------------------------------------------------------
    # New accuracy analysis methods
    # -----------------------------------------------------------------------

    def _analyze_supertrend(self, highs, lows, closes, scores, reasons, details):
        """Supertrend — ATR-based trend following. Very reliable for direction."""
        st_line, st_dir = ind.supertrend(highs, lows, closes,
                                         config.SUPERTREND_PERIOD,
                                         config.SUPERTREND_MULTIPLIER)
        d = st_dir[-1] if len(st_dir) > 0 else 0
        st_val = st_line[-1] if not np.isnan(st_line[-1]) else None
        details["Supertrend"] = f"{'UP' if d == 1 else 'DOWN'} ST:{st_val:.5f}" if st_val else "N/A"

        if d == 1:
            scores["supertrend"] = 0.7
            reasons.append("Supertrend bullish")
        elif d == -1:
            scores["supertrend"] = -0.7
            reasons.append("Supertrend bearish")
        else:
            scores["supertrend"] = 0

        # Supertrend flip detection (very strong signal)
        if len(st_dir) >= 2:
            if st_dir[-2] == -1 and st_dir[-1] == 1:
                scores["supertrend"] = 1.0
                reasons.append("Supertrend flipped BULLISH!")
            elif st_dir[-2] == 1 and st_dir[-1] == -1:
                scores["supertrend"] = -1.0
                reasons.append("Supertrend flipped BEARISH!")

    def _analyze_squeeze_momentum(self, highs, lows, closes, scores, reasons, details):
        """Squeeze Momentum — BB inside Keltner = squeeze, then momentum fires."""
        sq = ind.squeeze_momentum(highs, lows, closes)
        squeeze_on = sq["squeeze_on"]
        mom = sq["momentum"]

        is_squeeze = squeeze_on[-1] if len(squeeze_on) > 0 else False
        mom_val = mom[-1] if not np.isnan(mom[-1]) else None
        details["Squeeze"] = f"{'ON' if is_squeeze else 'OFF'} Mom:{mom_val:.5f}" if mom_val is not None else "N/A"

        if mom_val is not None:
            # Squeeze just released = powerful breakout signal
            was_squeeze = squeeze_on[-2] if len(squeeze_on) >= 2 else False
            if was_squeeze and not is_squeeze:
                if mom_val > 0:
                    scores["squeeze_momentum"] = 1.0
                    reasons.append("Squeeze released — bullish breakout!")
                else:
                    scores["squeeze_momentum"] = -1.0
                    reasons.append("Squeeze released — bearish breakout!")
            elif is_squeeze:
                scores["squeeze_momentum"] = 0  # squeeze building, no signal yet
                reasons.append("Bollinger squeeze active — breakout imminent")
            elif mom_val > 0:
                # Momentum increasing
                prev_mom = mom[-2] if len(mom) >= 2 and not np.isnan(mom[-2]) else None
                if prev_mom is not None and mom_val > prev_mom:
                    scores["squeeze_momentum"] = 0.7
                    reasons.append("Squeeze momentum increasing (bullish)")
                else:
                    scores["squeeze_momentum"] = 0.4
            elif mom_val < 0:
                prev_mom = mom[-2] if len(mom) >= 2 and not np.isnan(mom[-2]) else None
                if prev_mom is not None and mom_val < prev_mom:
                    scores["squeeze_momentum"] = -0.7
                    reasons.append("Squeeze momentum increasing (bearish)")
                else:
                    scores["squeeze_momentum"] = -0.4
            else:
                scores["squeeze_momentum"] = 0

    def _analyze_stoch_rsi(self, closes, scores, reasons, details):
        """Stochastic RSI — more sensitive than raw RSI or Stochastic alone."""
        k_vals, d_vals = ind.stoch_rsi(closes, config.STOCH_RSI_PERIOD,
                                        config.STOCH_RSI_PERIOD,
                                        config.STOCH_RSI_K, config.STOCH_RSI_D)
        k = k_vals[-1] if not np.isnan(k_vals[-1]) else None
        d = d_vals[-1] if not np.isnan(d_vals[-1]) else None
        details["StochRSI"] = f"K:{k:.1f} D:{d:.1f}" if k is not None and d is not None else "N/A"

        if k is not None:
            if k < 20:
                scores["stoch_rsi"] = 0.8
                reasons.append(f"StochRSI oversold ({k:.0f})")
            elif k > 80:
                scores["stoch_rsi"] = -0.8
                reasons.append(f"StochRSI overbought ({k:.0f})")
            elif k < 40:
                scores["stoch_rsi"] = 0.3
            elif k > 60:
                scores["stoch_rsi"] = -0.3
            else:
                scores["stoch_rsi"] = 0

            # Crossover
            if k is not None and d is not None:
                if len(k_vals) >= 2 and not np.isnan(k_vals[-2]) and not np.isnan(d_vals[-2]):
                    if k_vals[-2] <= d_vals[-2] and k > d:
                        scores["stoch_rsi"] = max(scores.get("stoch_rsi", 0), 0.8)
                        reasons.append("StochRSI bullish crossover")
                    elif k_vals[-2] >= d_vals[-2] and k < d:
                        scores["stoch_rsi"] = min(scores.get("stoch_rsi", 0), -0.8)
                        reasons.append("StochRSI bearish crossover")

    def _analyze_fisher_transform(self, highs, lows, scores, reasons, details):
        """Fisher Transform — normalizes price for clear reversal signals."""
        fisher, trigger = ind.fisher_transform(highs, lows, config.FISHER_PERIOD)
        f_val = fisher[-1] if not np.isnan(fisher[-1]) else None
        t_val = trigger[-1] if not np.isnan(trigger[-1]) else None
        details["Fisher"] = f"F:{f_val:.3f} T:{t_val:.3f}" if f_val is not None and t_val is not None else "N/A"

        if f_val is not None and t_val is not None:
            # Crossover
            if f_val > t_val:
                scores["fisher_transform"] = 0.6
            else:
                scores["fisher_transform"] = -0.6

            # Strong signals at extremes
            if f_val > 1.5 and f_val < t_val:
                scores["fisher_transform"] = -0.9
                reasons.append("Fisher Transform bearish reversal from extreme")
            elif f_val < -1.5 and f_val > t_val:
                scores["fisher_transform"] = 0.9
                reasons.append("Fisher Transform bullish reversal from extreme")

            # Zero-line crossover
            if len(fisher) >= 2:
                prev_f = fisher[-2] if not np.isnan(fisher[-2]) else None
                if prev_f is not None:
                    if prev_f <= 0 and f_val > 0:
                        scores["fisher_transform"] = max(scores["fisher_transform"], 0.7)
                        reasons.append("Fisher crossed above zero (bullish)")
                    elif prev_f >= 0 and f_val < 0:
                        scores["fisher_transform"] = min(scores["fisher_transform"], -0.7)
                        reasons.append("Fisher crossed below zero (bearish)")

    def _analyze_mfi(self, highs, lows, closes, volumes, scores, reasons, details):
        """Money Flow Index — volume-weighted RSI for money flow detection."""
        if volumes is None or len(volumes) < config.MFI_PERIOD + 1:
            return
        mfi_vals = ind.mfi(highs, lows, closes, volumes, config.MFI_PERIOD)
        val = mfi_vals[-1] if not np.isnan(mfi_vals[-1]) else None
        details["MFI"] = f"{val:.1f}" if val is not None else "N/A"

        if val is not None:
            if val < config.MFI_OVERSOLD:
                scores["mfi"] = 0.8
                reasons.append(f"MFI oversold ({val:.0f}) — money flowing in")
            elif val > config.MFI_OVERBOUGHT:
                scores["mfi"] = -0.8
                reasons.append(f"MFI overbought ({val:.0f}) — money flowing out")
            elif val < 35:
                scores["mfi"] = 0.4
            elif val > 65:
                scores["mfi"] = -0.4
            else:
                scores["mfi"] = 0

            # MFI divergence vs price
            if len(mfi_vals) >= 10:
                recent_mfi = mfi_vals[-5:]
                recent_close = closes[-5:]
                valid_mfi = recent_mfi[~np.isnan(recent_mfi)]
                if len(valid_mfi) >= 3:
                    if recent_close[-1] < recent_close[0] and valid_mfi[-1] > valid_mfi[0]:
                        scores["mfi"] = max(scores["mfi"], 0.7)
                        reasons.append("MFI bullish divergence")
                    elif recent_close[-1] > recent_close[0] and valid_mfi[-1] < valid_mfi[0]:
                        scores["mfi"] = min(scores["mfi"], -0.7)
                        reasons.append("MFI bearish divergence")

    def _analyze_mcginley(self, closes, scores, reasons, details):
        """McGinley Dynamic — adaptive MA that avoids whipsaws."""
        mcg = ind.mcginley_dynamic(closes, config.MCGINLEY_PERIOD)
        val = mcg[-1] if not np.isnan(mcg[-1]) else None
        price = closes[-1]
        details["McGinley"] = f"{val:.5f}" if val is not None else "N/A"

        if val is not None:
            if price > val:
                scores["mcginley"] = 0.5
            else:
                scores["mcginley"] = -0.5

            # Slope direction (last 3 values)
            if len(mcg) >= 3:
                prev1 = mcg[-2] if not np.isnan(mcg[-2]) else None
                prev2 = mcg[-3] if not np.isnan(mcg[-3]) else None
                if prev1 is not None and prev2 is not None:
                    if val > prev1 > prev2:
                        scores["mcginley"] = max(scores["mcginley"], 0.7)
                        reasons.append("McGinley Dynamic accelerating up")
                    elif val < prev1 < prev2:
                        scores["mcginley"] = min(scores["mcginley"], -0.7)
                        reasons.append("McGinley Dynamic accelerating down")

    def _analyze_linear_regression(self, closes, scores, reasons, details):
        """Linear Regression Channel — trend direction + price position in channel."""
        lr = ind.linear_regression_channel(closes, config.LINREG_PERIOD)
        r2 = lr["r_squared"]
        slope = lr["norm_slope"]
        value = lr["value"]
        upper = lr["upper"]
        lower = lr["lower"]
        price = closes[-1]
        details["LinReg"] = f"Slope:{slope:.2f} R²:{r2:.2f}" if r2 > 0 else "N/A"

        if r2 < 0.1:
            scores["linear_regression"] = 0
            return

        # Strong trend with high R² = reliable direction
        if r2 > 0.7:
            if slope > 0.5:
                scores["linear_regression"] = 0.9
                reasons.append(f"Strong linear uptrend (R²={r2:.2f})")
            elif slope < -0.5:
                scores["linear_regression"] = -0.9
                reasons.append(f"Strong linear downtrend (R²={r2:.2f})")
            elif slope > 0:
                scores["linear_regression"] = 0.5
            elif slope < 0:
                scores["linear_regression"] = -0.5
            else:
                scores["linear_regression"] = 0
        elif r2 > 0.4:
            if slope > 0.5:
                scores["linear_regression"] = 0.6
            elif slope < -0.5:
                scores["linear_regression"] = -0.6
            elif slope > 0:
                scores["linear_regression"] = 0.3
            else:
                scores["linear_regression"] = -0.3
        else:
            scores["linear_regression"] = 0

        # Price at channel boundaries = reversal potential
        if upper > 0 and lower > 0:
            chan_width = upper - lower
            if chan_width > 0:
                pos = (price - lower) / chan_width
                if pos > 0.95:
                    scores["linear_regression"] = min(scores.get("linear_regression", 0), -0.5)
                    reasons.append("Price at top of regression channel")
                elif pos < 0.05:
                    scores["linear_regression"] = max(scores.get("linear_regression", 0), 0.5)
                    reasons.append("Price at bottom of regression channel")

    def _analyze_candle_strength(self, opens, highs, lows, closes, scores, reasons, details):
        """Candle body quality — strong bodies = reliable signal, doji-heavy = unreliable."""
        csi = ind.candle_strength_index(opens, highs, lows, closes)
        details["Candle Str"] = f"Body:{csi['body_ratio']:.0%} Cons:{csi['consistency']:.0%}"

        direction = csi["direction"]
        strength = csi["strength"]

        if strength > 0.6 and direction != 0:
            scores["candle_strength"] = direction * 0.8
            reasons.append(f"Strong candle confirmation ({'bullish' if direction > 0 else 'bearish'})")
        elif strength > 0.4 and direction != 0:
            scores["candle_strength"] = direction * 0.5
        elif strength < 0.2:
            scores["candle_strength"] = 0
            # Weak candles = no confirmation
        else:
            scores["candle_strength"] = direction * 0.2

    def _analyze_trend_exhaustion(self, closes, highs, lows, scores, reasons, details):
        """Detect trend exhaustion — counter-trend signal when trend is dying."""
        exh = ind.trend_exhaustion(closes, highs, lows)
        details["Exhaustion"] = f"Score:{exh['score']} Dir:{'UP' if exh['direction'] > 0 else 'DOWN' if exh['direction'] < 0 else '—'}"

        if exh["exhausted"]:
            # Exhaustion = opposite direction signal
            if exh["direction"] > 0:
                scores["trend_exhaustion"] = -0.8
                reasons.append("Uptrend exhaustion detected — potential reversal")
            elif exh["direction"] < 0:
                scores["trend_exhaustion"] = 0.8
                reasons.append("Downtrend exhaustion detected — potential reversal")
        elif exh["score"] >= 2:
            if exh["direction"] > 0:
                scores["trend_exhaustion"] = -0.4
            elif exh["direction"] < 0:
                scores["trend_exhaustion"] = 0.4
        else:
            scores["trend_exhaustion"] = 0

    def _analyze_volume_price(self, closes, volumes, scores, reasons, details):
        """Volume-Price confirmation — checks if volume confirms price movement."""
        if volumes is None or len(volumes) < 12:
            return
        vpc = ind.volume_price_confirmation(closes, volumes)
        details["VolPrice"] = vpc["description"]

        score_val = vpc["score"]
        if score_val > 0:
            scores["volume_price"] = 0.6
            if vpc["confirmed"]:
                reasons.append(vpc["description"])
        elif score_val < 0:
            scores["volume_price"] = -0.6
            if vpc["confirmed"]:
                reasons.append(vpc["description"])
        else:
            scores["volume_price"] = 0

    def _analyze_consecutive_candles(self, closes, opens, scores, reasons, details):
        """Consecutive candle streaks — confirms momentum."""
        cc = ind.consecutive_candles(closes, opens)
        streak = cc["streak"]
        direction = cc["direction"]
        details["Streak"] = f"{'↑' if direction > 0 else '↓'}{streak}"

        if streak >= 4:
            scores["consecutive_candles"] = direction * 0.8
            reasons.append(f"{streak} consecutive {'bullish' if direction > 0 else 'bearish'} candles")
        elif streak >= 3:
            scores["consecutive_candles"] = direction * 0.5
        elif streak >= 2:
            scores["consecutive_candles"] = direction * 0.3
        else:
            scores["consecutive_candles"] = 0

    def _analyze_mtf_confirmation(self, scores, reasons, details) -> int:
        """Check if higher timeframes confirm the primary signal direction.
        Returns number of timeframes agreeing.
        """
        if self._mtf is None:
            details["MTF"] = "N/A (no MTF builder)"
            return 0

        # Determine primary direction from current scores
        buy_sum = sum(max(0, v) for v in scores.values())
        sell_sum = sum(abs(min(0, v)) for v in scores.values())
        if buy_sum == 0 and sell_sum == 0:
            return 0
        primary_dir = 1 if buy_sum > sell_sum else -1

        agreement = 0
        mtf_details = []

        for tf, builder in self._mtf.builders.items():
            if tf == self._mtf.primary_tf:
                continue  # skip primary TF
            candles = builder.candles
            if len(candles) < 5:
                mtf_details.append(f"{tf}s:WAIT")
                continue

            htf_closes = builder.get_closes()
            if len(htf_closes) < 5:
                mtf_details.append(f"{tf}s:WAIT")
                continue

            # Quick trend assessment on this timeframe
            htf_dir = 0
            # EMA cross
            if len(htf_closes) >= 21:
                ema_s = ind.ema(htf_closes, min(9, len(htf_closes) - 1))
                ema_l = ind.ema(htf_closes, min(21, len(htf_closes) - 1))
                if not np.isnan(ema_s[-1]) and not np.isnan(ema_l[-1]):
                    if ema_s[-1] > ema_l[-1]:
                        htf_dir += 1
                    else:
                        htf_dir -= 1

            # Recent candle direction
            if htf_closes[-1] > htf_closes[-2]:
                htf_dir += 1
            else:
                htf_dir -= 1

            # RSI direction
            if len(htf_closes) >= 14:
                htf_rsi = ind.rsi(htf_closes)
                if not np.isnan(htf_rsi[-1]):
                    if htf_rsi[-1] > 50:
                        htf_dir += 1
                    elif htf_rsi[-1] < 50:
                        htf_dir -= 1

            # Supertrend direction on HTF
            htf_highs = np.array([c.high for c in candles])
            htf_lows = np.array([c.low for c in candles])
            if len(htf_closes) >= 12:
                _, st_dir = ind.supertrend(htf_highs, htf_lows, htf_closes, 10, 3.0)
                if st_dir[-1] == 1:
                    htf_dir += 1
                elif st_dir[-1] == -1:
                    htf_dir -= 1

            tf_signal = 1 if htf_dir > 0 else (-1 if htf_dir < 0 else 0)
            if tf_signal == primary_dir:
                agreement += 1
                mtf_details.append(f"{tf}s:OK")
            elif tf_signal == -primary_dir:
                mtf_details.append(f"{tf}s:AGAINST")
            else:
                mtf_details.append(f"{tf}s:NEUTRAL")

        details["MTF"] = " | ".join(mtf_details) if mtf_details else "No HTF data"

        if agreement >= 3:
            scores["mtf_confirmation"] = primary_dir * 1.0
            reasons.append(f"All higher TFs confirm ({agreement}/3)!")
        elif agreement >= 2:
            scores["mtf_confirmation"] = primary_dir * 0.8
            reasons.append(f"Most higher TFs confirm ({agreement}/3)")
        elif agreement == 1:
            scores["mtf_confirmation"] = primary_dir * 0.4
        else:
            scores["mtf_confirmation"] = 0
            # Active disagreement penalty
            against_count = sum(1 for d in mtf_details if "AGAINST" in d)
            if against_count >= 2:
                scores["mtf_confirmation"] = -primary_dir * 0.3
                reasons.append(f"Higher TFs disagree ({against_count} against)")

        return agreement

    # -----------------------------------------------------------------------
    # Confluence & score calculation
    # -----------------------------------------------------------------------

    def _count_confluence(self, scores: dict) -> tuple[int, int, int]:
        """Count how many indicator groups agree on direction.
        Returns (bullish_groups, bearish_groups, total_groups).
        """
        groups = [self._TREND_GROUP, self._MOMENTUM_GROUP,
                  self._VOLATILITY_GROUP, self._PATTERN_GROUP,
                  self._STRUCTURE_GROUP, self._MTF_GROUP,
                  self._VOLUME_GROUP, self._CONFIRMATION_GROUP]
        bull_groups = 0
        bear_groups = 0

        for group in groups:
            group_bull = 0
            group_bear = 0
            group_count = 0
            for ind_name in group:
                if ind_name in scores:
                    group_count += 1
                    if scores[ind_name] > 0.2:
                        group_bull += 1
                    elif scores[ind_name] < -0.2:
                        group_bear += 1
            if group_count > 0:
                # Require reasonable agreement: at least 2 indicators or 1/3 of group
                min_agree = max(1, min(2, (group_count + 2) // 3))
                if group_bull > group_bear and group_bull >= min_agree:
                    bull_groups += 1
                elif group_bear > group_bull and group_bear >= min_agree:
                    bear_groups += 1

        return bull_groups, bear_groups, len(groups)

    def _calculate_weighted_score(self, scores: dict) -> tuple[float, float, int]:
        """Calculate weighted buy/sell score with confluence bonuses and regime adjustment."""
        weights = dict(config.INDICATOR_WEIGHTS)  # copy to avoid mutation
        buy_total = 0.0
        sell_total = 0.0
        weight_sum = 0.0

        # Regime-based weight adjustment
        regime = self._regime.get("regime", "unknown")
        oscillators = {"rsi", "stochastic", "cci", "williams_r", "roc", "momentum",
                       "stoch_rsi", "mfi"}
        trend_followers = {"ema_cross", "sma_trend", "adx", "ichimoku",
                           "parabolic_sar", "trend_strength", "hull_ma", "aroon",
                           "supertrend", "mcginley", "linear_regression"}

        # Regime-based weight adjustment removed — was causing directional bias
        # All indicators now contribute equally regardless of regime

        for indicator, score in scores.items():
            weight = weights.get(indicator, 5)
            weight_sum += weight

            if score > 0:
                buy_total += score * weight
            elif score < 0:
                sell_total += abs(score) * weight

        if weight_sum == 0:
            return 0, 0, 0

        buy_score = (buy_total / weight_sum) * 100
        sell_score = (sell_total / weight_sum) * 100

        # Volume confirmation multiplier
        rel_vol = scores.get("volume_context", 0)
        # Volume doesn't have direction but we track it in details for display

        # Confluence bonus (now with 8 groups)
        bull_groups, bear_groups, total = self._count_confluence(scores)

        if bull_groups >= 7:
            buy_score *= 1.50
        elif bull_groups >= 6:
            buy_score *= 1.40
        elif bull_groups >= 5:
            buy_score *= 1.30
        elif bull_groups >= 4:
            buy_score *= 1.20
        elif bull_groups >= 3:
            buy_score *= 1.15
        elif bull_groups >= 2:
            buy_score *= 1.10

        if bear_groups >= 7:
            sell_score *= 1.50
        elif bear_groups >= 6:
            sell_score *= 1.40
        elif bear_groups >= 5:
            sell_score *= 1.30
        elif bear_groups >= 4:
            sell_score *= 1.20
        elif bear_groups >= 3:
            sell_score *= 1.15
        elif bear_groups >= 2:
            sell_score *= 1.10

        confluence = max(bull_groups, bear_groups)
        return buy_score, sell_score, confluence

    def _generate_signal(self, buy_score: float, sell_score: float,
                         price: float, reasons: list, details: dict,
                         confluence: int, scores: dict,
                         mtf_agreement: int = 0) -> Signal | None:
        """Generate a signal with strict filtering for accuracy."""
        threshold = config.SIGNAL_STRENGTH_THRESHOLD
        strong_threshold = config.STRONG_SIGNAL_THRESHOLD
        min_confluence = getattr(config, 'MIN_CONFLUENCE_FOR_SIGNAL', 3)
        min_mtf = getattr(config, 'MIN_MTF_AGREEMENT', 2)
        min_bias = getattr(config, 'MIN_DIRECTIONAL_BIAS', 0.20)
        quality_gate = getattr(config, 'QUALITY_GATE', 'B')

        regime = self._regime.get("regime", "unknown")
        regime_conf = self._regime.get("confidence", 0.0)
        trend_dir = self._regime.get("trend_direction", 0)

        dominant = max(buy_score, sell_score)
        net_score = buy_score - sell_score

        # --- FILTER 1: Fixed threshold (no regime-based bias) ---

        # --- FILTER 2: Strong directional bias required ---
        if dominant < 12 or abs(net_score) < dominant * min_bias:
            print(f"  [Filter] Bias block: dom={dominant:.1f} net={abs(net_score):.1f}")
            return None

        # --- FILTER 3: Minimum confluence gate ---
        if confluence < min_confluence:
            print(f"  [Filter] Confluence block: {confluence}/{min_confluence}")
            return None

        # --- FILTER 4: MTF agreement (only when HTF data is available) ---
        if self._mtf is not None and mtf_agreement < min_mtf:
            # Count how many HTFs actually have enough data
            available_htfs = 0
            for tf, builder in self._mtf.builders.items():
                if tf == self._mtf.primary_tf:
                    continue
                if len(builder.candles) >= 5:
                    available_htfs += 1
            # Only block if we have enough HTFs but they disagree
            if available_htfs >= min_mtf:
                print(f"  [Filter] MTF block: {mtf_agreement}/{min_mtf} (avail={available_htfs})")
                return None

        # --- FILTER 5: Removed counter-trend block (was causing directional bias) ---

        # --- FILTER 6: Volatility check - skip low volatility (choppy) ---
        # volatility is ATR/price * 100 (percentage), e.g. 0.05 = 0.05%
        volatility = self._regime.get("volatility", 0.0)
        if volatility > 0 and volatility < 0.01:
            print(f"  [Filter] Low volatility block: {volatility:.4f}%")
            return None

        # --- FILTER 7: Exhaustion check — don't enter exhausted trends ---
        exh_score = scores.get("trend_exhaustion", 0)
        if buy_score > sell_score and exh_score < -0.7:
            print(f"  [Filter] Bullish exhaustion block: {exh_score:.2f}")
            return None
        if sell_score > buy_score and exh_score > 0.7:
            print(f"  [Filter] Bearish exhaustion block: {exh_score:.2f}")
            return None

        # --- FILTER 8: Momentum must be accelerating in signal direction ---
        mom_score = scores.get("momentum", 0)
        roc_score = scores.get("roc", 0)
        if buy_score > sell_score and (mom_score < -0.3 and roc_score < -0.3):
            print(f"  [Filter] Momentum vs BUY block: mom={mom_score:.2f} roc={roc_score:.2f}")
            return None
        if sell_score > buy_score and (mom_score > 0.3 and roc_score > 0.3):
            print(f"  [Filter] Momentum vs SELL block: mom={mom_score:.2f} roc={roc_score:.2f}")
            return None

        # --- Determine direction ---
        if buy_score > sell_score and buy_score >= threshold / 2:
            direction = "BUY"
            score = buy_score
            kw_filter = ["bullish", "oversold", "support", "uptrend", "golden",
                         "above", "hammer", "morning", "soldiers", "piercing",
                         "inside up", "positive", "recovering", "accelerating up",
                         "turning bullish", "crossed above", "bullish breakout",
                         "money flowing in", "exhaustion detected"]
            filtered = [r for r in reasons if any(kw in r.lower() for kw in kw_filter)]
            final_reasons = filtered if filtered else reasons[:5]
        elif sell_score > buy_score and sell_score >= threshold / 2:
            direction = "SELL"
            score = sell_score
            kw_filter = ["bearish", "overbought", "resistance", "downtrend", "death",
                         "below", "shooting", "evening", "crows", "dark",
                         "inside down", "negative", "accelerating down",
                         "turning bearish", "crossed below", "bearish breakout",
                         "money flowing out", "exhaustion detected"]
            filtered = [r for r in reasons if any(kw in r.lower() for kw in kw_filter)]
            final_reasons = filtered if filtered else reasons[:5]
        else:
            print(f"  [Filter] Direction threshold block: buy={buy_score:.1f} sell={sell_score:.1f} thr={threshold/2:.1f}")
            return None

        # --- FILTER 9: Key indicator agreement check ---
        # At least 2 of the 5 "big" indicators must agree with direction
        big_five = ["rsi", "macd", "supertrend", "ema_cross", "ichimoku"]
        dir_mult = 1 if direction == "BUY" else -1
        big_agree = sum(1 for k in big_five
                        if k in scores and scores[k] * dir_mult > 0.2)
        if big_agree < 2:
            print(f"  [Filter] Big-5 block: only {big_agree}/2 agree for {direction}")
            return None

        # Signal strength
        if score >= strong_threshold:
            strength = "STRONG"
        elif score >= threshold:
            strength = "MODERATE"
        else:
            strength = "WEAK"

        # --- FILTER 10: STRONG or MODERATE signals pass (no WEAK) ---
        if strength == "WEAK":
            print(f"  [Filter] Weak signal block: score={score:.1f} thr={threshold:.1f}")
            return None

        # Quality grade (16-point system)
        quality = self._grade_quality(score, confluence, direction, regime,
                                       mtf_agreement, scores)

        # QUALITY GATE: A or B grade signals
        allowed = ("A",) if quality_gate == "A" else ("A", "B")
        if quality not in allowed:
            print(f"  [Filter] Quality block: grade={quality} need={quality_gate}+")
            return None

        # Anti-whipsaw: don't flip direction too quickly
        if len(self._signals) >= 1:
            last = self._signals[-1]
            if last.direction != direction:
                elapsed = time.time() - last.timestamp
                candle_tf = self._cb.timeframe if self._cb else 5
                min_interval = config.MIN_CANDLES_BETWEEN_FLIPS * candle_tf
                if elapsed < min_interval:
                    print(f"  [Filter] Whipsaw block: {elapsed:.0f}s < {min_interval}s")
                    return None

        # Consistency check: don't emit if last few signals conflict rapidly
        if len(self._signals) >= 2:
            last = self._signals[-1]
            prev = self._signals[-2]
            if (last.direction != direction and prev.direction != direction
                    and time.time() - last.timestamp < 60):
                print(f"  [Filter] Consistency block")
                return None

        # --- FILTER 11: Recent win rate check (adaptive) ---
        if self._total_tracked >= 5 and self.win_rate < 50:
            if score < threshold * 1.15:
                print(f"  [Filter] Win-rate block: WR={self.win_rate:.0f}% score={score:.1f}")
                return None

        return Signal(
            timestamp=time.time(),
            direction=direction,
            strength=strength,
            score=min(score, 100.0),
            price=price,
            quality=quality,
            regime=regime,
            confluence=confluence,
            mtf_agreement=mtf_agreement,
            reasons=final_reasons[:8],
            indicator_details=details,
        )

    def _grade_quality(self, score: float, confluence: int,
                       direction: str, regime: str,
                       mtf_agreement: int = 0,
                       scores: dict = None) -> str:
        """Assign quality grade A-D using 16-point system for ultra-accuracy."""
        grade_score = 0
        dir_mult = 1 if direction == "BUY" else -1

        # 1. Score contribution (0-3 points)
        if score >= 85:
            grade_score += 3
        elif score >= 70:
            grade_score += 2
        elif score >= 55:
            grade_score += 1

        # 2. Confluence contribution (0-5 points, boosted for 8 groups)
        grade_score += min(confluence, 5)

        # 3. Regime alignment — removed directional bias
        # Both BUY and SELL now get same quality scoring

        # 4. MTF agreement (0-3 points)
        if mtf_agreement >= 3:
            grade_score += 3
        elif mtf_agreement >= 2:
            grade_score += 2
        elif mtf_agreement >= 1:
            grade_score += 1

        # 5. Supertrend + MACD combo (0-1 point)
        if scores:
            st = scores.get("supertrend", 0)
            macd = scores.get("macd", 0)
            if (st * dir_mult > 0.5) and (macd * dir_mult > 0.5):
                grade_score += 1

        # 6. Candle strength + consecutive candle combo (0-1 point)
        if scores:
            cs = scores.get("candle_strength", 0)
            cc = scores.get("consecutive_candles", 0)
            if (cs * dir_mult > 0.3) and (cc * dir_mult > 0.3):
                grade_score += 1

        # 7. Trend exhaustion penalty (-2 points)
        if scores:
            exh = scores.get("trend_exhaustion", 0)
            if (direction == "BUY" and exh < -0.5) or \
               (direction == "SELL" and exh > 0.5):
                grade_score -= 2

        # 8. RSI in safe zone bonus (0-1 point)
        # BUY: RSI 30-55 (not overbought), SELL: RSI 45-70 (not oversold)
        if scores:
            rsi_score = scores.get("rsi", 0)
            if direction == "BUY" and rsi_score > 0 and rsi_score < 0.8:
                grade_score += 1  # RSI confirms buy but not extremely oversold (reversal risk)
            elif direction == "SELL" and rsi_score < 0 and rsi_score > -0.8:
                grade_score += 1

        # 9. Momentum acceleration bonus (0-1 point)
        if scores:
            mom = scores.get("momentum", 0)
            roc = scores.get("roc", 0)
            if (mom * dir_mult > 0.3) and (roc * dir_mult > 0.3):
                grade_score += 1

        # 10. Price action structure bonus (0-1 point)
        if scores:
            pa = scores.get("price_action", 0)
            if pa * dir_mult > 0.3:
                grade_score += 1

        # Grade thresholds (max possible ~20 points, harder A)
        if grade_score >= 12:
            return "A"
        elif grade_score >= 8:
            return "B"
        elif grade_score >= 4:
            return "C"
        return "D"
