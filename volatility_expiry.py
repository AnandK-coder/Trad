"""Volatility-Based Expiry — Ultra-Advanced dynamic expiry optimization.

Features:
- ATR-based classification with adaptive thresholds
- Volatility trend detection (expanding/contracting/stable)
- Bollinger Band width integration
- Historical expiry outcome tracking (which expiry wins most)
- Regime-aware adjustment (trending vs ranging)
- Asset-specific pip scaling (JPY, metals, crypto)
- Recommended expiry confidence score
"""

import numpy as np
from collections import defaultdict
from candle_builder import CandleBuilder


class VolatilityExpiry:
    """Dynamically optimizes trade expiry based on multi-factor volatility analysis."""

    def __init__(self, min_expiry: int = 15, max_expiry: int = 300,
                 default_expiry: int = 60, atr_period: int = 14):
        self._min_expiry = min_expiry
        self._max_expiry = max_expiry
        self._default_expiry = default_expiry
        self._atr_period = atr_period

        # Adaptive thresholds: learned from historical ATR distribution
        self._atr_history: list[float] = []
        self._adaptive_thresholds: dict[str, float] | None = None

        # Expiry outcome tracking: expiry_seconds -> {"wins": n, "losses": n}
        self._expiry_outcomes: dict[int, dict] = defaultdict(lambda: {"wins": 0, "losses": 0})

    def get_optimal_expiry(self, candle_builder: CandleBuilder,
                            base_timeframe: int = 60, asset: str = "") -> int:
        """Calculate optimal expiry based on multi-factor volatility analysis."""
        candles = candle_builder.candles
        if len(candles) < self._atr_period + 2:
            return self._default_expiry

        closes = np.array([c.close for c in candles[-(self._atr_period + 5):]])
        highs = np.array([c.high for c in candles[-(self._atr_period + 5):]])
        lows = np.array([c.low for c in candles[-(self._atr_period + 5):]])

        # ATR calculation
        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1]))
        )
        atr = np.mean(tr[-self._atr_period:])
        current_price = closes[-1]
        if current_price <= 0:
            return self._default_expiry

        # Pip scaling for different asset types
        pip_scale = self._pip_scale(asset)
        rel_vol = (atr / current_price) * 100 * pip_scale

        # Update adaptive thresholds
        self._atr_history.append(rel_vol)
        if len(self._atr_history) > 200:
            self._atr_history = self._atr_history[-200:]
        self._update_adaptive_thresholds()

        # Classify volatility
        vol_class, base_expiry = self._classify_volatility(rel_vol, base_timeframe)

        # Volatility trend adjustment
        vol_trend = self._volatility_trend(tr)
        trend_mult = {"expanding": 0.85, "contracting": 1.2, "stable": 1.0}.get(vol_trend, 1.0)

        # Bollinger width adjustment
        bb_mult = self._bollinger_width_factor(closes)

        # Regime adjustment
        regime_mult = self._regime_factor(closes)

        # Best historical expiry bias
        hist_bias = self._historical_expiry_bias(base_expiry)

        # Compute final expiry
        expiry = int(base_expiry * trend_mult * bb_mult * regime_mult * hist_bias)
        return max(self._min_expiry, min(expiry, self._max_expiry))

    def record_expiry_outcome(self, expiry_seconds: int, result: str):
        """Record trade outcome for adaptive expiry learning."""
        if result == "WIN":
            self._expiry_outcomes[expiry_seconds]["wins"] += 1
        elif result == "LOSS":
            self._expiry_outcomes[expiry_seconds]["losses"] += 1

    def get_volatility_info(self, candle_builder: CandleBuilder,
                             asset: str = "") -> dict:
        """Get comprehensive volatility information."""
        candles = candle_builder.candles
        if len(candles) < self._atr_period + 5:
            return {"class": "unknown", "atr": 0, "rel_vol": 0,
                    "expiry": self._default_expiry, "trend": "unknown",
                    "confidence": 0}

        closes = np.array([c.close for c in candles[-(self._atr_period + 5):]])
        highs = np.array([c.high for c in candles[-(self._atr_period + 5):]])
        lows = np.array([c.low for c in candles[-(self._atr_period + 5):]])

        tr = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1]))
        )
        atr = np.mean(tr[-self._atr_period:])
        current_price = closes[-1]
        pip_scale = self._pip_scale(asset)
        rel_vol = (atr / current_price) * 100 * pip_scale if current_price > 0 else 0

        vol_class, expiry = self._classify_volatility(rel_vol, 60)
        vol_trend = self._volatility_trend(tr)
        bb_width = self._bollinger_width(closes)

        # Confidence: higher when we have more adaptive data
        confidence = min(len(self._atr_history) / 50, 1.0) * 100

        return {
            "class": vol_class,
            "atr": round(atr, 6),
            "rel_vol": round(rel_vol, 4),
            "expiry": self.get_optimal_expiry(candle_builder, 60, asset),
            "trend": vol_trend,
            "bb_width": round(bb_width, 4),
            "confidence": round(confidence, 0),
            "best_expiry": self._best_historical_expiry(),
        }

    # ─── Internal methods ──────────────────────────────────────────────────

    def _classify_volatility(self, rel_vol: float, base_tf: int) -> tuple[str, int]:
        """Classify using adaptive thresholds if available, else defaults."""
        if self._adaptive_thresholds:
            t = self._adaptive_thresholds
            if rel_vol > t["very_high"]:
                return "VERY_HIGH", max(base_tf, 15)
            elif rel_vol > t["high"]:
                return "HIGH", max(base_tf, 30)
            elif rel_vol > t["normal"]:
                return "NORMAL", self._default_expiry
            elif rel_vol > t["low"]:
                return "LOW", min(self._default_expiry * 2, self._max_expiry)
            else:
                return "VERY_LOW", min(self._default_expiry * 3, self._max_expiry)
        else:
            # Static defaults
            if rel_vol > 0.5:
                return "VERY_HIGH", max(base_tf, 15)
            elif rel_vol > 0.2:
                return "HIGH", max(base_tf, 30)
            elif rel_vol > 0.05:
                return "NORMAL", self._default_expiry
            elif rel_vol > 0.01:
                return "LOW", min(self._default_expiry * 2, self._max_expiry)
            else:
                return "VERY_LOW", min(self._default_expiry * 3, self._max_expiry)

    def _update_adaptive_thresholds(self):
        """Compute adaptive thresholds from ATR history using percentiles."""
        if len(self._atr_history) < 30:
            return
        arr = np.array(self._atr_history)
        self._adaptive_thresholds = {
            "very_high": float(np.percentile(arr, 90)),
            "high": float(np.percentile(arr, 70)),
            "normal": float(np.percentile(arr, 30)),
            "low": float(np.percentile(arr, 10)),
        }

    def _volatility_trend(self, tr_values: np.ndarray) -> str:
        """Detect if volatility is expanding, contracting, or stable."""
        if len(tr_values) < 10:
            return "stable"
        recent = np.mean(tr_values[-5:])
        older = np.mean(tr_values[-10:-5])
        if older == 0:
            return "stable"
        ratio = recent / older
        if ratio > 1.3:
            return "expanding"
        elif ratio < 0.7:
            return "contracting"
        return "stable"

    def _bollinger_width(self, closes: np.ndarray, period: int = 20) -> float:
        """Calculate Bollinger Band width (normalized)."""
        if len(closes) < period:
            return 0
        sma = np.mean(closes[-period:])
        std = np.std(closes[-period:])
        if sma == 0:
            return 0
        return (2 * std) / sma * 100

    def _bollinger_width_factor(self, closes: np.ndarray) -> float:
        """Adjust expiry based on BB width: wide = short expiry, narrow = long."""
        bw = self._bollinger_width(closes)
        if bw > 2.0:
            return 0.8  # wide bands = volatile = shorter
        elif bw < 0.5:
            return 1.3  # narrow bands = calm = longer
        return 1.0

    def _regime_factor(self, closes: np.ndarray) -> float:
        """Regime adjustment: trending markets need shorter expiry."""
        if len(closes) < 20:
            return 1.0
        # Simple trend detection via linear regression slope
        x = np.arange(len(closes[-20:]))
        slope, _ = np.polyfit(x, closes[-20:], 1)
        mean_price = np.mean(closes[-20:])
        if mean_price == 0:
            return 1.0
        normalized_slope = abs(slope) / mean_price * 1000

        if normalized_slope > 5:
            return 0.85  # strong trend = shorter expiry
        elif normalized_slope < 0.5:
            return 1.15  # ranging = longer expiry
        return 1.0

    def _historical_expiry_bias(self, proposed_expiry: int) -> float:
        """Check if historical outcomes suggest adjusting the proposed expiry."""
        if not self._expiry_outcomes:
            return 1.0

        # Find best performing expiry bucket (within ±30s of proposed)
        best_wr = 0
        best_expiry = proposed_expiry
        for exp, data in self._expiry_outcomes.items():
            total = data["wins"] + data["losses"]
            if total < 5:
                continue
            wr = data["wins"] / total
            if wr > best_wr:
                best_wr = wr
                best_expiry = exp

        if best_expiry == proposed_expiry or best_wr == 0:
            return 1.0

        # Slight bias toward best historical expiry
        return best_expiry / proposed_expiry if proposed_expiry > 0 else 1.0

    def _best_historical_expiry(self) -> int | None:
        """Return the expiry with best historical win rate."""
        best_wr = 0
        best_exp = None
        for exp, data in self._expiry_outcomes.items():
            total = data["wins"] + data["losses"]
            if total < 5:
                continue
            wr = data["wins"] / total
            if wr > best_wr:
                best_wr = wr
                best_exp = exp
        return best_exp

    @staticmethod
    def _pip_scale(asset: str) -> float:
        """Pip scale factor for different asset classes."""
        a = asset.upper()
        if "JPY" in a:
            return 0.01  # JPY pairs have different pip scale
        if any(x in a for x in ["XAU", "GOLD"]):
            return 0.001
        if any(x in a for x in ["BTC", "ETH", "CRYPTO"]):
            return 0.0001
        return 1.0
