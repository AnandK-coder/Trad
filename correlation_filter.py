"""Correlation Filter — Ultra-Advanced cross-pair signal validation.

Features:
- Static correlation matrix as baseline
- Dynamic rolling correlation from recent price data
- Time-weighted staleness (old signals decay)
- Correlation regime detection (normal vs breakdown)
- Configurable confirmation threshold
- Auto-expanding pair recognition
"""

import re
import time
import numpy as np
from collections import defaultdict


# Baseline static correlations (approximate long-term averages)
_STATIC_CORRELATIONS = {
    "EURUSD": {"GBPUSD": 0.85, "AUDUSD": 0.70, "NZDUSD": 0.65, "USDCHF": -0.90,
               "USDJPY": -0.30, "USDCAD": -0.60, "EURGBP": 0.40, "EURJPY": 0.70},
    "GBPUSD": {"EURUSD": 0.85, "AUDUSD": 0.65, "USDCHF": -0.80, "GBPJPY": 0.75,
               "EURGBP": -0.50},
    "USDJPY": {"EURJPY": 0.80, "GBPJPY": 0.75, "AUDJPY": 0.65, "EURUSD": -0.30,
               "USDCHF": 0.50},
    "AUDUSD": {"NZDUSD": 0.90, "EURUSD": 0.70, "GBPUSD": 0.65, "USDCAD": -0.55},
    "USDCAD": {"EURUSD": -0.60, "GBPUSD": -0.50, "AUDUSD": -0.55},
    "USDCHF": {"EURUSD": -0.90, "GBPUSD": -0.80, "USDJPY": 0.50},
    "NZDUSD": {"AUDUSD": 0.90, "EURUSD": 0.65},
    "EURGBP": {"EURUSD": 0.40, "GBPUSD": -0.50},
    "EURJPY": {"USDJPY": 0.80, "EURUSD": 0.70},
    "GBPJPY": {"USDJPY": 0.75, "GBPUSD": 0.75},
}


class CorrelationFilter:
    """Validates signals using dynamic + static correlated pair analysis."""

    def __init__(self, min_confirmation: float = 0.5, enabled: bool = True,
                 signal_max_age: float = 120.0, dynamic_window: int = 30):
        """
        Args:
            min_confirmation: Min agreement score (0-1) to pass the filter
            enabled: Whether filtering is active
            signal_max_age: Max seconds before a correlated signal is considered stale
            dynamic_window: Number of recent prices to compute rolling correlation
        """
        self._min_confirmation = min_confirmation
        self._enabled = enabled
        self._signal_max_age = signal_max_age
        self._dynamic_window = dynamic_window
        # Live signal cache: asset -> {"direction", "score", "time"}
        self._pair_signals: dict[str, dict] = {}
        # Price history for dynamic correlation: asset -> list[float]
        self._price_history: dict[str, list[float]] = defaultdict(list)
        # Dynamic correlation cache
        self._dynamic_corr_cache: dict[str, float] = {}
        self._last_corr_calc_time: float = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def update_pair_signal(self, asset: str, direction: str, score: float, timestamp: float):
        """Update latest signal for a pair."""
        normalized = self._normalize(asset)
        self._pair_signals[normalized] = {
            "direction": direction, "score": score, "time": timestamp,
        }

    def update_price(self, asset: str, price: float):
        """Feed price data for dynamic correlation calculation."""
        normalized = self._normalize(asset)
        hist = self._price_history[normalized]
        hist.append(price)
        # Keep last N*2 to allow window calculations
        max_keep = self._dynamic_window * 2
        if len(hist) > max_keep:
            self._price_history[normalized] = hist[-max_keep:]

    def check_correlation(self, asset: str, direction: str) -> dict:
        """Check if correlated pairs confirm the signal."""
        if not self._enabled:
            return {"confirmed": True, "score": 1.0, "details": []}

        normalized = self._normalize(asset)
        static_corrs = _STATIC_CORRELATIONS.get(normalized, {})

        if not static_corrs:
            return {"confirmed": True, "score": 1.0, "details": ["no correlation data"]}

        now = time.time()
        details = []
        agreement_sum = 0.0
        total_weight = 0.0

        # Refresh dynamic correlations periodically (every 30s)
        if now - self._last_corr_calc_time > 30:
            self._compute_all_dynamic_correlations()
            self._last_corr_calc_time = now

        for corr_pair, static_coeff in static_corrs.items():
            signal_data = self._pair_signals.get(corr_pair)
            if not signal_data:
                continue

            # Staleness: decay weight based on age
            age = now - signal_data["time"]
            if age > self._signal_max_age:
                details.append(f"- {corr_pair}: stale ({age:.0f}s)")
                continue
            freshness = max(0, 1.0 - (age / self._signal_max_age))

            # Use dynamic correlation if available, else static
            dyn_key = f"{normalized}:{corr_pair}"
            dyn_coeff = self._dynamic_corr_cache.get(dyn_key)
            if dyn_coeff is not None:
                # Blend: 60% dynamic + 40% static
                effective_coeff = 0.6 * dyn_coeff + 0.4 * static_coeff
                source = "dyn"
            else:
                effective_coeff = static_coeff
                source = "stat"

            abs_corr = abs(effective_coeff)
            weight = abs_corr * freshness
            total_weight += weight

            # Expected direction
            if effective_coeff > 0:
                expected_dir = direction
            else:
                expected_dir = "SELL" if direction == "BUY" else "BUY"

            corr_direction = signal_data["direction"]
            if corr_direction == expected_dir:
                agreement_sum += weight
                details.append(f"+ {corr_pair} confirms ({effective_coeff:+.2f} {source})")
            else:
                details.append(f"x {corr_pair} disagrees ({effective_coeff:+.2f} {source})")

        if total_weight == 0:
            return {"confirmed": True, "score": 1.0, "details": ["no active correlated pairs"]}

        score = agreement_sum / total_weight
        confirmed = score >= self._min_confirmation

        # Regime detection: if dynamic correlation has broken down vs static
        regime = self._detect_regime(normalized)
        if regime == "breakdown":
            details.append("! correlation regime breakdown — lower confidence")
            score *= 0.7  # penalize in breakdown

        return {
            "confirmed": confirmed,
            "score": round(score, 3),
            "regime": regime,
            "details": details,
        }

    def _compute_all_dynamic_correlations(self):
        """Compute rolling Pearson correlation for all known pair combinations."""
        self._dynamic_corr_cache.clear()
        assets = list(self._price_history.keys())

        for i, a1 in enumerate(assets):
            for a2 in assets[i + 1:]:
                h1 = self._price_history[a1]
                h2 = self._price_history[a2]
                min_len = min(len(h1), len(h2))
                if min_len < self._dynamic_window:
                    continue

                # Use last N prices, compute returns
                p1 = np.array(h1[-self._dynamic_window:])
                p2 = np.array(h2[-self._dynamic_window:])
                r1 = np.diff(p1) / p1[:-1]
                r2 = np.diff(p2) / p2[:-1]

                if len(r1) < 5 or np.std(r1) == 0 or np.std(r2) == 0:
                    continue

                corr = float(np.corrcoef(r1, r2)[0, 1])
                self._dynamic_corr_cache[f"{a1}:{a2}"] = corr
                self._dynamic_corr_cache[f"{a2}:{a1}"] = corr

    def _detect_regime(self, asset: str) -> str:
        """Detect if correlation structure is normal or has broken down."""
        static_corrs = _STATIC_CORRELATIONS.get(asset, {})
        if not static_corrs:
            return "normal"

        diffs = []
        for corr_pair, static_coeff in static_corrs.items():
            dyn_key = f"{asset}:{corr_pair}"
            dyn_coeff = self._dynamic_corr_cache.get(dyn_key)
            if dyn_coeff is not None:
                diffs.append(abs(dyn_coeff - static_coeff))

        if not diffs:
            return "normal"

        avg_diff = np.mean(diffs)
        # If average divergence from static > 0.4, regime has broken down
        if avg_diff > 0.4:
            return "breakdown"
        elif avg_diff > 0.25:
            return "transitioning"
        return "normal"

    def get_correlated_pairs(self, asset: str) -> list[str]:
        normalized = self._normalize(asset)
        return list(_STATIC_CORRELATIONS.get(normalized, {}).keys())

    @staticmethod
    def _normalize(asset: str) -> str:
        s = asset.upper().strip()
        s = re.sub(r'\s*\(OTC\)\s*', '', s)
        s = re.sub(r'_OTC$', '', s, flags=re.IGNORECASE)
        s = s.replace("/", "").replace(" ", "").replace("-", "")
        return s
