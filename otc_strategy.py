"""OTC Strategy — Ultra-Advanced OTC vs Live market adaptation.

Features:
- Data-driven threshold calibration from trade history
- Behavioral pattern detection (OTC price patterns)
- Adaptive confluence/cooldown from actual win rate
- Market microstructure analysis (tick frequency, spread behavior)
- Automatic parameter tuning per asset
"""

import re
import time
from collections import defaultdict


class OTCStrategy:
    """Ultra-advanced OTC/Live market detection with adaptive strategy tuning."""

    OTC_PATTERNS = ["otc", "OTC", "(otc)", "(OTC)", "_otc", "_OTC"]

    # Base adjustments (static starting point)
    _BASE_LIVE = {
        "signal_threshold_mult": 1.0,
        "confluence_min": 5,
        "mtf_min": 2,
        "prefer_trend": True,
        "max_consecutive_trades": 5,
        "cooldown_mult": 1.0,
    }

    _BASE_OTC = {
        "signal_threshold_mult": 1.3,
        "confluence_min": 6,
        "mtf_min": 1,
        "prefer_trend": False,
        "max_consecutive_trades": 3,
        "cooldown_mult": 2.0,
    }

    def __init__(self):
        self._is_otc = False
        self._current_asset = ""
        self._adjustments = self._BASE_LIVE.copy()

        # Per-asset performance tracking for adaptive tuning
        self._asset_stats: dict[str, dict] = defaultdict(
            lambda: {"wins": 0, "losses": 0, "otc_wins": 0, "otc_losses": 0,
                     "live_wins": 0, "live_losses": 0}
        )
        # Per-asset tuned parameters (learned over time)
        self._asset_tuned: dict[str, dict] = {}

        # Tick behavior tracking for microstructure analysis
        self._tick_times: list[float] = []
        self._price_deltas: list[float] = []
        self._last_price = 0.0

    @property
    def is_otc(self) -> bool:
        return self._is_otc

    @property
    def market_type(self) -> str:
        return "OTC" if self._is_otc else "LIVE"

    @property
    def adjustments(self) -> dict:
        return self._adjustments

    def detect_market_type(self, asset: str) -> str:
        """Detect market type and apply tuned parameters."""
        self._current_asset = asset
        old_type = self._is_otc
        self._is_otc = any(p in asset for p in self.OTC_PATTERNS)

        # Start with base adjustments
        if self._is_otc:
            self._adjustments = self._BASE_OTC.copy()
        else:
            self._adjustments = self._BASE_LIVE.copy()

        # Override with tuned parameters if we have enough history
        tuned = self._get_tuned_params(asset)
        if tuned:
            self._adjustments.update(tuned)

        if old_type != self._is_otc and asset:
            mtype = "OTC" if self._is_otc else "LIVE"
            print(f"[MARKET] {mtype}: {asset}")

        return self.market_type

    def record_outcome(self, asset: str, result: str):
        """Record trade outcome for adaptive parameter tuning."""
        stats = self._asset_stats[asset]
        is_otc = any(p in asset for p in self.OTC_PATTERNS)

        if result == "WIN":
            stats["wins"] += 1
            if is_otc:
                stats["otc_wins"] += 1
            else:
                stats["live_wins"] += 1
        elif result == "LOSS":
            stats["losses"] += 1
            if is_otc:
                stats["otc_losses"] += 1
            else:
                stats["live_losses"] += 1

        # Re-tune after every 10 trades on this asset
        total = stats["wins"] + stats["losses"]
        if total >= 10 and total % 5 == 0:
            self._tune_parameters(asset)

    def feed_tick(self, price: float):
        """Feed tick data for microstructure analysis."""
        now = time.time()
        self._tick_times.append(now)
        if self._last_price > 0:
            delta = abs(price - self._last_price)
            self._price_deltas.append(delta)
        self._last_price = price

        # Keep only last 100 ticks
        if len(self._tick_times) > 100:
            self._tick_times = self._tick_times[-100:]
        if len(self._price_deltas) > 100:
            self._price_deltas = self._price_deltas[-100:]

    def get_microstructure(self) -> dict:
        """Analyze tick behavior to detect OTC characteristics."""
        if len(self._tick_times) < 10:
            return {"tick_rate": 0, "avg_delta": 0, "pattern": "unknown"}

        # Tick rate (ticks per second)
        time_span = self._tick_times[-1] - self._tick_times[0]
        tick_rate = len(self._tick_times) / time_span if time_span > 0 else 0

        # Average price delta
        avg_delta = sum(self._price_deltas[-50:]) / len(self._price_deltas[-50:]) if self._price_deltas else 0

        # OTC detection heuristic: very uniform tick rate + small uniform deltas = likely OTC
        if len(self._tick_times) >= 20:
            intervals = [self._tick_times[i+1] - self._tick_times[i]
                        for i in range(len(self._tick_times)-1)]
            import numpy as np
            interval_cv = np.std(intervals) / np.mean(intervals) if np.mean(intervals) > 0 else 1
            # OTC typically has very regular intervals (low CV)
            pattern = "otc_like" if interval_cv < 0.3 else "live_like"
        else:
            pattern = "unknown"

        return {
            "tick_rate": round(tick_rate, 2),
            "avg_delta": round(avg_delta, 8),
            "pattern": pattern,
        }

    def adjust_signal_threshold(self, base_threshold: float) -> float:
        return base_threshold * self._adjustments["signal_threshold_mult"]

    def adjust_cooldown(self, base_cooldown: float) -> float:
        return base_cooldown * self._adjustments["cooldown_mult"]

    def should_prefer_mean_reversion(self) -> bool:
        return not self._adjustments["prefer_trend"]

    def get_min_confluence(self) -> int:
        return self._adjustments["confluence_min"]

    def get_max_consecutive_trades(self) -> int:
        return self._adjustments["max_consecutive_trades"]

    def get_status(self) -> dict:
        stats = self._asset_stats.get(self._current_asset, {})
        total = stats.get("wins", 0) + stats.get("losses", 0)
        wr = (stats.get("wins", 0) / total * 100) if total > 0 else 0
        return {
            "market_type": self.market_type,
            "asset": self._current_asset,
            "is_otc": self._is_otc,
            "adjustments": self._adjustments,
            "asset_trades": total,
            "asset_win_rate": round(wr, 1),
            "is_tuned": self._current_asset in self._asset_tuned,
            "microstructure": self.get_microstructure(),
        }

    def _tune_parameters(self, asset: str):
        """Adaptively tune parameters based on actual performance."""
        stats = self._asset_stats[asset]
        total = stats["wins"] + stats["losses"]
        if total < 10:
            return

        wr = stats["wins"] / total
        is_otc = any(p in asset for p in self.OTC_PATTERNS)
        base = self._BASE_OTC.copy() if is_otc else self._BASE_LIVE.copy()

        tuned = {}

        # If WR is low, tighten filters
        if wr < 0.50:
            tuned["signal_threshold_mult"] = base["signal_threshold_mult"] * 1.3
            tuned["confluence_min"] = min(base["confluence_min"] + 1, 8)
            tuned["cooldown_mult"] = base["cooldown_mult"] * 1.5
            tuned["max_consecutive_trades"] = max(base["max_consecutive_trades"] - 1, 1)
        elif wr < 0.55:
            tuned["signal_threshold_mult"] = base["signal_threshold_mult"] * 1.15
            tuned["confluence_min"] = base["confluence_min"]
        elif wr > 0.65:
            # Winning well — slightly relax
            tuned["signal_threshold_mult"] = base["signal_threshold_mult"] * 0.95
            tuned["max_consecutive_trades"] = base["max_consecutive_trades"] + 1

        if tuned:
            self._asset_tuned[asset] = tuned

    def _get_tuned_params(self, asset: str) -> dict | None:
        return self._asset_tuned.get(asset)
