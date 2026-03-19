"""Multi-Asset Monitoring — Ultra-Advanced multi-pair opportunity scanner.

Features:
- Signal strength ranking with recency weighting
- Correlation-aware scoring (avoid correlated simultaneous trades)
- Asset volatility profiling
- Signal age decay (stale signals lose weight)
- WS + DOM hybrid asset detection
- Top-N opportunity dashboard with risk-adjusted ranking
- Concurrent exposure limit per currency
"""

import time
import threading
from dataclasses import dataclass
from collections import defaultdict

import config
from candle_builder import CandleBuilder, MultiTimeframeCandleBuilder


@dataclass
class AssetSignal:
    """Signal summary for an asset."""
    asset: str
    direction: str
    score: float
    quality: str
    confluence: int
    regime: str
    timestamp: float
    volatility_class: str = "NORMAL"
    session_quality: str = "active"


class MultiAssetMonitor:
    """Ultra-advanced multi-asset monitor with correlation-aware ranking."""

    DEFAULT_WATCHLIST = [
        "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD",
        "EUR/GBP", "EUR/JPY", "GBP/JPY", "NZD/USD", "USD/CHF",
        "EUR/USD (OTC)", "GBP/USD (OTC)", "USD/JPY (OTC)",
        "AUD/USD (OTC)", "EUR/GBP (OTC)",
    ]

    def __init__(self, driver, watchlist: list[str] = None,
                 correlation_filter=None, max_exposure_per_currency: int = 2):
        self._driver = driver
        self._lock = threading.Lock()
        self._watchlist = watchlist or self.DEFAULT_WATCHLIST
        self._asset_signals: dict[str, AssetSignal] = {}
        self._available_assets: list[str] = []
        self._scanning = False
        self._scan_interval = getattr(config, 'MULTI_ASSET_SCAN_INTERVAL', 30)
        self._correlation_filter = correlation_filter
        self._max_exposure = max_exposure_per_currency
        # Track active trades per currency for exposure limit
        self._active_currency_exposure: dict[str, int] = defaultdict(int)
        # Signal history for trend detection per asset
        self._signal_history: dict[str, list[float]] = defaultdict(list)

    @property
    def watchlist(self) -> list[str]:
        return self._watchlist

    @property
    def latest_signals(self) -> dict[str, AssetSignal]:
        return dict(self._asset_signals)

    @property
    def available_assets(self) -> list[str]:
        return self._available_assets

    def get_best_opportunity(self, exclude_correlated: bool = True) -> AssetSignal | None:
        """Return best opportunity with correlation-aware filtering."""
        ranked = self.get_ranked_assets()
        if not ranked:
            return None

        for sig in ranked:
            # Exposure check
            currencies = self._extract_currencies(sig.asset)
            if any(self._active_currency_exposure[c] >= self._max_exposure for c in currencies):
                continue

            # Correlation check: skip if too correlated with an already-selected pair
            if exclude_correlated and self._correlation_filter:
                corr_check = self._correlation_filter.check_correlation(sig.asset, sig.direction)
                if not corr_check.get("confirmed", True):
                    continue

            return sig
        return None

    def scan_available_assets(self) -> list[str]:
        """Scan for available assets via JS (DOM + internal state)."""
        try:
            with self._lock:
                assets = self._driver.execute_script("""
                    var assets = [];
                    // Method 1: DOM selectors
                    var selectors = [
                        '[class*="asset"] [class*="name"]',
                        '[class*="pair"] [class*="name"]',
                        '[class*="instrument"]',
                        '[class*="market-name"]',
                        '[class*="symbol-name"]',
                        'li[class*="option"]',
                        '[class*="asset-item"]',
                        '[class*="currency-pair"]',
                    ];
                    for (var i = 0; i < selectors.length; i++) {
                        var els = document.querySelectorAll(selectors[i]);
                        for (var j = 0; j < els.length; j++) {
                            var txt = els[j].textContent.trim();
                            if (txt && txt.length > 2 && txt.length < 30 &&
                                (txt.includes('/') || txt.includes('OTC'))) {
                                if (assets.indexOf(txt) === -1) assets.push(txt);
                            }
                        }
                        if (assets.length > 3) break;
                    }
                    // Method 2: check any global asset lists the platform may expose
                    if (assets.length === 0 && window.__quotex_assets) {
                        assets = window.__quotex_assets;
                    }
                    return assets;
                """)
                if assets:
                    self._available_assets = assets
                return assets or []
        except Exception:
            return []

    def start_background_scan(self):
        self._scanning = True
        threading.Thread(target=self._scan_loop, daemon=True).start()
        print(f"[MULTI-ASSET] Background scan started ({len(self._watchlist)} assets)")

    def stop_background_scan(self):
        self._scanning = False

    def update_signal(self, asset: str, signal, vol_class: str = "NORMAL",
                       session_quality: str = "active"):
        """Update signal for a specific asset."""
        if signal is None:
            return
        self._asset_signals[asset] = AssetSignal(
            asset=asset,
            direction=signal.direction,
            score=signal.score,
            quality=signal.quality,
            confluence=signal.confluence,
            regime=signal.regime,
            timestamp=signal.timestamp,
            volatility_class=vol_class,
            session_quality=session_quality,
        )
        # Track signal score history for consistency detection
        self._signal_history[asset].append(signal.score)
        if len(self._signal_history[asset]) > 20:
            self._signal_history[asset] = self._signal_history[asset][-20:]

    def mark_trade_opened(self, asset: str):
        """Track exposure when a trade is opened."""
        for c in self._extract_currencies(asset):
            self._active_currency_exposure[c] += 1

    def mark_trade_closed(self, asset: str):
        """Reduce exposure when a trade closes."""
        for c in self._extract_currencies(asset):
            self._active_currency_exposure[c] = max(0, self._active_currency_exposure[c] - 1)

    def get_ranked_assets(self) -> list[AssetSignal]:
        """Rank assets by risk-adjusted signal strength."""
        now = time.time()
        scored = []

        for sig in self._asset_signals.values():
            age = now - sig.timestamp
            if age > 300:
                continue

            # Base score
            base = sig.score

            # Age decay: linear decay over 120s
            age_mult = max(0.3, 1.0 - (age / 120) * 0.7)

            # Quality bonus
            quality_mult = {"A": 1.0, "B": 0.75, "C": 0.5, "D": 0.0}.get(sig.quality, 0.0)
            if quality_mult == 0:
                continue

            # Session quality bonus
            session_mult = {"prime": 1.1, "active": 1.0, "off_hours": 0.7,
                           "dead_zone": 0.0, "weekend": 0.0}.get(sig.session_quality, 0.8)
            if session_mult == 0:
                continue

            # Signal consistency (stable high scores = better)
            consistency = self._signal_consistency(sig.asset)

            adjusted = base * age_mult * quality_mult * session_mult * consistency
            scored.append((adjusted, sig))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored]

    def _signal_consistency(self, asset: str) -> float:
        """Measure signal consistency: consistent high scores get a bonus."""
        history = self._signal_history.get(asset, [])
        if len(history) < 3:
            return 1.0
        import numpy as np
        recent = history[-5:]
        avg = np.mean(recent)
        std = np.std(recent)
        # Low variance + high average = consistent strong signal
        if avg > 80 and std < 10:
            return 1.15
        elif avg > 70 and std < 15:
            return 1.05
        return 1.0

    def _scan_loop(self):
        while self._scanning:
            self.scan_available_assets()
            time.sleep(self._scan_interval)

    @staticmethod
    def _extract_currencies(asset: str) -> list[str]:
        """Extract currency codes from pair name."""
        clean = asset.upper().replace("(OTC)", "").replace("_OTC", "").strip()
        clean = clean.replace("/", "").replace(" ", "").replace("-", "")
        if len(clean) >= 6:
            return [clean[:3], clean[3:6]]
        elif len(clean) >= 3:
            return [clean[:3]]
        return []

    def print_dashboard(self):
        from colorama import Fore, Style

        ranked = self.get_ranked_assets()
        if not ranked:
            return

        print(f"\n  {Fore.CYAN}Multi-Asset Monitor ({len(ranked)} assets):{Style.RESET_ALL}")
        for sig in ranked[:10]:
            dir_color = Fore.GREEN if sig.direction == "BUY" else Fore.RED
            q_color = {"A": Fore.GREEN, "B": Fore.CYAN, "C": Fore.YELLOW}.get(sig.quality, Fore.RED)
            age = int(time.time() - sig.timestamp)
            print(f"    {sig.asset:20s} | {dir_color}{sig.direction:4s}{Style.RESET_ALL} | "
                  f"Score: {sig.score:.0f} | {q_color}{sig.quality}{Style.RESET_ALL} | "
                  f"C:{sig.confluence}/8 | Vol:{sig.volatility_class:9s} | {age}s")
