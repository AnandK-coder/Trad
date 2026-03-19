"""Builds OHLC candles from raw price ticks."""

import time
from collections import deque
from dataclasses import dataclass, field
import numpy as np
import config


@dataclass
class Candle:
    """Represents a single OHLC candle."""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: int = 0  # tick count as proxy volume
    is_complete: bool = False

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> float:
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        return min(self.open, self.close) - self.low

    @property
    def total_range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close >= self.open

    @property
    def is_bearish(self) -> bool:
        return self.close < self.open

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


class CandleBuilder:
    """Builds OHLC candles from price ticks at the configured timeframe."""

    def __init__(self, timeframe_seconds: int = None):
        self._timeframe = timeframe_seconds or 5
        self._candles: deque[Candle] = deque(maxlen=config.MAX_CANDLES_HISTORY)
        self._current_candle: Candle | None = None
        self._current_interval_start: float = 0
        self._callbacks: list = []

    @property
    def candles(self) -> list[Candle]:
        """Return completed candles as a list."""
        return list(self._candles)

    @property
    def all_candles(self) -> list[Candle]:
        """Return all candles including the current incomplete one."""
        result = list(self._candles)
        if self._current_candle:
            result.append(self._current_candle)
        return result

    @property
    def candle_count(self) -> int:
        return len(self._candles)

    def on_candle_complete(self, callback):
        """Register a callback for when a candle completes."""
        self._callbacks.append(callback)

    def add_tick(self, tick):
        """Process a new price tick and build candles."""
        price = tick.price
        ts = tick.timestamp

        # Determine which interval this tick belongs to
        interval_start = ts - (ts % self._timeframe)

        if self._current_candle is None:
            # First tick ever
            self._current_interval_start = interval_start
            self._current_candle = Candle(
                timestamp=interval_start,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1,
            )
        elif interval_start > self._current_interval_start:
            # New interval — complete the current candle
            self._current_candle.is_complete = True
            self._candles.append(self._current_candle)

            # Notify callbacks
            for cb in self._callbacks:
                try:
                    cb(self._current_candle)
                except Exception:
                    pass

            # Start a new candle
            self._current_interval_start = interval_start
            self._current_candle = Candle(
                timestamp=interval_start,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1,
            )
        else:
            # Same interval — update the current candle
            self._current_candle.high = max(self._current_candle.high, price)
            self._current_candle.low = min(self._current_candle.low, price)
            self._current_candle.close = price
            self._current_candle.volume += 1

    def get_closes(self) -> np.ndarray:
        """Get array of closing prices from completed candles."""
        return np.array([c.close for c in self._candles], dtype=np.float64)

    def get_highs(self) -> np.ndarray:
        return np.array([c.high for c in self._candles], dtype=np.float64)

    def get_lows(self) -> np.ndarray:
        return np.array([c.low for c in self._candles], dtype=np.float64)

    def get_opens(self) -> np.ndarray:
        return np.array([c.open for c in self._candles], dtype=np.float64)

    def get_volumes(self) -> np.ndarray:
        return np.array([c.volume for c in self._candles], dtype=np.float64)

    def get_ohlc_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (opens, highs, lows, closes) arrays."""
        return self.get_opens(), self.get_highs(), self.get_lows(), self.get_closes()

    @property
    def current_candle(self) -> Candle | None:
        """Return the currently forming (incomplete) candle."""
        return self._current_candle

    @property
    def timeframe(self) -> int:
        """Return the candle timeframe in seconds."""
        return self._timeframe

    def get_countdown(self) -> tuple[int, float]:
        """Return (seconds_remaining, fraction_elapsed) for the current candle.
        seconds_remaining: seconds until current candle closes
        fraction_elapsed: 0.0 to 1.0 how much of the candle period has passed
        """
        if self._current_interval_start <= 0 or self._current_candle is None:
            return self._timeframe, 0.0

        now = time.time()
        candle_end = self._current_interval_start + self._timeframe
        remaining = max(0, candle_end - now)
        elapsed_frac = min(1.0, (now - self._current_interval_start) / self._timeframe)
        return int(remaining), elapsed_frac

    def set_timeframe(self, seconds: int):
        """Change the candle timeframe. Clears existing data."""
        self._timeframe = seconds
        self._candles.clear()
        self._current_candle = None
        self._current_interval_start = 0


class MultiTimeframeCandleBuilder:
    """Maintains multiple CandleBuilders at different timeframes simultaneously."""

    def __init__(self, timeframes: list[int] = None):
        self._timeframes = timeframes or [5, 15, 30, 60]
        self._builders: dict[int, CandleBuilder] = {}
        for tf in self._timeframes:
            self._builders[tf] = CandleBuilder(timeframe_seconds=tf)

    def add_tick(self, tick):
        """Forward tick to all timeframe builders."""
        for builder in self._builders.values():
            builder.add_tick(tick)

    def get_builder(self, timeframe: int) -> CandleBuilder:
        return self._builders.get(timeframe)

    def set_primary_timeframe(self, seconds: int):
        """Change the primary timeframe and rebuild higher TF builders.
        Only rebuilds if the timeframe actually changed.
        """
        if seconds == self._timeframes[0]:
            return False  # no change

        # Build new timeframe list: primary + multiples for higher TFs
        new_tfs = [seconds]
        for mult in [3, 6, 12]:
            htf = seconds * mult
            if htf not in new_tfs:
                new_tfs.append(htf)

        self._timeframes = new_tfs
        self._builders = {}
        for tf in self._timeframes:
            self._builders[tf] = CandleBuilder(timeframe_seconds=tf)
        return True

    @property
    def primary(self) -> CandleBuilder:
        """Return the shortest timeframe builder (primary)."""
        return self._builders[self._timeframes[0]]

    @property
    def primary_tf(self) -> int:
        """Return the primary timeframe in seconds."""
        return self._timeframes[0]

    @property
    def builders(self) -> dict[int, CandleBuilder]:
        """Return all builders by timeframe."""
        return self._builders

    @property
    def timeframes(self) -> list[int]:
        return list(self._timeframes)

    def get_all_candle_counts(self) -> dict[int, int]:
        return {tf: b.candle_count for tf, b in self._builders.items()}
