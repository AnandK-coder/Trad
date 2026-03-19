"""Sound Alert — plays audio alerts when signals are generated."""

import threading
import sys


def _beep_winsound(frequency: int, duration_ms: int):
    """Windows-only beep using winsound."""
    try:
        import winsound
        winsound.Beep(frequency, duration_ms)
    except Exception:
        pass


def _beep_fallback():
    """Cross-platform fallback beep."""
    sys.stdout.write('\a')
    sys.stdout.flush()


class SoundAlert:
    """Plays sound alerts for trading signals."""

    # Alert patterns: (frequency_hz, duration_ms, repeat)
    PATTERNS = {
        "BUY_STRONG":   [(880, 150), (1100, 150), (1320, 200)],
        "BUY":          [(880, 200), (1100, 200)],
        "SELL_STRONG":  [(660, 150), (440, 150), (330, 200)],
        "SELL":         [(660, 200), (440, 200)],
        "WIN":          [(1000, 100), (1200, 100), (1400, 100), (1600, 200)],
        "LOSS":         [(400, 300), (300, 400)],
        "WARNING":      [(800, 100), (0, 100), (800, 100)],
        "STARTUP":      [(523, 100), (659, 100), (784, 100), (1047, 200)],
    }

    def __init__(self, enabled: bool = True):
        self._enabled = enabled
        self._is_windows = sys.platform == "win32"

    @property
    def enabled(self):
        return self._enabled

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def toggle(self):
        self._enabled = not self._enabled

    def play(self, pattern_name: str):
        """Play a named alert pattern in a background thread."""
        if not self._enabled:
            return
        pattern = self.PATTERNS.get(pattern_name)
        if not pattern:
            return
        threading.Thread(target=self._play_pattern, args=(pattern,), daemon=True).start()

    def alert_signal(self, signal):
        """Play appropriate alert for a trading signal."""
        if not self._enabled:
            return
        key = signal.direction
        if signal.strength == "STRONG":
            key += "_STRONG"
        self.play(key)

    def alert_outcome(self, result: str):
        """Play alert for trade outcome."""
        if result == "WIN":
            self.play("WIN")
        elif result == "LOSS":
            self.play("LOSS")

    def _play_pattern(self, pattern: list):
        """Play a sequence of beeps."""
        import time
        for freq, dur in pattern:
            if freq == 0:
                time.sleep(dur / 1000.0)
            elif self._is_windows:
                _beep_winsound(freq, dur)
            else:
                _beep_fallback()
                time.sleep(dur / 1000.0)
