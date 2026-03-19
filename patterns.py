"""Comprehensive candlestick pattern recognition.

Detects 40+ classic candlestick patterns and returns signals.
Each detector returns (direction, reliability):
  direction: 1 = bullish, -1 = bearish, 0 = neutral
  reliability: 0.0–1.0 confidence weight
"""

from candle_builder import Candle


# ===========================================================================
# Helper functions
# ===========================================================================

def _body(c: Candle) -> float:
    return abs(c.close - c.open)


def _range(c: Candle) -> float:
    return c.high - c.low if c.high != c.low else 0.0001


def _upper_shadow(c: Candle) -> float:
    return c.high - max(c.open, c.close)


def _lower_shadow(c: Candle) -> float:
    return min(c.open, c.close) - c.low


def _is_doji(c: Candle, threshold: float = 0.1) -> bool:
    return _body(c) <= _range(c) * threshold


def _is_bullish(c: Candle) -> bool:
    return c.close > c.open


def _is_bearish(c: Candle) -> bool:
    return c.close < c.open


def _mid_price(c: Candle) -> float:
    return (c.open + c.close) / 2.0


def _body_top(c: Candle) -> float:
    return max(c.open, c.close)


def _body_bottom(c: Candle) -> float:
    return min(c.open, c.close)


def _avg_body(candles: list[Candle], n: int = 5) -> float:
    recent = candles[-n:] if len(candles) >= n else candles
    if not recent:
        return 0.0001
    return max(sum(_body(c) for c in recent) / len(recent), 0.0001)


def _is_small_body(c: Candle, candles: list[Candle]) -> bool:
    return _body(c) < _avg_body(candles) * 0.5


def _is_large_body(c: Candle, candles: list[Candle]) -> bool:
    return _body(c) > _avg_body(candles) * 1.0


def _prior_trend(candles: list[Candle], lookback: int = 5) -> int:
    """Detect recent trend: 1=up, -1=down, 0=sideways."""
    if len(candles) < lookback + 1:
        return 0
    window = candles[-(lookback + 1):-1]
    if not window:
        return 0
    ups = sum(1 for c in window if _is_bullish(c))
    downs = sum(1 for c in window if _is_bearish(c))
    if ups >= lookback * 0.6:
        return 1
    if downs >= lookback * 0.6:
        return -1
    if window[-1].close > window[0].open:
        return 1
    elif window[-1].close < window[0].open:
        return -1
    return 0


# ===========================================================================
# SINGLE CANDLE PATTERNS
# ===========================================================================

def detect_doji(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    if _is_doji(c):
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.5
        elif trend == -1:
            return 1, 0.5
        return 0, 0.3
    return 0, 0.0


def detect_dragonfly_doji(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    rng = _range(c)
    if rng == 0:
        return 0, 0.0
    if (_is_doji(c, 0.05) and _lower_shadow(c) > rng * 0.6 and
            _upper_shadow(c) < rng * 0.1):
        trend = _prior_trend(candles)
        return (1, 0.7) if trend == -1 else (1, 0.4)
    return 0, 0.0


def detect_gravestone_doji(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    rng = _range(c)
    if rng == 0:
        return 0, 0.0
    if (_is_doji(c, 0.05) and _upper_shadow(c) > rng * 0.6 and
            _lower_shadow(c) < rng * 0.1):
        trend = _prior_trend(candles)
        return (-1, 0.7) if trend == 1 else (-1, 0.4)
    return 0, 0.0


def detect_long_legged_doji(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    rng = _range(c)
    if rng == 0:
        return 0, 0.0
    if (_is_doji(c, 0.08) and _upper_shadow(c) > rng * 0.3 and
            _lower_shadow(c) > rng * 0.3):
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.5
        elif trend == -1:
            return 1, 0.5
    return 0, 0.0


def detect_hammer(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0 or body < rng * 0.03:
        return 0, 0.0
    if _lower_shadow(c) >= body * 2 and _upper_shadow(c) <= body * 0.5:
        trend = _prior_trend(candles)
        return (1, 0.7) if trend == -1 else (0, 0.0)
    return 0, 0.0


def detect_hanging_man(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0 or body < rng * 0.03:
        return 0, 0.0
    if _lower_shadow(c) >= body * 2 and _upper_shadow(c) <= body * 0.5:
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.6
    return 0, 0.0


def detect_inverted_hammer(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0 or body < rng * 0.03:
        return 0, 0.0
    if _upper_shadow(c) >= body * 2 and _lower_shadow(c) <= body * 0.5:
        trend = _prior_trend(candles)
        if trend == -1:
            return 1, 0.6
    return 0, 0.0


def detect_shooting_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0 or body < rng * 0.03:
        return 0, 0.0
    if _upper_shadow(c) >= body * 2 and _lower_shadow(c) <= body * 0.5:
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.7
    return 0, 0.0


def detect_spinning_top(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0:
        return 0, 0.0
    if (body <= rng * 0.3 and _upper_shadow(c) > body * 0.5 and
            _lower_shadow(c) > body * 0.5 and not _is_doji(c)):
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.4
        elif trend == -1:
            return 1, 0.4
    return 0, 0.0


def detect_marubozu(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 1:
        return 0, 0.0
    c = candles[-1]
    rng = _range(c)
    if rng == 0:
        return 0, 0.0
    if _body(c) >= rng * 0.85:
        return (1 if _is_bullish(c) else -1), 0.7
    return 0, 0.0


def detect_belt_hold(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c = candles[-1]
    body = _body(c)
    rng = _range(c)
    if rng == 0 or body < rng * 0.5:
        return 0, 0.0
    trend = _prior_trend(candles)
    if _is_bullish(c) and (c.open - c.low) < rng * 0.05 and trend == -1:
        return 1, 0.6
    if _is_bearish(c) and (c.high - c.open) < rng * 0.05 and trend == 1:
        return -1, 0.6
    return 0, 0.0


# ===========================================================================
# TWO-CANDLE PATTERNS
# ===========================================================================

def detect_engulfing(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_is_bearish(prev) and _is_bullish(curr) and
            curr.open <= prev.close and curr.close >= prev.open and
            _body(curr) > _body(prev)):
        trend = _prior_trend(candles)
        return 1, (0.8 if trend == -1 else 0.5)
    if (_is_bullish(prev) and _is_bearish(curr) and
            curr.open >= prev.close and curr.close <= prev.open and
            _body(curr) > _body(prev)):
        trend = _prior_trend(candles)
        return -1, (0.8 if trend == 1 else 0.5)
    return 0, 0.0


def detect_harami(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_body_top(curr) < _body_top(prev) and _body_bottom(curr) > _body_bottom(prev)):
        if _is_bearish(prev) and _is_bullish(curr):
            return 1, 0.5
        if _is_bullish(prev) and _is_bearish(curr):
            return -1, 0.5
    return 0, 0.0


def detect_harami_cross(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_body_top(curr) < _body_top(prev) and _body_bottom(curr) > _body_bottom(prev)
            and _is_doji(curr)):
        if _is_bearish(prev):
            return 1, 0.6
        if _is_bullish(prev):
            return -1, 0.6
    return 0, 0.0


def detect_piercing_line(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_is_bearish(prev) and _is_bullish(curr) and
            curr.open < prev.low and
            curr.close > _mid_price(prev) and curr.close < prev.open):
        return 1, 0.7
    return 0, 0.0


def detect_dark_cloud_cover(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_is_bullish(prev) and _is_bearish(curr) and
            curr.open > prev.high and
            curr.close < _mid_price(prev) and curr.close > prev.open):
        return -1, 0.7
    return 0, 0.0


def detect_tweezer_top(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(curr) * 0.05 if _range(curr) > 0 else 0.0001
    if (abs(prev.high - curr.high) <= tol and
            _is_bullish(prev) and _is_bearish(curr)):
        return -1, 0.65
    return 0, 0.0


def detect_tweezer_bottom(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(curr) * 0.05 if _range(curr) > 0 else 0.0001
    if (abs(prev.low - curr.low) <= tol and
            _is_bearish(prev) and _is_bullish(curr)):
        return 1, 0.65
    return 0, 0.0


def detect_on_neck(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(prev) * 0.03
    if (_is_bearish(prev) and _is_bullish(curr) and
            curr.open < prev.low and abs(curr.close - prev.low) <= tol):
        return -1, 0.5
    return 0, 0.0


def detect_in_neck(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _body(prev) * 0.1
    if (_is_bearish(prev) and _is_bullish(curr) and
            curr.open < prev.low and abs(curr.close - prev.close) <= tol):
        return -1, 0.5
    return 0, 0.0


def detect_thrusting(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_is_bearish(prev) and _is_bullish(curr) and
            curr.open < prev.low and
            curr.close > prev.close and curr.close < _mid_price(prev)):
        return -1, 0.45
    return 0, 0.0


def detect_kicking(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if not (_body(prev) >= _range(prev) * 0.85 and _body(curr) >= _range(curr) * 0.85):
        return 0, 0.0
    if _is_bearish(prev) and _is_bullish(curr) and curr.open > prev.open:
        return 1, 0.9
    if _is_bullish(prev) and _is_bearish(curr) and curr.open < prev.open:
        return -1, 0.9
    return 0, 0.0


def detect_matching_low(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(curr) * 0.02 if _range(curr) > 0 else 0.0001
    if (_is_bearish(prev) and _is_bearish(curr) and
            abs(prev.close - curr.close) <= tol):
        return 1, 0.5
    return 0, 0.0


def detect_homing_pigeon(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    if (_is_bearish(prev) and _is_bearish(curr) and
            _body_top(curr) < _body_top(prev) and _body_bottom(curr) > _body_bottom(prev)):
        trend = _prior_trend(candles)
        if trend == -1:
            return 1, 0.5
    return 0, 0.0


def detect_counterattack(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(curr) * 0.03 if _range(curr) > 0 else 0.0001
    if (_is_bearish(prev) and _is_bullish(curr) and
            _is_large_body(prev, candles) and _is_large_body(curr, candles) and
            abs(curr.close - prev.close) <= tol):
        return 1, 0.6
    if (_is_bullish(prev) and _is_bearish(curr) and
            _is_large_body(prev, candles) and _is_large_body(curr, candles) and
            abs(curr.close - prev.close) <= tol):
        return -1, 0.6
    return 0, 0.0


def detect_separating_lines(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 2:
        return 0, 0.0
    prev, curr = candles[-2], candles[-1]
    tol = _range(curr) * 0.03 if _range(curr) > 0 else 0.0001
    if (_is_bearish(prev) and _is_bullish(curr) and
            abs(prev.open - curr.open) <= tol and _is_large_body(curr, candles)):
        return 1, 0.55
    if (_is_bullish(prev) and _is_bearish(curr) and
            abs(prev.open - curr.open) <= tol and _is_large_body(curr, candles)):
        return -1, 0.55
    return 0, 0.0


# ===========================================================================
# THREE-CANDLE PATTERNS
# ===========================================================================

def detect_morning_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(first) and _body(first) > _range(first) * 0.3 and
            _body(second) < _body(first) * 0.4 and
            _is_bullish(third) and _body(third) > _range(third) * 0.3 and
            third.close > _mid_price(first)):
        return 1, 0.8
    return 0, 0.0


def detect_evening_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(first) and _body(first) > _range(first) * 0.3 and
            _body(second) < _body(first) * 0.4 and
            _is_bearish(third) and _body(third) > _range(third) * 0.3 and
            third.close < _mid_price(first)):
        return -1, 0.8
    return 0, 0.0


def detect_morning_doji_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(first) and _body(first) > _range(first) * 0.3 and
            _is_doji(second) and
            _is_bullish(third) and _body(third) > _range(third) * 0.3 and
            third.close > _mid_price(first)):
        return 1, 0.85
    return 0, 0.0


def detect_evening_doji_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(first) and _body(first) > _range(first) * 0.3 and
            _is_doji(second) and
            _is_bearish(third) and _body(third) > _range(third) * 0.3 and
            third.close < _mid_price(first)):
        return -1, 0.85
    return 0, 0.0


def detect_abandoned_baby(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(first) and _is_doji(second) and _is_bullish(third) and
            second.high < first.low and second.high < third.low):
        return 1, 0.95
    if (_is_bullish(first) and _is_doji(second) and _is_bearish(third) and
            second.low > first.high and second.low > third.high):
        return -1, 0.95
    return 0, 0.0


def detect_three_white_soldiers(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (all(_is_bullish(c) for c in [c1, c2, c3]) and
            c2.close > c1.close and c3.close > c2.close and
            c2.open > c1.open and c3.open > c2.open and
            all(_body(c) > _range(c) * 0.4 for c in [c1, c2, c3]) and
            all(_upper_shadow(c) < _body(c) * 0.5 for c in [c1, c2, c3])):
        return 1, 0.8
    return 0, 0.0


def detect_three_black_crows(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (all(_is_bearish(c) for c in [c1, c2, c3]) and
            c2.close < c1.close and c3.close < c2.close and
            c2.open < c1.open and c3.open < c2.open and
            all(_body(c) > _range(c) * 0.4 for c in [c1, c2, c3]) and
            all(_lower_shadow(c) < _body(c) * 0.5 for c in [c1, c2, c3])):
        return -1, 0.8
    return 0, 0.0


def detect_three_inside_up(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(first) and _is_bullish(second) and
            _body_top(second) < _body_top(first) and
            _body_bottom(second) > _body_bottom(first) and
            _is_bullish(third) and third.close > first.open):
        return 1, 0.75
    return 0, 0.0


def detect_three_inside_down(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(first) and _is_bearish(second) and
            _body_top(second) < _body_top(first) and
            _body_bottom(second) > _body_bottom(first) and
            _is_bearish(third) and third.close < first.open):
        return -1, 0.75
    return 0, 0.0


def detect_three_outside_up(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(first) and _is_bullish(second) and
            second.open <= first.close and second.close >= first.open and
            _body(second) > _body(first) and
            _is_bullish(third) and third.close > second.close):
        return 1, 0.8
    return 0, 0.0


def detect_three_outside_down(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    first, second, third = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(first) and _is_bearish(second) and
            second.open >= first.close and second.close <= first.open and
            _body(second) > _body(first) and
            _is_bearish(third) and third.close < second.close):
        return -1, 0.8
    return 0, 0.0


def detect_three_line_strike(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 4:
        return 0, 0.0
    c1, c2, c3, c4 = candles[-4], candles[-3], candles[-2], candles[-1]
    if (all(_is_bearish(c) for c in [c1, c2, c3]) and
            c2.close < c1.close and c3.close < c2.close and
            _is_bullish(c4) and c4.open <= c3.close and c4.close >= c1.open):
        return 1, 0.7
    if (all(_is_bullish(c) for c in [c1, c2, c3]) and
            c2.close > c1.close and c3.close > c2.close and
            _is_bearish(c4) and c4.open >= c3.close and c4.close <= c1.open):
        return -1, 0.7
    return 0, 0.0


def detect_three_methods(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    c1, c2, c3, c4, c5 = candles[-5], candles[-4], candles[-3], candles[-2], candles[-1]
    if (_is_bullish(c1) and _is_large_body(c1, candles) and
            all(c.high < c1.high and c.low > c1.low for c in [c2, c3, c4]) and
            _is_bullish(c5) and c5.close > c1.close):
        return 1, 0.7
    if (_is_bearish(c1) and _is_large_body(c1, candles) and
            all(c.high < c1.high and c.low > c1.low for c in [c2, c3, c4]) and
            _is_bearish(c5) and c5.close < c1.close):
        return -1, 0.7
    return 0, 0.0


def detect_upside_gap_two_crows(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(c1) and _is_bearish(c2) and _is_bearish(c3) and
            c2.open > c1.close and
            c3.open > c2.open and c3.close < c2.close and c3.close > c1.close):
        return -1, 0.65
    return 0, 0.0


def detect_tasuki_gap(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (_is_bullish(c1) and _is_bullish(c2) and _is_bearish(c3) and
            c2.open > c1.close and
            c3.open > c2.open and c3.close < c2.open and c3.close > c1.close):
        return 1, 0.55
    if (_is_bearish(c1) and _is_bearish(c2) and _is_bullish(c3) and
            c2.open < c1.close and
            c3.open < c2.open and c3.close > c2.open and c3.close < c1.close):
        return -1, 0.55
    return 0, 0.0


def detect_advance_block(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (all(_is_bullish(c) for c in [c1, c2, c3]) and
            c2.close > c1.close and c3.close > c2.close and
            _body(c2) < _body(c1) and _body(c3) < _body(c2) and
            _upper_shadow(c3) > _body(c3)):
        return -1, 0.55
    return 0, 0.0


def detect_deliberation(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (all(_is_bullish(c) for c in [c1, c2, c3]) and
            _body(c1) > _avg_body(candles) and _body(c2) > _avg_body(candles) and
            _is_small_body(c3, candles) and c3.open >= c2.close * 0.99):
        return -1, 0.5
    return 0, 0.0


def detect_identical_three_crows(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    tol_2 = _range(c2) * 0.05
    tol_3 = _range(c3) * 0.05
    if (all(_is_bearish(c) for c in [c1, c2, c3]) and
            c2.close < c1.close and c3.close < c2.close and
            abs(c2.open - c1.close) <= tol_2 and abs(c3.open - c2.close) <= tol_3):
        return -1, 0.75
    return 0, 0.0


def detect_tri_star(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if all(_is_doji(c) for c in [c1, c2, c3]):
        trend = _prior_trend(candles)
        if trend == 1:
            return -1, 0.7
        elif trend == -1:
            return 1, 0.7
    return 0, 0.0


def detect_stick_sandwich(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    tol = _range(c1) * 0.03
    if (_is_bearish(c1) and _is_bullish(c2) and _is_bearish(c3) and
            abs(c1.close - c3.close) <= tol):
        return 1, 0.5
    return 0, 0.0


def detect_unique_three_river(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 3:
        return 0, 0.0
    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    if (_is_bearish(c1) and _is_large_body(c1, candles) and
            _is_bearish(c2) and c2.low < c1.low and
            _lower_shadow(c2) > _body(c2) and c2.close > c1.close and
            _is_bullish(c3) and _is_small_body(c3, candles) and c3.close < c2.close):
        return 1, 0.6
    return 0, 0.0


def detect_concealing_baby_swallow(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 4:
        return 0, 0.0
    c1, c2, c3, c4 = candles[-4], candles[-3], candles[-2], candles[-1]
    if (all(_is_bearish(c) for c in [c1, c2]) and
            _body(c1) >= _range(c1) * 0.8 and _body(c2) >= _range(c2) * 0.8 and
            _is_bearish(c3) and c3.open < c2.close and c3.high > c2.close and
            _is_bearish(c4) and c4.open > c3.high and c4.close < c3.low):
        return 1, 0.7
    return 0, 0.0


# ===========================================================================
# COMPLEX / MULTI-CANDLE PATTERNS
# ===========================================================================

def detect_island_reversal(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    for i in range(len(candles) - 4, max(len(candles) - 10, 0), -1):
        if i < 1:
            break
        if (candles[i].low > candles[i - 1].high and
                candles[-1].high < candles[-2].low):
            return -1, 0.85
        if (candles[i].high < candles[i - 1].low and
                candles[-1].low > candles[-2].high):
            return 1, 0.85
    return 0, 0.0


def detect_tower_top(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    avg = _avg_body(candles)
    c_first, c_last = candles[-5], candles[-1]
    middle = candles[-4:-1]
    if (_is_bullish(c_first) and _body(c_first) > avg * 1.2 and
            _is_bearish(c_last) and _body(c_last) > avg * 1.2 and
            all(_body(c) < avg * 0.7 for c in middle)):
        return -1, 0.65
    return 0, 0.0


def detect_tower_bottom(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    avg = _avg_body(candles)
    c_first, c_last = candles[-5], candles[-1]
    middle = candles[-4:-1]
    if (_is_bearish(c_first) and _body(c_first) > avg * 1.2 and
            _is_bullish(c_last) and _body(c_last) > avg * 1.2 and
            all(_body(c) < avg * 0.7 for c in middle)):
        return 1, 0.65
    return 0, 0.0


def detect_mat_hold(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    c1, c2, c3, c4, c5 = candles[-5], candles[-4], candles[-3], candles[-2], candles[-1]
    if (_is_bullish(c1) and _is_large_body(c1, candles) and
            _is_bearish(c2) and c2.open < c1.close and
            all(_body(c) < _body(c1) * 0.5 for c in [c2, c3, c4]) and
            min(c2.low, c3.low, c4.low) > c1.low and
            _is_bullish(c5) and c5.close > c1.close):
        return 1, 0.75
    return 0, 0.0


def detect_breakaway(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    c1, c2, c3, c4, c5 = candles[-5], candles[-4], candles[-3], candles[-2], candles[-1]
    if (_is_bearish(c1) and _is_large_body(c1, candles) and
            c2.open < c1.close and
            all(_is_bearish(c) or _is_small_body(c, candles) for c in [c2, c3, c4]) and
            _is_bullish(c5) and _is_large_body(c5, candles)):
        return 1, 0.7
    if (_is_bullish(c1) and _is_large_body(c1, candles) and
            c2.open > c1.close and
            all(_is_bullish(c) or _is_small_body(c, candles) for c in [c2, c3, c4]) and
            _is_bearish(c5) and _is_large_body(c5, candles)):
        return -1, 0.7
    return 0, 0.0


def detect_ladder_top(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    c1, c2, c3, c4, c5 = candles[-5], candles[-4], candles[-3], candles[-2], candles[-1]
    if (all(_is_bullish(c) for c in [c1, c2, c3]) and
            c2.close > c1.close and c3.close > c2.close and
            _is_bullish(c4) and _upper_shadow(c4) > _body(c4) and
            _is_bearish(c5) and c5.open < c4.close):
        return -1, 0.65
    return 0, 0.0


def detect_ladder_bottom(candles: list[Candle]) -> tuple[int, float]:
    if len(candles) < 5:
        return 0, 0.0
    c1, c2, c3, c4, c5 = candles[-5], candles[-4], candles[-3], candles[-2], candles[-1]
    if (all(_is_bearish(c) for c in [c1, c2, c3]) and
            c2.close < c1.close and c3.close < c2.close and
            _is_bearish(c4) and _lower_shadow(c4) > _body(c4) and
            _is_bullish(c5) and c5.open > c4.close):
        return 1, 0.65
    return 0, 0.0


# ===========================================================================
# MASTER DETECTION
# ===========================================================================

ALL_PATTERN_DETECTORS = {
    # Single candle
    "doji": detect_doji,
    "dragonfly_doji": detect_dragonfly_doji,
    "gravestone_doji": detect_gravestone_doji,
    "long_legged_doji": detect_long_legged_doji,
    "hammer": detect_hammer,
    "hanging_man": detect_hanging_man,
    "inverted_hammer": detect_inverted_hammer,
    "shooting_star": detect_shooting_star,
    "spinning_top": detect_spinning_top,
    "marubozu": detect_marubozu,
    "belt_hold": detect_belt_hold,
    # Two candle
    "engulfing": detect_engulfing,
    "harami": detect_harami,
    "harami_cross": detect_harami_cross,
    "piercing_line": detect_piercing_line,
    "dark_cloud_cover": detect_dark_cloud_cover,
    "tweezer_top": detect_tweezer_top,
    "tweezer_bottom": detect_tweezer_bottom,
    "on_neck": detect_on_neck,
    "in_neck": detect_in_neck,
    "thrusting": detect_thrusting,
    "kicking": detect_kicking,
    "matching_low": detect_matching_low,
    "homing_pigeon": detect_homing_pigeon,
    "counterattack": detect_counterattack,
    "separating_lines": detect_separating_lines,
    # Three candle
    "morning_star": detect_morning_star,
    "evening_star": detect_evening_star,
    "morning_doji_star": detect_morning_doji_star,
    "evening_doji_star": detect_evening_doji_star,
    "abandoned_baby": detect_abandoned_baby,
    "three_white_soldiers": detect_three_white_soldiers,
    "three_black_crows": detect_three_black_crows,
    "three_inside_up": detect_three_inside_up,
    "three_inside_down": detect_three_inside_down,
    "three_outside_up": detect_three_outside_up,
    "three_outside_down": detect_three_outside_down,
    "three_line_strike": detect_three_line_strike,
    "upside_gap_two_crows": detect_upside_gap_two_crows,
    "tasuki_gap": detect_tasuki_gap,
    "advance_block": detect_advance_block,
    "deliberation": detect_deliberation,
    "identical_three_crows": detect_identical_three_crows,
    "tri_star": detect_tri_star,
    "stick_sandwich": detect_stick_sandwich,
    "unique_three_river": detect_unique_three_river,
    "concealing_baby_swallow": detect_concealing_baby_swallow,
    # Complex
    "three_methods": detect_three_methods,
    "island_reversal": detect_island_reversal,
    "tower_top": detect_tower_top,
    "tower_bottom": detect_tower_bottom,
    "mat_hold": detect_mat_hold,
    "breakaway": detect_breakaway,
    "ladder_top": detect_ladder_top,
    "ladder_bottom": detect_ladder_bottom,
}


def detect_all_patterns(candles: list[Candle]) -> dict[str, tuple[int, float]]:
    """Run all pattern detectors. Returns {name: (direction, reliability)}."""
    if len(candles) < 2:
        return {}
    results = {}
    for name, detector in ALL_PATTERN_DETECTORS.items():
        try:
            direction, reliability = detector(candles)
            if direction != 0:
                results[name] = (direction, reliability)
        except Exception:
            pass
    return results


def get_pattern_consensus(patterns: dict[str, tuple[int, float]]) -> tuple[int, float, int]:
    """Get weighted pattern consensus.
    Returns (direction, weighted_confidence, count_of_active_patterns).
    """
    if not patterns:
        return 0, 0.0, 0

    bullish_weight = 0.0
    bearish_weight = 0.0
    count = len(patterns)

    for _name, (direction, reliability) in patterns.items():
        if direction > 0:
            bullish_weight += reliability
        elif direction < 0:
            bearish_weight += reliability

    total = bullish_weight + bearish_weight
    if total == 0:
        return 0, 0.0, count

    if bullish_weight > bearish_weight:
        return 1, bullish_weight / total, count
    elif bearish_weight > bullish_weight:
        return -1, bearish_weight / total, count
    return 0, 0.0, count
