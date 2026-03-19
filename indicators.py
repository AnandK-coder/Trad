"""Technical indicators for price analysis.

Implements all major indicators from scratch using NumPy for performance.
No external TA library dependency required.
"""

import numpy as np
import config


# ---------------------------------------------------------------------------
# Moving Averages
# ---------------------------------------------------------------------------

def sma(data: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average."""
    if len(data) < period:
        return np.full_like(data, np.nan)
    result = np.full_like(data, np.nan, dtype=np.float64)
    cumsum = np.cumsum(data)
    result[period - 1:] = (cumsum[period - 1:] - np.concatenate(([0], cumsum[:-period]))) / period
    return result


def ema(data: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    if len(data) < period:
        return np.full_like(data, np.nan)
    result = np.full(len(data), np.nan, dtype=np.float64)
    multiplier = 2.0 / (period + 1)
    # Seed with SMA
    result[period - 1] = np.mean(data[:period])
    for i in range(period, len(data)):
        result[i] = (data[i] - result[i - 1]) * multiplier + result[i - 1]
    return result


def wma(data: np.ndarray, period: int) -> np.ndarray:
    """Weighted Moving Average."""
    if len(data) < period:
        return np.full_like(data, np.nan)
    weights = np.arange(1, period + 1, dtype=np.float64)
    weight_sum = weights.sum()
    result = np.full(len(data), np.nan, dtype=np.float64)
    for i in range(period - 1, len(data)):
        result[i] = np.dot(data[i - period + 1:i + 1], weights) / weight_sum
    return result


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

def rsi(closes: np.ndarray, period: int = None) -> np.ndarray:
    """Relative Strength Index."""
    period = period or config.RSI_PERIOD
    if len(closes) < period + 1:
        return np.full(len(closes), np.nan)

    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    result = np.full(len(closes), np.nan, dtype=np.float64)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    if avg_loss == 0:
        result[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

def macd(closes: np.ndarray, fast: int = None, slow: int = None,
         signal_period: int = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD: returns (macd_line, signal_line, histogram)."""
    fast = fast or config.MACD_FAST
    slow = slow or config.MACD_SLOW
    signal_period = signal_period or config.MACD_SIGNAL

    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line[~np.isnan(macd_line)], signal_period)

    # Align signal line with macd_line
    full_signal = np.full_like(macd_line, np.nan)
    valid_macd_start = np.argmax(~np.isnan(macd_line))
    if len(signal_line) > 0:
        full_signal[valid_macd_start + signal_period - 1:valid_macd_start + len(signal_line) + signal_period - 1] = signal_line[signal_period - 1:]

    histogram = macd_line - full_signal
    return macd_line, full_signal, histogram


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

def bollinger_bands(closes: np.ndarray, period: int = None,
                    std_dev: float = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands: returns (upper, middle, lower)."""
    period = period or config.BOLLINGER_PERIOD
    std_dev = std_dev or config.BOLLINGER_STD

    middle = sma(closes, period)
    rolling_std = np.full_like(closes, np.nan, dtype=np.float64)
    for i in range(period - 1, len(closes)):
        rolling_std[i] = np.std(closes[i - period + 1:i + 1], ddof=0)

    upper = middle + std_dev * rolling_std
    lower = middle - std_dev * rolling_std
    return upper, middle, lower


# ---------------------------------------------------------------------------
# Stochastic Oscillator
# ---------------------------------------------------------------------------

def stochastic(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
               k_period: int = None, d_period: int = None) -> tuple[np.ndarray, np.ndarray]:
    """Stochastic Oscillator: returns (%K, %D)."""
    k_period = k_period or config.STOCHASTIC_K
    d_period = d_period or config.STOCHASTIC_D

    n = len(closes)
    k_values = np.full(n, np.nan, dtype=np.float64)

    for i in range(k_period - 1, n):
        highest = np.max(highs[i - k_period + 1:i + 1])
        lowest = np.min(lows[i - k_period + 1:i + 1])
        if highest != lowest:
            k_values[i] = 100.0 * (closes[i] - lowest) / (highest - lowest)
        else:
            k_values[i] = 50.0

    d_values = sma(k_values, d_period)
    return k_values, d_values


# ---------------------------------------------------------------------------
# ATR (Average True Range)
# ---------------------------------------------------------------------------

def atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        period: int = None) -> np.ndarray:
    """Average True Range."""
    period = period or config.ATR_PERIOD
    n = len(closes)
    if n < 2:
        return np.full(n, np.nan)

    tr = np.full(n, np.nan, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        )

    result = np.full(n, np.nan, dtype=np.float64)
    if n >= period:
        result[period - 1] = np.mean(tr[:period])
        for i in range(period, n):
            result[i] = (result[i - 1] * (period - 1) + tr[i]) / period

    return result


# ---------------------------------------------------------------------------
# CCI (Commodity Channel Index)
# ---------------------------------------------------------------------------

def cci(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        period: int = None) -> np.ndarray:
    """Commodity Channel Index."""
    period = period or config.CCI_PERIOD
    typical_price = (highs + lows + closes) / 3.0
    tp_sma = sma(typical_price, period)

    mean_dev = np.full_like(closes, np.nan, dtype=np.float64)
    for i in range(period - 1, len(closes)):
        mean_dev[i] = np.mean(np.abs(typical_price[i - period + 1:i + 1] - tp_sma[i]))

    result = np.where(mean_dev != 0, (typical_price - tp_sma) / (0.015 * mean_dev), 0.0)
    result[:period - 1] = np.nan
    return result


# ---------------------------------------------------------------------------
# Williams %R
# ---------------------------------------------------------------------------

def williams_r(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
               period: int = None) -> np.ndarray:
    """Williams %R."""
    period = period or config.WILLIAMS_R_PERIOD
    n = len(closes)
    result = np.full(n, np.nan, dtype=np.float64)

    for i in range(period - 1, n):
        highest = np.max(highs[i - period + 1:i + 1])
        lowest = np.min(lows[i - period + 1:i + 1])
        if highest != lowest:
            result[i] = -100.0 * (highest - closes[i]) / (highest - lowest)
        else:
            result[i] = -50.0

    return result


# ---------------------------------------------------------------------------
# ADX (Average Directional Index)
# ---------------------------------------------------------------------------

def adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        period: int = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ADX: returns (adx, +DI, -DI)."""
    period = period or config.ADX_PERIOD
    n = len(closes)

    if n < period + 1:
        nan_arr = np.full(n, np.nan)
        return nan_arr, nan_arr.copy(), nan_arr.copy()

    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    tr = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]

        plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0.0
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        )

    # Smoothed values
    smoothed_tr = np.full(n, np.nan, dtype=np.float64)
    smoothed_plus_dm = np.full(n, np.nan, dtype=np.float64)
    smoothed_minus_dm = np.full(n, np.nan, dtype=np.float64)

    smoothed_tr[period] = np.sum(tr[1:period + 1])
    smoothed_plus_dm[period] = np.sum(plus_dm[1:period + 1])
    smoothed_minus_dm[period] = np.sum(minus_dm[1:period + 1])

    for i in range(period + 1, n):
        smoothed_tr[i] = smoothed_tr[i - 1] - smoothed_tr[i - 1] / period + tr[i]
        smoothed_plus_dm[i] = smoothed_plus_dm[i - 1] - smoothed_plus_dm[i - 1] / period + plus_dm[i]
        smoothed_minus_dm[i] = smoothed_minus_dm[i - 1] - smoothed_minus_dm[i - 1] / period + minus_dm[i]

    plus_di = np.where(smoothed_tr != 0, 100.0 * smoothed_plus_dm / smoothed_tr, 0.0)
    minus_di = np.where(smoothed_tr != 0, 100.0 * smoothed_minus_dm / smoothed_tr, 0.0)

    dx = np.where((plus_di + minus_di) != 0,
                  100.0 * np.abs(plus_di - minus_di) / (plus_di + minus_di), 0.0)
    dx[:period] = np.nan

    adx_arr = np.full(n, np.nan, dtype=np.float64)
    start = 2 * period
    if start < n:
        adx_arr[start] = np.nanmean(dx[period:start + 1])
        for i in range(start + 1, n):
            if not np.isnan(adx_arr[i - 1]):
                adx_arr[i] = (adx_arr[i - 1] * (period - 1) + dx[i]) / period

    return adx_arr, plus_di, minus_di


# ---------------------------------------------------------------------------
# Ichimoku Cloud
# ---------------------------------------------------------------------------

def ichimoku(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
             tenkan: int = None, kijun: int = None,
             senkou_b: int = None) -> dict[str, np.ndarray]:
    """Ichimoku Cloud: returns dict with tenkan_sen, kijun_sen, senkou_a, senkou_b, chikou."""
    tenkan = tenkan or config.ICHIMOKU_TENKAN
    kijun = kijun or config.ICHIMOKU_KIJUN
    senkou_b = senkou_b or config.ICHIMOKU_SENKOU_B
    n = len(closes)

    def donchian_mid(h, l, period):
        result = np.full(n, np.nan, dtype=np.float64)
        for i in range(period - 1, n):
            result[i] = (np.max(h[i - period + 1:i + 1]) + np.min(l[i - period + 1:i + 1])) / 2.0
        return result

    tenkan_sen = donchian_mid(highs, lows, tenkan)
    kijun_sen = donchian_mid(highs, lows, kijun)

    # Senkou Span A = average of tenkan and kijun, shifted forward by kijun periods
    senkou_a = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not np.isnan(tenkan_sen[i]) and not np.isnan(kijun_sen[i]):
            senkou_a[i] = (tenkan_sen[i] + kijun_sen[i]) / 2.0

    # Senkou Span B = donchian mid of senkou_b period, shifted forward
    senkou_b_line = donchian_mid(highs, lows, senkou_b)

    # Chikou Span = close shifted back by kijun periods
    chikou = np.full(n, np.nan, dtype=np.float64)
    if n > kijun:
        chikou[:n - kijun] = closes[kijun:]

    return {
        "tenkan_sen": tenkan_sen,
        "kijun_sen": kijun_sen,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b_line,
        "chikou": chikou,
    }


# ---------------------------------------------------------------------------
# Parabolic SAR
# ---------------------------------------------------------------------------

def parabolic_sar(highs: np.ndarray, lows: np.ndarray,
                  af_start: float = None,
                  af_max: float = None) -> tuple[np.ndarray, np.ndarray]:
    """Parabolic SAR: returns (sar_values, trend_direction).
    trend_direction: 1 = uptrend, -1 = downtrend.
    """
    af_start = af_start or config.PARABOLIC_SAR_AF
    af_max = af_max or config.PARABOLIC_SAR_MAX_AF
    n = len(highs)

    if n < 2:
        return np.full(n, np.nan), np.zeros(n)

    sar = np.full(n, np.nan, dtype=np.float64)
    direction = np.zeros(n, dtype=np.float64)

    # Initialize
    is_uptrend = highs[1] > highs[0]
    af = af_start
    if is_uptrend:
        sar[0] = lows[0]
        ep = highs[0]
    else:
        sar[0] = highs[0]
        ep = lows[0]

    direction[0] = 1.0 if is_uptrend else -1.0

    for i in range(1, n):
        if is_uptrend:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            sar[i] = min(sar[i], lows[i - 1])
            if i >= 2:
                sar[i] = min(sar[i], lows[i - 2])

            if lows[i] < sar[i]:
                # Switch to downtrend
                is_uptrend = False
                sar[i] = ep
                ep = lows[i]
                af = af_start
            else:
                if highs[i] > ep:
                    ep = highs[i]
                    af = min(af + af_start, af_max)
        else:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            sar[i] = max(sar[i], highs[i - 1])
            if i >= 2:
                sar[i] = max(sar[i], highs[i - 2])

            if highs[i] > sar[i]:
                # Switch to uptrend
                is_uptrend = True
                sar[i] = ep
                ep = highs[i]
                af = af_start
            else:
                if lows[i] < ep:
                    ep = lows[i]
                    af = min(af + af_start, af_max)

        direction[i] = 1.0 if is_uptrend else -1.0

    return sar, direction


# ---------------------------------------------------------------------------
# Support and Resistance Levels
# ---------------------------------------------------------------------------

def find_support_resistance(highs: np.ndarray, lows: np.ndarray,
                            closes: np.ndarray,
                            lookback: int = 50) -> tuple[list[float], list[float]]:
    """Find key support and resistance levels using pivot points."""
    n = len(closes)
    if n < 5:
        return [], []

    window = min(lookback, n)
    recent_highs = highs[-window:]
    recent_lows = lows[-window:]
    recent_closes = closes[-window:]

    supports = []
    resistances = []

    # Find local minima and maxima (pivot points)
    for i in range(2, len(recent_closes) - 2):
        # Resistance: local high
        if (recent_highs[i] > recent_highs[i - 1] and
            recent_highs[i] > recent_highs[i - 2] and
            recent_highs[i] > recent_highs[i + 1] and
            recent_highs[i] > recent_highs[i + 2]):
            resistances.append(recent_highs[i])

        # Support: local low
        if (recent_lows[i] < recent_lows[i - 1] and
            recent_lows[i] < recent_lows[i - 2] and
            recent_lows[i] < recent_lows[i + 1] and
            recent_lows[i] < recent_lows[i + 2]):
            supports.append(recent_lows[i])

    # Remove levels too close together (cluster them)
    supports = _cluster_levels(supports)
    resistances = _cluster_levels(resistances)

    return supports, resistances


def _cluster_levels(levels: list[float], threshold_pct: float = 0.001) -> list[float]:
    """Cluster nearby price levels together."""
    if not levels:
        return []
    levels = sorted(levels)
    clustered = [levels[0]]
    for level in levels[1:]:
        if abs(level - clustered[-1]) / clustered[-1] > threshold_pct:
            clustered.append(level)
        else:
            clustered[-1] = (clustered[-1] + level) / 2.0
    return clustered


# ---------------------------------------------------------------------------
# Trend Strength Analysis
# ---------------------------------------------------------------------------

def trend_strength(closes: np.ndarray) -> dict:
    """Analyze overall trend strength using multiple methods."""
    n = len(closes)
    if n < 20:
        return {"direction": 0, "strength": 0.0, "label": "NEUTRAL"}

    # Method 1: Price relative to moving averages
    ema_9 = ema(closes, 9)
    ema_21 = ema(closes, 21)
    sma_50 = sma(closes, min(50, n))

    ma_score = 0
    if not np.isnan(ema_9[-1]):
        ma_score += 1 if closes[-1] > ema_9[-1] else -1
    if not np.isnan(ema_21[-1]):
        ma_score += 1 if closes[-1] > ema_21[-1] else -1
    if not np.isnan(sma_50[-1]):
        ma_score += 1 if closes[-1] > sma_50[-1] else -1

    # Method 2: EMA alignment (9 > 21 > 50 = strong uptrend)
    alignment = 0
    if not np.isnan(ema_9[-1]) and not np.isnan(ema_21[-1]):
        alignment += 1 if ema_9[-1] > ema_21[-1] else -1
    if not np.isnan(ema_21[-1]) and not np.isnan(sma_50[-1]):
        alignment += 1 if ema_21[-1] > sma_50[-1] else -1

    # Method 3: Higher highs / lower lows
    hh_ll = 0
    recent = closes[-10:]
    mid = len(recent) // 2
    if np.mean(recent[mid:]) > np.mean(recent[:mid]):
        hh_ll = 1
    elif np.mean(recent[mid:]) < np.mean(recent[:mid]):
        hh_ll = -1

    total = ma_score + alignment + hh_ll
    direction = 1 if total > 0 else (-1 if total < 0 else 0)
    strength = min(abs(total) / 6.0, 1.0) * 100

    label = "NEUTRAL"
    if direction > 0:
        label = "BULLISH" if strength > 50 else "WEAK BULLISH"
    elif direction < 0:
        label = "BEARISH" if strength > 50 else "WEAK BEARISH"

    return {"direction": direction, "strength": strength, "label": label}


# ---------------------------------------------------------------------------
# DEMA / TEMA (Double & Triple Exponential Moving Average)
# ---------------------------------------------------------------------------

def dema(data: np.ndarray, period: int) -> np.ndarray:
    """Double Exponential Moving Average — less lag than EMA."""
    e1 = ema(data, period)
    valid = e1[~np.isnan(e1)]
    if len(valid) < period:
        return e1
    e2 = ema(valid, period)
    result = np.full_like(data, np.nan, dtype=np.float64)
    start = len(data) - len(valid)
    e2_full = np.full(len(valid), np.nan, dtype=np.float64)
    offset = len(valid) - len(e2)
    e2_full[offset:] = e2[offset:]
    for i in range(len(valid)):
        if not np.isnan(e1[start + i]) and not np.isnan(e2_full[i]):
            result[start + i] = 2.0 * e1[start + i] - e2_full[i]
    return result


def tema(data: np.ndarray, period: int) -> np.ndarray:
    """Triple Exponential Moving Average — even less lag."""
    e1 = ema(data, period)
    valid1 = e1[~np.isnan(e1)]
    if len(valid1) < period:
        return e1
    e2 = ema(valid1, period)
    valid2 = e2[~np.isnan(e2)]
    if len(valid2) < period:
        return e1
    e3 = ema(valid2, period)
    result = np.full_like(data, np.nan, dtype=np.float64)
    # Simplified: compute from the end
    n = min(len(e3) - np.argmax(~np.isnan(e3)), len(valid2), len(valid1), len(data))
    for i in range(1, n + 1):
        idx = len(data) - i
        i1 = len(e1) - i
        i2 = len(e2) - i
        i3 = len(e3) - i
        if i1 >= 0 and i2 >= 0 and i3 >= 0:
            v1, v2, v3 = e1[i1], e2[i2], e3[i3]
            if not (np.isnan(v1) or np.isnan(v2) or np.isnan(v3)):
                result[idx] = 3.0 * v1 - 3.0 * v2 + v3
    return result


def hull_ma(data: np.ndarray, period: int) -> np.ndarray:
    """Hull Moving Average — very responsive, low lag."""
    half = max(period // 2, 1)
    sqrt_p = max(int(np.sqrt(period)), 1)
    wma_half = wma(data, half)
    wma_full = wma(data, period)
    diff = 2.0 * wma_half - wma_full
    valid = diff[~np.isnan(diff)]
    if len(valid) < sqrt_p:
        return np.full_like(data, np.nan)
    hma_vals = wma(valid, sqrt_p)
    result = np.full_like(data, np.nan, dtype=np.float64)
    offset = len(data) - len(hma_vals)
    result[offset:] = hma_vals
    return result


# ---------------------------------------------------------------------------
# Rate of Change (ROC)
# ---------------------------------------------------------------------------

def roc(closes: np.ndarray, period: int = 12) -> np.ndarray:
    """Rate of Change — momentum oscillator as percentage."""
    n = len(closes)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        if closes[i - period] != 0:
            result[i] = ((closes[i] - closes[i - period]) / closes[i - period]) * 100.0
    return result


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def momentum(closes: np.ndarray, period: int = 10) -> np.ndarray:
    """Simple price momentum (difference)."""
    n = len(closes)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        result[i] = closes[i] - closes[i - period]
    return result


# ---------------------------------------------------------------------------
# TRIX
# ---------------------------------------------------------------------------

def trix(closes: np.ndarray, period: int = 15) -> np.ndarray:
    """TRIX — triple-smoothed EMA rate of change."""
    e1 = ema(closes, period)
    valid1 = e1[~np.isnan(e1)]
    if len(valid1) < period:
        return np.full_like(closes, np.nan)
    e2 = ema(valid1, period)
    valid2 = e2[~np.isnan(e2)]
    if len(valid2) < period:
        return np.full_like(closes, np.nan)
    e3 = ema(valid2, period)
    result = np.full_like(closes, np.nan, dtype=np.float64)
    # TRIX = percentage change of e3
    offset = len(closes) - len(e3)
    for i in range(1, len(e3)):
        if not np.isnan(e3[i]) and not np.isnan(e3[i - 1]) and e3[i - 1] != 0:
            result[offset + i] = ((e3[i] - e3[i - 1]) / e3[i - 1]) * 100.0
    return result


# ---------------------------------------------------------------------------
# Keltner Channels
# ---------------------------------------------------------------------------

def keltner_channels(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                     ema_period: int = 20, atr_period: int = 14,
                     multiplier: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keltner Channels: returns (upper, middle, lower)."""
    middle = ema(closes, ema_period)
    atr_vals = atr(highs, lows, closes, atr_period)
    upper = middle + multiplier * atr_vals
    lower = middle - multiplier * atr_vals
    return upper, middle, lower


# ---------------------------------------------------------------------------
# Donchian Channels
# ---------------------------------------------------------------------------

def donchian_channels(highs: np.ndarray, lows: np.ndarray,
                      period: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Donchian Channels: returns (upper, middle, lower)."""
    n = len(highs)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    for i in range(period - 1, n):
        upper[i] = np.max(highs[i - period + 1:i + 1])
        lower[i] = np.min(lows[i - period + 1:i + 1])
    middle = (upper + lower) / 2.0
    return upper, middle, lower


# ---------------------------------------------------------------------------
# Elder Ray (Bull & Bear Power)
# ---------------------------------------------------------------------------

def elder_ray(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
              period: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """Elder Ray Index: returns (bull_power, bear_power)."""
    ema_vals = ema(closes, period)
    bull = highs - ema_vals
    bear = lows - ema_vals
    return bull, bear


# ---------------------------------------------------------------------------
# VWAP (using tick-volume proxy)
# ---------------------------------------------------------------------------

def vwap(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
         volumes: np.ndarray) -> np.ndarray:
    """Volume Weighted Average Price."""
    typical = (highs + lows + closes) / 3.0
    cumvol = np.cumsum(volumes)
    cumtp = np.cumsum(typical * volumes)
    result = np.where(cumvol != 0, cumtp / cumvol, np.nan)
    return result.astype(np.float64)


# ---------------------------------------------------------------------------
# On Balance Volume (OBV)
# ---------------------------------------------------------------------------

def obv(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """On Balance Volume."""
    n = len(closes)
    result = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            result[i] = result[i - 1] + volumes[i]
        elif closes[i] < closes[i - 1]:
            result[i] = result[i - 1] - volumes[i]
        else:
            result[i] = result[i - 1]
    return result


# ---------------------------------------------------------------------------
# Chaikin Oscillator
# ---------------------------------------------------------------------------

def chaikin_oscillator(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                       volumes: np.ndarray,
                       fast: int = 3, slow: int = 10) -> np.ndarray:
    """Chaikin Oscillator (EMA of Accumulation/Distribution)."""
    n = len(closes)
    ad_line = np.zeros(n, dtype=np.float64)
    for i in range(n):
        rng = highs[i] - lows[i]
        if rng != 0:
            mfm = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / rng
        else:
            mfm = 0.0
        mfv = mfm * volumes[i]
        ad_line[i] = (ad_line[i - 1] if i > 0 else 0) + mfv

    ema_fast = ema(ad_line, fast)
    ema_slow = ema(ad_line, slow)
    return ema_fast - ema_slow


# ---------------------------------------------------------------------------
# Pivot Points
# ---------------------------------------------------------------------------

def pivot_points(high: float, low: float, close: float) -> dict[str, float]:
    """Classic pivot points from prior candle's HLC. Returns dict with PP, R1-R3, S1-S3."""
    pp = (high + low + close) / 3.0
    return {
        "PP": pp,
        "R1": 2.0 * pp - low,
        "R2": pp + (high - low),
        "R3": high + 2.0 * (pp - low),
        "S1": 2.0 * pp - high,
        "S2": pp - (high - low),
        "S3": low - 2.0 * (high - pp),
    }


# ---------------------------------------------------------------------------
# Choppiness Index
# ---------------------------------------------------------------------------

def choppiness_index(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                     period: int = 14) -> np.ndarray:
    """Choppiness Index — measures whether market is trending or ranging.
    Values 0-100: >61.8 = choppy/ranging, <38.2 = trending.
    """
    atr_vals = atr(highs, lows, closes, 1)  # 1-period ATR = True Range
    n = len(closes)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        atr_sum = np.nansum(atr_vals[i - period + 1:i + 1])
        highest = np.max(highs[i - period + 1:i + 1])
        lowest = np.min(lows[i - period + 1:i + 1])
        hl_range = highest - lowest
        if hl_range > 0 and atr_sum > 0:
            result[i] = 100.0 * np.log10(atr_sum / hl_range) / np.log10(period)
    return result


# ---------------------------------------------------------------------------
# Aroon
# ---------------------------------------------------------------------------

def aroon(highs: np.ndarray, lows: np.ndarray,
          period: int = 25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aroon indicator: returns (aroon_up, aroon_down, aroon_osc)."""
    n = len(highs)
    up = np.full(n, np.nan, dtype=np.float64)
    down = np.full(n, np.nan, dtype=np.float64)
    for i in range(period, n):
        window_h = highs[i - period:i + 1]
        window_l = lows[i - period:i + 1]
        # argmax gives index within window: 0=oldest, period=most recent
        # Aroon Up = 100% when high is most recent, 0% when oldest
        up[i] = (np.argmax(window_h) / period) * 100.0
        down[i] = (np.argmin(window_l) / period) * 100.0
    osc = up - down
    return up, down, osc


# ---------------------------------------------------------------------------
# Market Regime Detection
# ---------------------------------------------------------------------------

def detect_market_regime(highs: np.ndarray, lows: np.ndarray,
                         closes: np.ndarray) -> dict:
    """Detect whether market is trending, ranging, or volatile.
    Returns dict with regime, volatility, trend_direction, confidence.
    """
    n = len(closes)
    if n < 30:
        return {"regime": "unknown", "volatility": 0.0, "trend_direction": 0, "confidence": 0.0}

    # ADX for trend strength
    adx_vals, plus_di, minus_di = adx(highs, lows, closes)
    adx_v = adx_vals[-1] if not np.isnan(adx_vals[-1]) else 0.0

    # Choppiness for ranging detection
    chop = choppiness_index(highs, lows, closes)
    chop_v = chop[-1] if not np.isnan(chop[-1]) else 50.0

    # ATR for volatility
    atr_vals = atr(highs, lows, closes)
    atr_v = atr_vals[-1] if not np.isnan(atr_vals[-1]) else 0.0
    avg_price = np.mean(closes[-14:]) if n >= 14 else closes[-1]
    volatility_pct = (atr_v / avg_price * 100.0) if avg_price > 0 else 0.0

    # Determine regime
    if adx_v > 25 and chop_v < 50:
        regime = "trending"
        confidence = min((adx_v - 25) / 25.0, 1.0)
    elif chop_v > 61.8:
        regime = "ranging"
        confidence = min((chop_v - 50) / 30.0, 1.0)
    else:
        regime = "transitional"
        confidence = 0.4

    # Trend direction from DI
    pdi = plus_di[-1] if not np.isnan(plus_di[-1]) else 0
    mdi = minus_di[-1] if not np.isnan(minus_di[-1]) else 0
    trend_dir = 1 if pdi > mdi else (-1 if mdi > pdi else 0)

    return {
        "regime": regime,
        "volatility": volatility_pct,
        "trend_direction": trend_dir,
        "confidence": confidence,
        "adx": adx_v,
        "choppiness": chop_v,
    }


# ---------------------------------------------------------------------------
# Fibonacci Retracement Levels
# ---------------------------------------------------------------------------

def fibonacci_levels(highs: np.ndarray, lows: np.ndarray,
                     lookback: int = 50) -> dict:
    """Calculate Fibonacci retracement levels from the recent swing high/low.
    Returns dict with levels and trend direction used to calculate them.
    """
    n = len(highs)
    if n < lookback:
        lookback = n
    if lookback < 5:
        return {"levels": {}, "direction": 0}

    recent_h = highs[-lookback:]
    recent_l = lows[-lookback:]
    swing_high = np.max(recent_h)
    swing_low = np.min(recent_l)
    high_idx = np.argmax(recent_h)
    low_idx = np.argmin(recent_l)

    diff = swing_high - swing_low
    if diff <= 0:
        return {"levels": {}, "direction": 0}

    ratios = {
        "0.0": 0.0, "0.236": 0.236, "0.382": 0.382,
        "0.5": 0.5, "0.618": 0.618, "0.786": 0.786, "1.0": 1.0,
    }

    # Direction: if high came after low => uptrend retracement
    if high_idx > low_idx:
        direction = 1  # uptrend
        levels = {k: swing_high - diff * v for k, v in ratios.items()}
    else:
        direction = -1  # downtrend
        levels = {k: swing_low + diff * v for k, v in ratios.items()}

    return {"levels": levels, "direction": direction, "swing_high": swing_high, "swing_low": swing_low}


# ---------------------------------------------------------------------------
# Price Action Structure (HH/HL/LH/LL)
# ---------------------------------------------------------------------------

def price_action_structure(highs: np.ndarray, lows: np.ndarray,
                           lookback: int = 20) -> dict:
    """Detect higher highs/higher lows (uptrend) or lower highs/lower lows (downtrend).
    Returns structure info with direction and strength.
    """
    n = len(highs)
    if n < lookback:
        return {"direction": 0, "strength": 0, "pattern": "unknown", "swings": 0}

    # Find swing points (local highs and lows with 3-bar pivot)
    swing_highs = []
    swing_lows = []
    for i in range(2, min(lookback, n - 2)):
        idx = n - 1 - i
        if highs[idx] >= highs[idx - 1] and highs[idx] >= highs[idx + 1] and \
           highs[idx] >= highs[idx - 2] and highs[idx] >= highs[idx + 2]:
            swing_highs.append(highs[idx])
        if lows[idx] <= lows[idx - 1] and lows[idx] <= lows[idx + 1] and \
           lows[idx] <= lows[idx - 2] and lows[idx] <= lows[idx + 2]:
            swing_lows.append(lows[idx])

    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return {"direction": 0, "strength": 0, "pattern": "insufficient", "swings": 0}

    # Most recent swings first
    hh_count = sum(1 for i in range(len(swing_highs) - 1) if swing_highs[i] > swing_highs[i + 1])
    lh_count = sum(1 for i in range(len(swing_highs) - 1) if swing_highs[i] < swing_highs[i + 1])
    hl_count = sum(1 for i in range(len(swing_lows) - 1) if swing_lows[i] > swing_lows[i + 1])
    ll_count = sum(1 for i in range(len(swing_lows) - 1) if swing_lows[i] < swing_lows[i + 1])

    total_h = max(hh_count + lh_count, 1)
    total_l = max(hl_count + ll_count, 1)

    if hh_count > lh_count and hl_count > ll_count:
        direction = 1
        strength = (hh_count / total_h + hl_count / total_l) / 2.0
        pattern = "HH/HL (uptrend)"
    elif lh_count > hh_count and ll_count > hl_count:
        direction = -1
        strength = (lh_count / total_h + ll_count / total_l) / 2.0
        pattern = "LH/LL (downtrend)"
    else:
        direction = 0
        strength = 0
        pattern = "mixed"

    return {"direction": direction, "strength": strength, "pattern": pattern,
            "swings": len(swing_highs) + len(swing_lows)}


# ---------------------------------------------------------------------------
# Multi-Indicator Divergence
# ---------------------------------------------------------------------------

def multi_divergence(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                     lookback: int = 14) -> dict:
    """Check for divergence across RSI, MACD, and Stochastic simultaneously.
    Returns dict with divergence type and count of agreeing indicators.
    """
    n = len(closes)
    if n < lookback + 10:
        return {"type": "none", "count": 0, "direction": 0}

    # Recent price swing comparison (last `lookback` vs previous `lookback`)
    half = lookback // 2
    recent_close = closes[-half:]
    prev_close = closes[-(lookback):-half]
    price_making_lower = recent_close[-1] < prev_close[-1] and np.min(recent_close) < np.min(prev_close)
    price_making_higher = recent_close[-1] > prev_close[-1] and np.max(recent_close) > np.max(prev_close)

    bull_div_count = 0
    bear_div_count = 0

    # RSI divergence
    rsi_vals = rsi(closes)
    valid = rsi_vals[~np.isnan(rsi_vals)]
    if len(valid) >= lookback:
        rsi_recent = valid[-half:]
        rsi_prev = valid[-(lookback):-half]
        if price_making_lower and rsi_recent[-1] > rsi_prev[-1]:
            bull_div_count += 1
        if price_making_higher and rsi_recent[-1] < rsi_prev[-1]:
            bear_div_count += 1

    # MACD histogram divergence
    _, _, hist = macd(closes)
    valid_h = hist[~np.isnan(hist)]
    if len(valid_h) >= lookback:
        h_recent = valid_h[-half:]
        h_prev = valid_h[-(lookback):-half]
        if price_making_lower and np.mean(h_recent) > np.mean(h_prev):
            bull_div_count += 1
        if price_making_higher and np.mean(h_recent) < np.mean(h_prev):
            bear_div_count += 1

    # Stochastic divergence
    k_vals, _ = stochastic(highs, lows, closes)
    valid_k = k_vals[~np.isnan(k_vals)]
    if len(valid_k) >= lookback:
        k_recent = valid_k[-half:]
        k_prev = valid_k[-(lookback):-half]
        if price_making_lower and k_recent[-1] > k_prev[-1]:
            bull_div_count += 1
        if price_making_higher and k_recent[-1] < k_prev[-1]:
            bear_div_count += 1

    if bull_div_count >= 2:
        return {"type": "bullish", "count": bull_div_count, "direction": 1}
    elif bear_div_count >= 2:
        return {"type": "bearish", "count": bear_div_count, "direction": -1}
    return {"type": "none", "count": 0, "direction": 0}


# ---------------------------------------------------------------------------
# Moving Average Ribbon
# ---------------------------------------------------------------------------

def ma_ribbon(closes: np.ndarray,
              periods: list[int] = None) -> dict:
    """Compute a ribbon of EMAs and measure alignment.
    Returns dict with direction, alignment score (0-1), and spread.
    """
    if periods is None:
        periods = [5, 8, 13, 21, 34, 55]
    mas = []
    for p in periods:
        e = ema(closes, p)
        val = e[-1] if not np.isnan(e[-1]) else None
        if val is not None:
            mas.append(val)

    if len(mas) < 3:
        return {"direction": 0, "alignment": 0.0, "spread": 0.0}

    # Check if perfectly ordered (bull: short > long, bear: short < long)
    bull_ordered = all(mas[i] >= mas[i + 1] for i in range(len(mas) - 1))
    bear_ordered = all(mas[i] <= mas[i + 1] for i in range(len(mas) - 1))

    # Count how many pairs are in order
    bull_pairs = sum(1 for i in range(len(mas) - 1) if mas[i] > mas[i + 1])
    bear_pairs = sum(1 for i in range(len(mas) - 1) if mas[i] < mas[i + 1])
    total_pairs = len(mas) - 1

    if bull_ordered:
        direction = 1
        alignment = 1.0
    elif bear_ordered:
        direction = -1
        alignment = 1.0
    elif bull_pairs > bear_pairs:
        direction = 1
        alignment = bull_pairs / total_pairs
    elif bear_pairs > bull_pairs:
        direction = -1
        alignment = bear_pairs / total_pairs
    else:
        direction = 0
        alignment = 0.0

    # Spread as percentage of price
    spread = (max(mas) - min(mas)) / closes[-1] * 100 if closes[-1] != 0 else 0

    return {"direction": direction, "alignment": alignment, "spread": spread}


# ---------------------------------------------------------------------------
# Volume Profile / Relative Volume
# ---------------------------------------------------------------------------

def relative_volume(volumes: np.ndarray, period: int = 20) -> float:
    """Ratio of current volume to average volume. >1.5 = high, <0.5 = low."""
    if len(volumes) < period + 1:
        return 1.0
    avg = np.mean(volumes[-(period + 1):-1])
    if avg == 0:
        return 1.0
    return float(volumes[-1] / avg)


# ---------------------------------------------------------------------------
# Supertrend
# ---------------------------------------------------------------------------

def supertrend(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
               period: int = 10, multiplier: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Supertrend indicator: returns (supertrend_line, direction).
    direction: 1 = bullish, -1 = bearish.
    """
    n = len(closes)
    if n < period + 1:
        return np.full(n, np.nan), np.zeros(n)

    atr_vals = atr(highs, lows, closes, period)
    hl2 = (highs + lows) / 2.0

    upper_band = np.full(n, np.nan, dtype=np.float64)
    lower_band = np.full(n, np.nan, dtype=np.float64)
    st = np.full(n, np.nan, dtype=np.float64)
    direction = np.ones(n, dtype=np.float64)

    for i in range(period, n):
        if np.isnan(atr_vals[i]):
            continue
        basic_upper = hl2[i] + multiplier * atr_vals[i]
        basic_lower = hl2[i] - multiplier * atr_vals[i]

        if i == period:
            upper_band[i] = basic_upper
            lower_band[i] = basic_lower
            st[i] = upper_band[i]
            direction[i] = -1
            continue

        # Adjust bands
        if not np.isnan(upper_band[i - 1]):
            upper_band[i] = basic_upper if basic_upper < upper_band[i - 1] or closes[i - 1] > upper_band[i - 1] else upper_band[i - 1]
        else:
            upper_band[i] = basic_upper

        if not np.isnan(lower_band[i - 1]):
            lower_band[i] = basic_lower if basic_lower > lower_band[i - 1] or closes[i - 1] < lower_band[i - 1] else lower_band[i - 1]
        else:
            lower_band[i] = basic_lower

        # Direction
        prev_dir = direction[i - 1]
        if prev_dir == -1 and closes[i] > upper_band[i]:
            direction[i] = 1
        elif prev_dir == 1 and closes[i] < lower_band[i]:
            direction[i] = -1
        else:
            direction[i] = prev_dir

        st[i] = lower_band[i] if direction[i] == 1 else upper_band[i]

    return st, direction


# ---------------------------------------------------------------------------
# Squeeze Momentum (Bollinger inside Keltner)
# ---------------------------------------------------------------------------

def squeeze_momentum(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                     bb_period: int = 20, bb_mult: float = 2.0,
                     kc_period: int = 20, kc_mult: float = 1.5) -> dict:
    """Detect when Bollinger Bands are inside Keltner Channels (squeeze).
    Returns dict with squeeze_on, momentum_value, momentum_direction.
    """
    bb_upper, bb_mid, bb_lower = bollinger_bands(closes, bb_period, bb_mult)
    kc_upper, kc_mid, kc_lower = keltner_channels(highs, lows, closes, kc_period, 14, kc_mult)

    n = len(closes)
    squeeze_on = np.full(n, False)
    mom_val = np.full(n, np.nan, dtype=np.float64)

    for i in range(max(bb_period, kc_period) - 1, n):
        if (not np.isnan(bb_upper[i]) and not np.isnan(kc_upper[i]) and
                not np.isnan(bb_lower[i]) and not np.isnan(kc_lower[i])):
            squeeze_on[i] = bb_lower[i] > kc_lower[i] and bb_upper[i] < kc_upper[i]

    # Momentum: linear regression of (close - avg(highest_high, lowest_low) + sma) / 2
    donch_mid = np.full(n, np.nan, dtype=np.float64)
    for i in range(bb_period - 1, n):
        hh = np.max(highs[i - bb_period + 1:i + 1])
        ll = np.min(lows[i - bb_period + 1:i + 1])
        donch_mid[i] = (hh + ll) / 2.0

    sma_vals = sma(closes, bb_period)
    for i in range(bb_period - 1, n):
        if not np.isnan(donch_mid[i]) and not np.isnan(sma_vals[i]):
            mom_val[i] = closes[i] - (donch_mid[i] + sma_vals[i]) / 2.0

    return {
        "squeeze_on": squeeze_on,
        "momentum": mom_val,
    }


# ---------------------------------------------------------------------------
# Stochastic RSI
# ---------------------------------------------------------------------------

def stoch_rsi(closes: np.ndarray, rsi_period: int = 14,
              stoch_period: int = 14, k_smooth: int = 3,
              d_smooth: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Stochastic RSI: applies Stochastic formula to RSI values.
    Returns (K, D) both 0-100.
    """
    rsi_vals = rsi(closes, rsi_period)
    n = len(closes)
    k_vals = np.full(n, np.nan, dtype=np.float64)

    for i in range(stoch_period + rsi_period, n):
        window = rsi_vals[i - stoch_period + 1:i + 1]
        valid = window[~np.isnan(window)]
        if len(valid) >= stoch_period // 2:
            rsi_min = np.min(valid)
            rsi_max = np.max(valid)
            if rsi_max != rsi_min:
                k_vals[i] = 100.0 * (rsi_vals[i] - rsi_min) / (rsi_max - rsi_min)
            else:
                k_vals[i] = 50.0

    k_smooth_vals = sma(k_vals, k_smooth)
    d_vals = sma(k_smooth_vals, d_smooth)
    return k_smooth_vals, d_vals


# ---------------------------------------------------------------------------
# Fisher Transform
# ---------------------------------------------------------------------------

def fisher_transform(highs: np.ndarray, lows: np.ndarray,
                     period: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Fisher Transform: normalizes price for clear reversals.
    Returns (fisher, trigger/signal).
    """
    n = len(highs)
    fisher = np.full(n, np.nan, dtype=np.float64)
    trigger = np.full(n, np.nan, dtype=np.float64)
    value = 0.0
    prev_fisher = 0.0

    for i in range(period - 1, n):
        highest = np.max(highs[i - period + 1:i + 1])
        lowest = np.min(lows[i - period + 1:i + 1])
        mid = (highs[i] + lows[i]) / 2.0

        if highest != lowest:
            raw = 2.0 * ((mid - lowest) / (highest - lowest) - 0.5)
        else:
            raw = 0.0

        # Clamp to avoid log domain errors
        raw = max(min(raw, 0.999), -0.999)
        value = 0.5 * np.log((1.0 + raw) / (1.0 - raw)) + 0.5 * value

        trigger[i] = prev_fisher
        fisher[i] = value
        prev_fisher = value

    return fisher, trigger


# ---------------------------------------------------------------------------
# Money Flow Index (MFI) — Volume-weighted RSI
# ---------------------------------------------------------------------------

def mfi(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
        volumes: np.ndarray, period: int = 14) -> np.ndarray:
    """Money Flow Index — volume-weighted RSI. Returns 0-100."""
    n = len(closes)
    if n < period + 1:
        return np.full(n, np.nan)

    typical = (highs + lows + closes) / 3.0
    raw_mf = typical * volumes

    result = np.full(n, np.nan, dtype=np.float64)

    for i in range(period, n):
        pos_mf = 0.0
        neg_mf = 0.0
        for j in range(i - period + 1, i + 1):
            if typical[j] > typical[j - 1]:
                pos_mf += raw_mf[j]
            elif typical[j] < typical[j - 1]:
                neg_mf += raw_mf[j]

        if neg_mf == 0:
            result[i] = 100.0
        else:
            mf_ratio = pos_mf / neg_mf
            result[i] = 100.0 - 100.0 / (1.0 + mf_ratio)

    return result


# ---------------------------------------------------------------------------
# McGinley Dynamic Moving Average
# ---------------------------------------------------------------------------

def mcginley_dynamic(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """McGinley Dynamic — adaptive moving average that adjusts speed.
    Avoids whipsaws better than EMA.
    """
    n = len(closes)
    if n < period:
        return np.full(n, np.nan)

    result = np.full(n, np.nan, dtype=np.float64)
    result[period - 1] = np.mean(closes[:period])

    for i in range(period, n):
        prev = result[i - 1]
        if prev == 0:
            result[i] = closes[i]
            continue
        ratio = closes[i] / prev
        result[i] = prev + (closes[i] - prev) / (period * ratio ** 4)

    return result


# ---------------------------------------------------------------------------
# Linear Regression Channel
# ---------------------------------------------------------------------------

def linear_regression_channel(closes: np.ndarray,
                              period: int = 25) -> dict:
    """Linear Regression with channel.
    Returns dict with slope, r_squared, upper, lower, regression line value.
    """
    n = len(closes)
    if n < period:
        return {"slope": 0, "r_squared": 0, "value": 0, "upper": 0, "lower": 0,
                "deviation": 0, "direction": 0}

    y = closes[-period:]
    x = np.arange(period, dtype=np.float64)

    # Linear regression
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    ss_xy = np.sum((x - x_mean) * (y - y_mean))
    ss_xx = np.sum((x - x_mean) ** 2)

    if ss_xx == 0:
        return {"slope": 0, "r_squared": 0, "value": y_mean, "upper": y_mean,
                "lower": y_mean, "deviation": 0, "direction": 0}

    slope = ss_xy / ss_xx
    intercept = y_mean - slope * x_mean

    # R-squared
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0

    # Channel
    std_dev = np.std(y - y_pred)
    reg_value = slope * (period - 1) + intercept

    # Normalize slope relative to price
    norm_slope = (slope / y_mean) * 1000 if y_mean != 0 else 0

    return {
        "slope": slope,
        "norm_slope": norm_slope,
        "r_squared": max(0, r_squared),
        "value": reg_value,
        "upper": reg_value + 2 * std_dev,
        "lower": reg_value - 2 * std_dev,
        "deviation": std_dev,
        "direction": 1 if slope > 0 else (-1 if slope < 0 else 0),
    }


# ---------------------------------------------------------------------------
# Volatility Ratio
# ---------------------------------------------------------------------------

def volatility_ratio(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                     period: int = 14) -> np.ndarray:
    """Volatility Ratio: current true range / ATR. >1 = expansion, <1 = contraction."""
    n = len(closes)
    if n < period + 1:
        return np.full(n, np.nan)

    atr_vals = atr(highs, lows, closes, period)
    result = np.full(n, np.nan, dtype=np.float64)

    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1])
        )
        if not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
            result[i] = tr / atr_vals[i]

    return result


# ---------------------------------------------------------------------------
# Candle Strength Index
# ---------------------------------------------------------------------------

def candle_strength_index(opens: np.ndarray, highs: np.ndarray,
                          lows: np.ndarray, closes: np.ndarray,
                          period: int = 5) -> dict:
    """Measure candle quality for the last N candles.
    Returns body ratio, wick ratio, consistency score, direction bias.
    """
    n = len(closes)
    if n < period:
        return {"body_ratio": 0, "consistency": 0, "direction": 0, "strength": 0}

    body_ratios = []
    directions = []
    for i in range(n - period, n):
        rng = highs[i] - lows[i]
        if rng > 0:
            body = abs(closes[i] - opens[i])
            body_ratios.append(body / rng)
        else:
            body_ratios.append(0)
        directions.append(1 if closes[i] > opens[i] else -1)

    avg_body_ratio = np.mean(body_ratios)

    # Consistency: how many candles agree in direction
    bull_count = sum(1 for d in directions if d > 0)
    bear_count = sum(1 for d in directions if d < 0)
    consistency = max(bull_count, bear_count) / period

    # Direction bias
    direction = 1 if bull_count > bear_count else (-1 if bear_count > bull_count else 0)

    # Strength: body ratio * consistency
    strength = avg_body_ratio * consistency

    return {
        "body_ratio": avg_body_ratio,
        "consistency": consistency,
        "direction": direction,
        "strength": strength,
    }


# ---------------------------------------------------------------------------
# Trend Exhaustion Detection
# ---------------------------------------------------------------------------

def trend_exhaustion(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                     period: int = 14) -> dict:
    """Detect when a trend is losing momentum (exhaustion).
    Uses: diminishing momentum, increasing wicks opposite to trend, RSI extreme.
    """
    n = len(closes)
    if n < period + 5:
        return {"exhausted": False, "direction": 0, "score": 0}

    rsi_vals = rsi(closes, period)
    rsi_v = rsi_vals[-1] if not np.isnan(rsi_vals[-1]) else 50

    recent = closes[-period:]
    first_half = recent[:period // 2]
    second_half = recent[period // 2:]

    # Price momentum change
    first_change = first_half[-1] - first_half[0]
    second_change = second_half[-1] - second_half[0]

    exhaustion_score = 0
    direction = 0

    # Uptrend exhaustion
    if first_change > 0 and second_change > 0:
        direction = 1
        # Momentum slowing
        if abs(second_change) < abs(first_change) * 0.5:
            exhaustion_score += 2
        elif abs(second_change) < abs(first_change) * 0.75:
            exhaustion_score += 1

        # RSI extreme
        if rsi_v > 75:
            exhaustion_score += 2
        elif rsi_v > 65:
            exhaustion_score += 1

        # Upper wicks increasing (rejection)
        recent_wicks = [highs[n - i] - max(closes[n - i], closes[n - i - 1] if n - i - 1 >= 0 else closes[n - i])
                        for i in range(1, min(6, n))]
        if len(recent_wicks) >= 3:
            if np.mean(recent_wicks[:2]) > np.mean(recent_wicks[2:]) * 1.5:
                exhaustion_score += 1

    # Downtrend exhaustion
    elif first_change < 0 and second_change < 0:
        direction = -1
        if abs(second_change) < abs(first_change) * 0.5:
            exhaustion_score += 2
        elif abs(second_change) < abs(first_change) * 0.75:
            exhaustion_score += 1

        if rsi_v < 25:
            exhaustion_score += 2
        elif rsi_v < 35:
            exhaustion_score += 1

        recent_wicks = [min(closes[n - i], closes[n - i - 1] if n - i - 1 >= 0 else closes[n - i]) - lows[n - i]
                        for i in range(1, min(6, n))]
        if len(recent_wicks) >= 3:
            if np.mean(recent_wicks[:2]) > np.mean(recent_wicks[2:]) * 1.5:
                exhaustion_score += 1

    return {
        "exhausted": exhaustion_score >= 3,
        "direction": direction,
        "score": exhaustion_score,
    }


# ---------------------------------------------------------------------------
# Accumulation/Distribution Line
# ---------------------------------------------------------------------------

def ad_line(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
            volumes: np.ndarray) -> np.ndarray:
    """Accumulation/Distribution Line."""
    n = len(closes)
    result = np.zeros(n, dtype=np.float64)
    for i in range(n):
        rng = highs[i] - lows[i]
        if rng != 0:
            clv = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / rng
        else:
            clv = 0.0
        ad_val = clv * volumes[i]
        result[i] = (result[i - 1] if i > 0 else 0) + ad_val
    return result


# ---------------------------------------------------------------------------
# Volume-Price Trend Confirmation
# ---------------------------------------------------------------------------

def volume_price_confirmation(closes: np.ndarray, volumes: np.ndarray,
                              period: int = 10) -> dict:
    """Check if volume confirms price movement.
    Rising price + rising volume = confirmed trend.
    Rising price + falling volume = weak trend.
    """
    n = len(closes)
    if n < period + 1:
        return {"confirmed": False, "score": 0, "description": "insufficient data"}

    price_change = closes[-1] - closes[-period]
    vol_avg_recent = np.mean(volumes[-period // 2:])
    vol_avg_prior = np.mean(volumes[-period:-period // 2])

    if vol_avg_prior == 0:
        vol_trend = 1.0
    else:
        vol_trend = vol_avg_recent / vol_avg_prior

    confirmed = False
    score = 0

    if price_change > 0:
        if vol_trend > 1.2:
            confirmed = True
            score = 1
            desc = "Bullish + rising volume (confirmed)"
        elif vol_trend > 0.8:
            score = 0
            desc = "Bullish + flat volume (neutral)"
        else:
            score = -1
            desc = "Bullish + falling volume (weak/divergent)"
    elif price_change < 0:
        if vol_trend > 1.2:
            confirmed = True
            score = -1
            desc = "Bearish + rising volume (confirmed)"
        elif vol_trend > 0.8:
            score = 0
            desc = "Bearish + flat volume (neutral)"
        else:
            score = 1
            desc = "Bearish + falling volume (weak/divergent)"
    else:
        desc = "Flat price"

    return {"confirmed": confirmed, "score": score, "description": desc, "vol_trend": vol_trend}


# ---------------------------------------------------------------------------
# Consecutive Candle Analysis
# ---------------------------------------------------------------------------

def consecutive_candles(closes: np.ndarray, opens: np.ndarray,
                        max_look: int = 10) -> dict:
    """Count consecutive bullish/bearish candles and measure streak strength."""
    n = len(closes)
    if n < 2:
        return {"streak": 0, "direction": 0, "avg_body": 0}

    streak = 0
    direction = 1 if closes[-1] > opens[-1] else -1

    for i in range(n - 1, max(n - 1 - max_look, 0), -1):
        if direction > 0 and closes[i] > opens[i]:
            streak += 1
        elif direction < 0 and closes[i] < opens[i]:
            streak += 1
        else:
            break

    # Average body size of streak
    bodies = []
    for i in range(n - 1, max(n - 1 - streak, 0), -1):
        bodies.append(abs(closes[i] - opens[i]))

    return {
        "streak": streak,
        "direction": direction,
        "avg_body": np.mean(bodies) if bodies else 0,
    }
