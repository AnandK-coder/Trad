"""Configuration settings for the Quotex Trading Bot."""

# Quotex platform URL
QUOTEX_URL = "https://qxbroker.com/en/sign-up/fast/"

# Browser settings
BROWSER_HEADLESS = False
BROWSER_SLOW_MO = 0
VIEWPORT_WIDTH = 1920
VIEWPORT_HEIGHT = 1080

# Data collection settings
MAX_CANDLES_HISTORY = 500     # Maximum candles to keep in memory
MIN_CANDLES_FOR_ANALYSIS = 100  # Minimum candles needed before generating signals

# Signal engine settings
SIGNAL_STRENGTH_THRESHOLD = 55  # Minimum combined score (0-100) to emit a signal
STRONG_SIGNAL_THRESHOLD = 75    # Score threshold for "STRONG" signals

# Technical indicator parameters
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2.0

EMA_SHORT = 9
EMA_MEDIUM = 21
EMA_LONG = 50

SMA_SHORT = 10
SMA_MEDIUM = 20
SMA_LONG = 50

STOCHASTIC_K = 14
STOCHASTIC_D = 3
STOCHASTIC_OVERBOUGHT = 80
STOCHASTIC_OVERSOLD = 20

ATR_PERIOD = 14

CCI_PERIOD = 20
CCI_OVERBOUGHT = 100
CCI_OVERSOLD = -100

WILLIAMS_R_PERIOD = 14
WILLIAMS_R_OVERBOUGHT = -20
WILLIAMS_R_OVERSOLD = -80

ADX_PERIOD = 14
ADX_STRONG_TREND = 25

ICHIMOKU_TENKAN = 9
ICHIMOKU_KIJUN = 26
ICHIMOKU_SENKOU_B = 52

PARABOLIC_SAR_AF = 0.02
PARABOLIC_SAR_MAX_AF = 0.2

# New indicator parameters
ROC_PERIOD = 12
MOMENTUM_PERIOD = 10
HULL_MA_PERIOD = 16
DEMA_PERIOD = 21
TEMA_PERIOD = 14
TRIX_PERIOD = 15

# Supertrend parameters
SUPERTREND_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0

# Stochastic RSI parameters
STOCH_RSI_PERIOD = 14
STOCH_RSI_K = 3
STOCH_RSI_D = 3

# Fisher Transform
FISHER_PERIOD = 10

# MFI parameters
MFI_PERIOD = 14
MFI_OVERBOUGHT = 80
MFI_OVERSOLD = 20

# McGinley Dynamic
MCGINLEY_PERIOD = 14

# Linear Regression
LINREG_PERIOD = 25

# Anti-whipsaw: min candles between direction changes
MIN_CANDLES_BETWEEN_FLIPS = 5

# Consecutive candle confirmation
MIN_CONSECUTIVE_CANDLES = 3

# Ultra-accuracy filters
MIN_CONFLUENCE_FOR_SIGNAL = 3     # Minimum confluence groups agreeing (out of 8)
MIN_MTF_AGREEMENT = 2             # Minimum higher timeframes confirming
MIN_DIRECTIONAL_BIAS = 0.20       # Minimum net score / dominant score ratio
MIN_SIGNAL_COOLDOWN = 10.0        # Minimum seconds between any signals
QUALITY_GATE = "B"                # Only emit this grade or higher (A or B)

# Signal weights (how much each indicator contributes to the final score)
INDICATOR_WEIGHTS = {
    # Trend indicators
    "rsi": 10,
    "macd": 12,
    "bollinger": 10,
    "ema_cross": 12,
    "sma_trend": 8,
    "stochastic": 10,
    "cci": 6,
    "williams_r": 6,
    "adx": 8,
    "ichimoku": 10,
    "parabolic_sar": 8,
    "candlestick_patterns": 15,
    "support_resistance": 10,
    "trend_strength": 10,
    # Momentum / smoothing indicators
    "roc": 7,
    "momentum": 7,
    "hull_ma": 8,
    "dema_tema": 6,
    "trix": 6,
    "keltner": 7,
    "elder_ray": 7,
    "aroon": 7,
    # Advanced accuracy indicators
    "fibonacci": 10,
    "price_action": 12,
    "multi_divergence": 14,
    "ma_ribbon": 10,
    "volume_context": 5,
    "mtf_confirmation": 15,
    # New accuracy indicators
    "supertrend": 12,
    "squeeze_momentum": 10,
    "stoch_rsi": 8,
    "fisher_transform": 8,
    "mfi": 8,
    "mcginley": 6,
    "linear_regression": 10,
    "candle_strength": 8,
    "trend_exhaustion": 10,
    "volume_price": 8,
    "consecutive_candles": 6,
}

# Display settings
CLEAR_CONSOLE = True
SHOW_INDICATOR_DETAILS = True
SIGNAL_HISTORY_LENGTH = 20

# ──────────────────────────────────────────────
#  AUTO TRADING SETTINGS
# ──────────────────────────────────────────────
AUTO_TRADE_ENABLED = True            # Set True to enable auto trading
DEFAULT_TRADE_AMOUNT = 1.0            # Base trade amount in $
DEFAULT_EXPIRY_SECONDS = 60           # Default expiry for trades
MAX_DAILY_TRADES = 50                 # Maximum trades per day
MAX_CONSECUTIVE_LOSSES = 5            # Pause after N consecutive losses
MAX_DAILY_LOSS = 50.0                 # Stop trading after losing this much ($)
MIN_TRADE_INTERVAL = 0             # Min seconds between trades

# ──────────────────────────────────────────────
#  SOUND ALERT SETTINGS
# ──────────────────────────────────────────────
SOUND_ALERTS_ENABLED = True           # Enable/disable sound alerts

# ──────────────────────────────────────────────
#  TRADE LOGGING SETTINGS
# ──────────────────────────────────────────────
TRADE_LOG_DIR = "trade_logs"          # Directory for CSV trade logs
LOGGING_ENABLED = True                # Enable/disable trade logging

# ──────────────────────────────────────────────
#  SESSION FILTER SETTINGS
# ──────────────────────────────────────────────
SESSION_FILTER_ENABLED = True         # Enable session time filtering
SESSION_TIMEZONE_OFFSET = 5.5         # Timezone offset from UTC (5.5 = IST)
SESSION_STRICT_MODE = False           # True = only London-NY overlap
SESSION_ALLOW_OTC_ANYTIME = True      # OTC can trade anytime

# ──────────────────────────────────────────────
#  OTC STRATEGY SETTINGS
# ──────────────────────────────────────────────
OTC_DETECTION_ENABLED = True          # Auto-detect OTC markets

# ──────────────────────────────────────────────
#  MULTI-ASSET SETTINGS
# ──────────────────────────────────────────────
MULTI_ASSET_ENABLED = False           # Enable multi-asset scanning
MULTI_ASSET_SCAN_INTERVAL = 30        # Seconds between asset scans

# ──────────────────────────────────────────────
#  VOLATILITY EXPIRY SETTINGS
# ──────────────────────────────────────────────
VOLATILITY_EXPIRY_ENABLED = True      # Dynamic expiry based on volatility
MIN_EXPIRY_SECONDS = 15               # Minimum trade expiry
MAX_EXPIRY_SECONDS = 300              # Maximum trade expiry

# ──────────────────────────────────────────────
#  CORRELATION FILTER SETTINGS
# ──────────────────────────────────────────────
CORRELATION_FILTER_ENABLED = False    # Enable cross-pair correlation checks
CORRELATION_MIN_CONFIRMATION = 0.5    # Minimum confirmation score (0-1)

# ──────────────────────────────────────────────
#  AUTO RECONNECT SETTINGS
# ──────────────────────────────────────────────
AUTO_RECONNECT_ENABLED = True         # Enable auto reconnect on data loss
RECONNECT_MAX_RETRIES = 10            # Max retries before full restart
RECONNECT_HEALTH_INTERVAL = 15        # Seconds between health checks

# ──────────────────────────────────────────────
#  CONFIG HOT-RELOAD SETTINGS
# ──────────────────────────────────────────────
CONFIG_HOT_RELOAD_ENABLED = True      # Enable live config reloading
CONFIG_CHECK_INTERVAL = 5.0           # Seconds between config file checks

# ──────────────────────────────────────────────
#  PERFORMANCE ANALYTICS
# ──────────────────────────────────────────────
ANALYTICS_ENABLED = True              # Enable performance analytics
ANALYTICS_REPORT_INTERVAL = 300       # Seconds between auto-reports (5 min)
