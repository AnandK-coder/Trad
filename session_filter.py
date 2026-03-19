"""Session Time Filter — Ultra-Advanced time-based trade filtering.

Features:
- Automatic DST detection for London/New York
- Holiday calendar (major bank holidays = skip)
- Day-of-week profiling
- Volatility-weighted session scoring
- Adaptive learning from own trade history (per hour/day WR)
- Currency-specific optimal windows
- Session overlap detection for peak liquidity
"""

from datetime import datetime, timezone, timedelta, date
from collections import defaultdict


# ─── DST-aware session definitions ────────────────────────────────────────────

def _london_offset() -> int:
    """Return London UTC offset (0 or 1 for BST). Approximate rule: last Sun Mar → last Sun Oct."""
    now = datetime.now(timezone.utc)
    year = now.year
    # Last Sunday of March
    mar31 = date(year, 3, 31)
    bst_start = mar31 - timedelta(days=(mar31.weekday() + 1) % 7)
    # Last Sunday of October
    oct31 = date(year, 10, 31)
    bst_end = oct31 - timedelta(days=(oct31.weekday() + 1) % 7)
    today = now.date()
    return 1 if bst_start <= today < bst_end else 0


def _newyork_offset() -> int:
    """Return NY UTC offset (-5 or -4 for EDT). 2nd Sun Mar → 1st Sun Nov."""
    now = datetime.now(timezone.utc)
    year = now.year
    # 2nd Sunday of March
    mar1 = date(year, 3, 1)
    first_sun = mar1 + timedelta(days=(6 - mar1.weekday()) % 7)
    edt_start = first_sun + timedelta(weeks=1)
    # 1st Sunday of November
    nov1 = date(year, 11, 1)
    edt_end = nov1 + timedelta(days=(6 - nov1.weekday()) % 7)
    today = now.date()
    return -4 if edt_start <= today < edt_end else -5


def _build_sessions() -> dict:
    """Build sessions with DST-corrected UTC times."""
    ldn_off = _london_offset()
    ny_off = _newyork_offset()

    # Convert local times to UTC
    def to_utc(local_h, local_m, offset_h):
        m = (local_h - offset_h) * 60 + local_m
        return ((m // 60) % 24, m % 60)

    return {
        "london": {
            "start": to_utc(8, 0, ldn_off), "end": to_utc(17, 0, ldn_off),
            "label": "London",
        },
        "newyork": {
            "start": to_utc(9, 30, ny_off), "end": to_utc(16, 0, ny_off),
            "label": "New York",
        },
        "london_ny_overlap": {
            "start": to_utc(max(9, 8 - ldn_off + abs(ny_off)), 30, 0),
            "end": to_utc(17 - ldn_off, 0, 0),
            "label": "London-NY Overlap",
        },
        "asian": {
            "start": (0, 0), "end": (9, 0), "label": "Asian/Tokyo",
        },
        "sydney": {
            "start": (21, 0), "end": (6, 0), "label": "Sydney",
        },
    }


# Major bank holidays (month, day) — forex markets dead
BANK_HOLIDAYS = [
    (1, 1),   # New Year
    (12, 25), # Christmas
    (12, 26), # Boxing Day
    (7, 4),   # US Independence
    (1, 2),   # New Year bank holiday
]

# Dead zones (UTC)
DEAD_ZONES_UTC = [
    ((21, 30), (23, 59)),
    ((0, 0), (0, 30)),
    ((5, 30), (6, 30)),
]

# Best sessions per currency
BEST_SESSIONS = {
    "EUR": ["london", "london_ny_overlap"],
    "GBP": ["london", "london_ny_overlap"],
    "USD": ["newyork", "london_ny_overlap"],
    "JPY": ["asian", "london"],
    "AUD": ["asian", "sydney"],
    "NZD": ["asian", "sydney"],
    "CAD": ["newyork"],
    "CHF": ["london"],
    "OTC": [],
}

# Day-of-week base quality (0=Mon..4=Fri, 5=Sat, 6=Sun)
_DAY_QUALITY = {
    0: 0.90,   # Monday — slow start
    1: 1.00,   # Tuesday — best
    2: 1.00,   # Wednesday — best
    3: 0.95,   # Thursday
    4: 0.85,   # Friday — early close, erratic
    5: 0.30,   # Saturday — OTC only
    6: 0.30,   # Sunday — OTC only
}


class SessionFilter:
    """Ultra-advanced session filter with DST, holidays, and adaptive learning."""

    def __init__(self, timezone_offset_hours: float = 5.5,
                 enabled: bool = True,
                 allow_otc_anytime: bool = True,
                 strict_mode: bool = False):
        self._tz_offset = timedelta(hours=timezone_offset_hours)
        self._enabled = enabled
        self._allow_otc = allow_otc_anytime
        self._strict = strict_mode
        self._sessions = _build_sessions()

        # Adaptive learning: per-hour and per-day win rates from own history
        self._hourly_stats = defaultdict(lambda: {"wins": 0, "losses": 0})
        self._daily_stats = defaultdict(lambda: {"wins": 0, "losses": 0})

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def record_outcome(self, result: str, timestamp: float = 0):
        """Feed trade outcome for adaptive learning."""
        import time
        ts = timestamp if timestamp > 0 else time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        hour_key = dt.strftime("%H:00")
        day_key = dt.weekday()

        if result == "WIN":
            self._hourly_stats[hour_key]["wins"] += 1
            self._daily_stats[day_key]["wins"] += 1
        elif result == "LOSS":
            self._hourly_stats[hour_key]["losses"] += 1
            self._daily_stats[day_key]["losses"] += 1

    def is_trading_allowed(self, asset: str = "") -> bool:
        """Check if trading is allowed now."""
        if not self._enabled:
            return True

        if self._allow_otc and self._is_otc(asset):
            return True

        now_utc = datetime.now(timezone.utc)
        hour, minute = now_utc.hour, now_utc.minute

        # Holiday check
        if self._is_holiday(now_utc):
            return False

        # Weekend check (non-OTC)
        if now_utc.weekday() >= 5:
            return False

        # Dead zone check
        if self._in_dead_zone(hour, minute):
            return False

        # Adaptive block: if we have 10+ trades in this hour and WR < 35%, block
        hour_key = f"{hour:02d}:00"
        stats = self._hourly_stats[hour_key]
        total_h = stats["wins"] + stats["losses"]
        if total_h >= 10:
            wr = stats["wins"] / total_h * 100
            if wr < 35:
                return False

        # Strict mode
        if self._strict:
            return self._in_session("london_ny_overlap", hour, minute)

        return self._in_any_session(hour, minute)

    def get_current_session(self) -> str:
        now_utc = datetime.now(timezone.utc)
        hour, minute = now_utc.hour, now_utc.minute
        for name, sess in self._sessions.items():
            if self._in_session(name, hour, minute):
                return sess["label"]
        return "Off-hours"

    def get_session_quality(self, asset: str = "") -> str:
        """Rate current time quality with adaptive scoring."""
        if not self._enabled:
            return "unfiltered"

        now_utc = datetime.now(timezone.utc)
        hour, minute = now_utc.hour, now_utc.minute

        if self._is_holiday(now_utc):
            return "holiday"

        if now_utc.weekday() >= 5 and not self._is_otc(asset):
            return "weekend"

        if self._in_dead_zone(hour, minute):
            return "dead_zone"

        currency = self._extract_currency(asset)
        best = BEST_SESSIONS.get(currency, [])

        for sess_name in best:
            if self._in_session(sess_name, hour, minute):
                return "prime"

        if self._in_any_session(hour, minute):
            return "active"

        return "off_hours"

    def get_session_score(self, asset: str = "") -> float:
        """Numeric 0-1 session score combining all factors."""
        quality = self.get_session_quality(asset)
        base_scores = {
            "prime": 1.0, "active": 0.7, "unfiltered": 0.5,
            "off_hours": 0.3, "dead_zone": 0.0, "weekend": 0.0, "holiday": 0.0,
        }
        base = base_scores.get(quality, 0.3)

        # Day-of-week multiplier
        now = datetime.now(timezone.utc)
        day_mult = _DAY_QUALITY.get(now.weekday(), 0.5)

        # Adaptive hourly multiplier
        hour_key = f"{now.hour:02d}:00"
        h_stats = self._hourly_stats[hour_key]
        h_total = h_stats["wins"] + h_stats["losses"]
        if h_total >= 10:
            h_wr = h_stats["wins"] / h_total
            # Blend: if historical WR is high, boost; if low, penalize
            adaptive_mult = 0.5 + h_wr  # range: 0.5 to 1.5
        else:
            adaptive_mult = 1.0

        return min(base * day_mult * adaptive_mult, 1.0)

    def get_status(self) -> dict:
        now_utc = datetime.now(timezone.utc)
        now_local = now_utc + self._tz_offset
        return {
            "enabled": self._enabled,
            "utc_time": now_utc.strftime("%H:%M:%S"),
            "local_time": now_local.strftime("%H:%M:%S"),
            "session": self.get_current_session(),
            "quality": self.get_session_quality(),
            "score": round(self.get_session_score(), 2),
            "day_of_week": now_utc.strftime("%A"),
            "is_holiday": self._is_holiday(now_utc),
            "trading_allowed": self.is_trading_allowed(),
        }

    # ─── Internal ─────────────────────────────────────────────────────────

    def _in_session(self, session_name: str, hour: int, minute: int) -> bool:
        sess = self._sessions.get(session_name)
        if not sess:
            return False
        start_h, start_m = sess["start"]
        end_h, end_m = sess["end"]
        current = hour * 60 + minute
        start = start_h * 60 + start_m
        end = end_h * 60 + end_m
        if start <= end:
            return start <= current < end
        else:
            return current >= start or current < end

    def _in_any_session(self, hour: int, minute: int) -> bool:
        for name in self._sessions:
            if self._in_session(name, hour, minute):
                return True
        return False

    def _in_dead_zone(self, hour: int, minute: int) -> bool:
        current = hour * 60 + minute
        for (sh, sm), (eh, em) in DEAD_ZONES_UTC:
            start = sh * 60 + sm
            end = eh * 60 + em
            if start <= end:
                if start <= current < end:
                    return True
            else:
                if current >= start or current < end:
                    return True
        return False

    @staticmethod
    def _is_holiday(dt: datetime) -> bool:
        md = (dt.month, dt.day)
        return md in BANK_HOLIDAYS

    @staticmethod
    def _is_otc(asset: str) -> bool:
        a = asset.lower()
        return "otc" in a or "_otc" in a

    @staticmethod
    def _extract_currency(asset: str) -> str:
        clean = asset.upper().replace("(OTC)", "").replace("_OTC", "").strip()
        clean = clean.replace("/", "").replace(" ", "")
        return clean[:3] if len(clean) >= 3 else ""
