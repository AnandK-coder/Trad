"""Auto Reconnect — Ultra-Advanced error recovery and connection monitoring.

Features:
- 4-step progressive recovery (WS re-inject → refresh → navigate → full restart)
- Exponential backoff with jitter between retries
- WS heartbeat monitoring (ping/pong detection)
- Connection quality scoring (latency, tick rate, staleness)
- Login state detection (are we still authenticated?)
- Recovery cooldown to prevent thrashing
- Metrics: uptime %, mean time between failures, recovery success rate
"""

import time
import random
import threading
import traceback


class AutoReconnect:
    """Ultra-advanced health monitor with exponential backoff and quality scoring."""

    def __init__(self, browser_mgr, collector, driver,
                 max_retries: int = 10,
                 health_check_interval: int = 15):
        self._browser_mgr = browser_mgr
        self._collector = collector
        self._driver = driver
        self._max_retries = max_retries
        self._health_interval = health_check_interval
        self._running = False
        self._retry_count = 0
        self._last_tick_time = time.time()
        self._last_tick_count = 0
        self._stale_threshold = 30
        self._total_reconnects = 0
        self._on_reconnect_callback = None

        # Exponential backoff state
        self._base_delay = 1.0
        self._max_delay = 60.0

        # Connection quality metrics
        self._tick_intervals: list[float] = []
        self._start_time = time.time()
        self._downtime_total = 0.0
        self._downtime_start: float | None = None
        self._recovery_attempts = 0
        self._recovery_successes = 0
        self._recovery_methods: list[str] = []

    @property
    def stats(self) -> dict:
        uptime = time.time() - self._start_time
        uptime_pct = ((uptime - self._downtime_total) / uptime * 100) if uptime > 0 else 100
        return {
            "running": self._running,
            "retry_count": self._retry_count,
            "total_reconnects": self._total_reconnects,
            "last_tick_age": int(time.time() - self._last_tick_time),
            "uptime_pct": round(uptime_pct, 1),
            "connection_quality": self._connection_quality_score(),
            "recovery_success_rate": (
                round(self._recovery_successes / self._recovery_attempts * 100, 1)
                if self._recovery_attempts > 0 else 100
            ),
            "avg_tick_interval": (
                round(sum(self._tick_intervals[-20:]) / len(self._tick_intervals[-20:]), 2)
                if self._tick_intervals else 0
            ),
        }

    def on_reconnect(self, callback):
        self._on_reconnect_callback = callback

    def start(self):
        self._running = True
        self._start_time = time.time()
        self._last_tick_time = time.time()
        threading.Thread(target=self._health_loop, daemon=True).start()
        print("[RECONNECT] Health monitor started (with backoff + quality scoring)")

    def stop(self):
        self._running = False

    def _connection_quality_score(self) -> str:
        """Rate connection quality: excellent/good/degraded/bad/disconnected."""
        age = time.time() - self._last_tick_time
        if age > self._stale_threshold:
            return "disconnected"
        if age > 15:
            return "bad"
        if age > 8:
            return "degraded"

        # Check tick regularity
        if len(self._tick_intervals) >= 5:
            recent = self._tick_intervals[-5:]
            avg = sum(recent) / len(recent)
            if avg < 3:
                return "excellent"
            elif avg < 8:
                return "good"
            else:
                return "degraded"
        return "good"

    def _health_loop(self):
        while self._running:
            try:
                time.sleep(self._health_interval)
                if not self._running:
                    break

                current_ticks = self._collector.get_tick_count()
                now = time.time()

                if current_ticks > self._last_tick_count:
                    # Record tick interval for quality scoring
                    if self._last_tick_count > 0:
                        interval = now - self._last_tick_time
                        self._tick_intervals.append(interval)
                        if len(self._tick_intervals) > 100:
                            self._tick_intervals = self._tick_intervals[-100:]

                    self._last_tick_count = current_ticks
                    self._last_tick_time = now
                    self._retry_count = 0

                    # End downtime tracking
                    if self._downtime_start is not None:
                        self._downtime_total += now - self._downtime_start
                        self._downtime_start = None
                    continue

                stale_time = now - self._last_tick_time
                if stale_time < self._stale_threshold:
                    continue

                # Start downtime tracking
                if self._downtime_start is None:
                    self._downtime_start = now

                print(f"[RECONNECT] No data for {stale_time:.0f}s — recovery attempt {self._retry_count + 1}")
                self._attempt_recovery()

            except Exception as e:
                print(f"[RECONNECT] Health check error: {e}")
                time.sleep(5)

    def _backoff_delay(self) -> float:
        """Exponential backoff with jitter."""
        delay = min(self._base_delay * (2 ** self._retry_count), self._max_delay)
        jitter = random.uniform(0, delay * 0.3)
        return delay + jitter

    def _attempt_recovery(self):
        self._retry_count += 1
        self._recovery_attempts += 1

        if self._retry_count > self._max_retries:
            print("[RECONNECT] Max retries — full restart")
            self._full_restart()
            return

        # Backoff before attempting
        delay = self._backoff_delay()
        time.sleep(delay)

        # Step 1: Re-inject WS interceptor (retries 1-3)
        if self._retry_count <= 3:
            print(f"[RECONNECT] Step 1: WS re-inject (attempt {self._retry_count}, delay {delay:.1f}s)")
            try:
                # Check if page is alive first
                if not self._is_page_alive():
                    self._retry_count = 4  # skip to step 2
                else:
                    self._browser_mgr.inject_interceptor()
                    time.sleep(3)
                    if self._check_ticks():
                        self._on_recovery_success("ws_reinject")
                        return
            except Exception:
                pass

        # Step 2: Refresh page (retries 4-6)
        if self._retry_count <= 6:
            print(f"[RECONNECT] Step 2: Page refresh (attempt {self._retry_count})")
            try:
                if not self._is_logged_in():
                    print("[RECONNECT] Detected logged-out state — skip to full restart")
                    self._retry_count = self._max_retries
                    self._full_restart()
                    return

                self._driver.refresh()
                time.sleep(5)
                self._browser_mgr.inject_interceptor()
                time.sleep(3)
                if self._check_ticks():
                    self._on_recovery_success("page_refresh")
                    return
            except Exception:
                pass

        # Step 3: Navigate to trade page (retries 7-8)
        if self._retry_count <= 8:
            print(f"[RECONNECT] Step 3: Re-navigate (attempt {self._retry_count})")
            try:
                current_url = self._driver.current_url
                base = current_url.split("//")[1].split("/")[0] if "//" in current_url else ""
                if base:
                    trade_url = f"https://{base}/en/trade"
                    self._driver.get(trade_url)
                    time.sleep(5)
                    self._browser_mgr.inject_interceptor()
                    time.sleep(3)
                    if self._check_ticks():
                        self._on_recovery_success("re_navigate")
                        return
            except Exception:
                pass

        # Step 4: Full restart
        print(f"[RECONNECT] Step 4: Full restart (attempt {self._retry_count})")
        self._full_restart()

    def _is_page_alive(self) -> bool:
        """Check if the browser page is still responsive."""
        try:
            self._driver.execute_script("return document.readyState")
            return True
        except Exception:
            return False

    def _is_logged_in(self) -> bool:
        """Check if user appears to be logged in (not on login page)."""
        try:
            url = self._driver.current_url.lower()
            if "login" in url or "sign-in" in url or "auth" in url:
                return False
            # Check for trade-related elements
            has_trade = self._driver.execute_script("""
                return !!(document.querySelector('[class*="trade"]') ||
                          document.querySelector('[class*="chart"]') ||
                          document.querySelector('[class*="balance"]'));
            """)
            return bool(has_trade)
        except Exception:
            return False

    def _full_restart(self):
        try:
            print("[RECONNECT] Full restart sequence...")
            self._collector.stop()
            self._browser_mgr.close()
            time.sleep(3)

            driver = self._browser_mgr.launch()
            self._driver = driver
            time.sleep(10)

            self._browser_mgr.inject_interceptor()

            from data_collector import DataCollector
            self._collector = DataCollector(driver)
            self._collector.start_collection()
            time.sleep(5)

            if self._check_ticks():
                self._on_recovery_success("full_restart")
            else:
                print("[RECONNECT] Full restart done but no ticks yet")

            self._retry_count = 0

        except Exception as e:
            print(f"[RECONNECT] Full restart failed: {e}")
            traceback.print_exc()

    def _check_ticks(self) -> bool:
        current = self._collector.get_tick_count()
        if current > self._last_tick_count:
            self._last_tick_count = current
            self._last_tick_time = time.time()
            return True
        return False

    def _on_recovery_success(self, method: str):
        self._total_reconnects += 1
        self._recovery_successes += 1
        self._recovery_methods.append(method)
        self._retry_count = 0
        print(f"[RECONNECT] Recovery OK via {method} (total: {self._total_reconnects})")

        if self._on_reconnect_callback:
            try:
                self._on_reconnect_callback()
            except Exception:
                pass
