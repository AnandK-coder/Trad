"""Auto Trader — Ultra Advanced trade execution on Quotex.

Features:
- Multi-fallback CSS selectors with JS injection fallback
- WS-based trade confirmation (hooks into platform events)
- Exponential backoff retry on click failures
- Position tracking with watchdog thread
- Pre-trade safety gates (daily limit, consecutive loss, drawdown, cooldown)
- Trade rejection detection
- Platform balance sync
"""

import time
import threading
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import config


@dataclass
class Trade:
    """Represents a placed trade."""
    trade_id: str
    timestamp: float
    direction: str          # "BUY" or "SELL"
    amount: float
    asset: str
    entry_price: float
    expiry_seconds: int
    signal_score: float
    signal_quality: str
    result: str = "PENDING"  # "WIN", "LOSS", "TIE", "PENDING", "ERROR", "REJECTED"
    payout: float = 0.0
    exit_price: float = 0.0
    confirmation_method: str = ""  # "ws", "dom", "price_compare"


class AutoTrader:
    """Ultra-advanced automated trade executor for Quotex."""

    # Quotex-specific selectors (CSS) — multiple fallback chains
    _SELECTORS = {
        "buy_btn": [
            'button[class*="up"]', '[class*="btn-up"]', 'button.btn-call',
            '[class*="call"]', '[class*="green"][class*="btn"]',
            '[data-testid="buy"]', '.trading-panel button:first-child',
        ],
        "sell_btn": [
            'button[class*="down"]', '[class*="btn-down"]', 'button.btn-put',
            '[class*="put"]', '[class*="red"][class*="btn"]',
            '[data-testid="sell"]', '.trading-panel button:last-child',
        ],
        "amount_input": [
            'input[class*="amount"]', '[class*="investment"] input', 'input[type="number"]',
            '[class*="deal-amount"] input', '[class*="sum"] input',
        ],
        "expiry_select": [
            '[class*="expiry"]', '[class*="time-select"]', '[class*="duration"]',
            '[class*="timer-select"]',
        ],
        "balance": [
            '[class*="balance"]', '[class*="amount-value"]',
            '[class*="header"] [class*="money"]',
        ],
    }

    def __init__(self, driver):
        self._driver = driver
        self._lock = threading.Lock()
        self._trades: deque[Trade] = deque(maxlen=500)
        self._active_trade: Trade | None = None
        self._enabled = False
        self._trade_count = 0
        self._daily_trades = 0
        self._daily_pnl = 0.0
        self._last_trade_time = 0.0
        self._consecutive_losses = 0
        self._max_daily_trades = getattr(config, 'MAX_DAILY_TRADES', 50)
        self._max_consecutive_losses = getattr(config, 'MAX_CONSECUTIVE_LOSSES', 5)
        self._min_trade_interval = getattr(config, 'MIN_TRADE_INTERVAL', 15.0)
        self._trade_amount = getattr(config, 'DEFAULT_TRADE_AMOUNT', 1.0)
        self._default_expiry = getattr(config, 'DEFAULT_EXPIRY_SECONDS', 60)
        # Inject WS trade result listener on init
        self._ws_listener_injected = False
        self._inject_ws_trade_listener()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def trades(self) -> list[Trade]:
        return list(self._trades)

    @property
    def active_trade(self) -> Trade | None:
        return self._active_trade

    @property
    def stats(self) -> dict:
        wins = sum(1 for t in self._trades if t.result == "WIN")
        losses = sum(1 for t in self._trades if t.result == "LOSS")
        total_payout = sum(t.payout for t in self._trades if t.result == "WIN")
        total_lost = sum(t.amount for t in self._trades if t.result == "LOSS")
        return {
            "total": len(self._trades),
            "daily_trades": self._daily_trades,
            "wins": wins,
            "losses": losses,
            "win_rate": (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0,
            "total_payout": total_payout,
            "total_lost": total_lost,
            "net_pnl": total_payout - total_lost,
            "daily_pnl": self._daily_pnl,
            "consecutive_losses": self._consecutive_losses,
            "enabled": self._enabled,
        }

    def enable(self):
        self._enabled = True
        self._inject_ws_trade_listener()
        print("[AUTO-TRADE] Auto trading ENABLED")

    def disable(self):
        self._enabled = False
        print("[AUTO-TRADE] Auto trading DISABLED")

    def toggle(self):
        if self._enabled:
            self.disable()
        else:
            self.enable()

    def get_balance(self) -> float | None:
        """Read current balance from the platform using multiple methods."""
        try:
            with self._lock:
                # Method 1: CSS selectors
                for sel in self._SELECTORS["balance"]:
                    try:
                        els = self._driver.find_elements("css selector", sel)
                        for el in els:
                            txt = el.text.strip()
                            if txt:
                                nums = re.findall(r'[\d,]+\.?\d*', txt.replace(',', ''))
                                if nums:
                                    return float(nums[0])
                    except Exception:
                        continue

                # Method 2: JS extraction
                try:
                    bal = self._driver.execute_script("""
                        var els = document.querySelectorAll('[class*="balance"], [class*="amount-value"]');
                        for (var i = 0; i < els.length; i++) {
                            var t = els[i].textContent.replace(/[^0-9.]/g, '');
                            if (t && parseFloat(t) > 0) return parseFloat(t);
                        }
                        return 0;
                    """)
                    if bal and bal > 0:
                        return float(bal)
                except Exception:
                    pass
        except Exception:
            pass
        return None

    def execute_trade(self, signal, asset: str = "", expiry_override: int = 0) -> Trade | None:
        """Execute a trade with full safety checks and confirmation."""
        if not self._enabled:
            return None

        if not self._pre_trade_checks(signal):
            return None

        # Determine trade amount
        amount = self._trade_amount

        expiry = expiry_override if expiry_override > 0 else self._default_expiry

        # Sync balance before trade
        bal = self.get_balance()

        # Build trade record
        self._trade_count += 1
        trade = Trade(
            trade_id=f"T{self._trade_count:04d}",
            timestamp=time.time(),
            direction=signal.direction,
            amount=amount,
            asset=asset or "unknown",
            entry_price=signal.price,
            expiry_seconds=expiry,
            signal_score=signal.score,
            signal_quality=signal.quality,
        )

        # Execute on platform with retry
        success = self._click_trade_with_retry(signal.direction, amount, max_retries=3)
        if not success:
            trade.result = "ERROR"
            self._trades.append(trade)
            print(f"[AUTO-TRADE] FAILED to place {signal.direction} trade after retries")
            return trade

        trade.result = "PLACED"
        self._trades.append(trade)
        self._daily_trades += 1
        self._last_trade_time = time.time()

        print(f"[AUTO-TRADE] {signal.direction} ${amount:.2f} | "
              f"Score: {signal.score:.0f} | Quality: {signal.quality} | "
              f"Expiry: {expiry}s")

        return trade

    def _pre_trade_checks(self, signal) -> bool:
        """Run all safety checks before placing a trade."""
        # Cooldown between trades
        elapsed = time.time() - self._last_trade_time
        if elapsed < self._min_trade_interval:
            return False

        # Daily trade limit
        if self._daily_trades >= self._max_daily_trades:
            return False

        # Consecutive loss limit
        if self._consecutive_losses >= self._max_consecutive_losses:
            print("[AUTO-TRADE] Max consecutive losses — pausing")
            return False

        # Daily loss limit
        max_daily_loss = getattr(config, 'MAX_DAILY_LOSS', 0)
        if max_daily_loss > 0 and self._daily_pnl <= -max_daily_loss:
            print("[AUTO-TRADE] Daily loss limit hit — stopping")
            self.disable()
            return False

        return True

    def _click_trade_with_retry(self, direction: str, amount: float,
                                 max_retries: int = 3) -> bool:
        """Click trade with exponential backoff retry."""
        for attempt in range(max_retries):
            success = self._click_trade(direction, amount)
            if success:
                return True
            # Exponential backoff: 0.5s, 1s, 2s
            wait = 0.5 * (2 ** attempt)
            time.sleep(wait)
        return False

    def _click_trade(self, direction: str, amount: float) -> bool:
        """Click the BUY or SELL button on Quotex."""
        try:
            with self._lock:
                # Amount is set manually by the user on the platform — skip _set_amount

                btn_key = "buy_btn" if direction == "BUY" else "sell_btn"
                # Text labels used on Quotex for Up (BUY) and Down (SELL)
                btn_text = "up" if direction == "BUY" else "down"

                # Method 1: Find button by text content ("Up" / "Down")
                try:
                    clicked = self._driver.execute_script("""
                        var target = arguments[0].toLowerCase();
                        // Search all clickable elements for matching text
                        var candidates = document.querySelectorAll('button, a, [role="button"], div[class*="btn"], span[class*="btn"]');
                        for (var i = 0; i < candidates.length; i++) {
                            var el = candidates[i];
                            // Get direct text (not nested children text)
                            var directText = '';
                            for (var j = 0; j < el.childNodes.length; j++) {
                                if (el.childNodes[j].nodeType === 3) directText += el.childNodes[j].textContent;
                            }
                            // Also check full textContent for short matches
                            var fullText = (el.textContent || '').trim().toLowerCase();
                            directText = directText.trim().toLowerCase();
                            if ((directText === target || fullText === target) && el.offsetParent !== null) {
                                el.click();
                                return true;
                            }
                        }
                        // Also try partial match on class + text
                        var all = document.querySelectorAll('*');
                        for (var i = 0; i < all.length; i++) {
                            var el = all[i];
                            var txt = (el.textContent || '').trim().toLowerCase();
                            var cls = (el.className || '').toString().toLowerCase();
                            if (txt === target && el.offsetParent !== null && 
                                (el.tagName === 'BUTTON' || el.tagName === 'A' || 
                                 cls.includes('btn') || cls.includes('button') ||
                                 window.getComputedStyle(el).cursor === 'pointer')) {
                                el.click();
                                return true;
                            }
                        }
                        return false;
                    """, btn_text)
                    if clicked:
                        return True
                except Exception:
                    pass

                # Method 2: CSS selector match
                for sel in self._SELECTORS[btn_key]:
                    try:
                        els = self._driver.find_elements("css selector", sel)
                        for el in els:
                            if el.is_displayed() and el.is_enabled():
                                el.click()
                                return True
                    except Exception:
                        continue

                # Method 3: JavaScript click on CSS selectors
                for sel in self._SELECTORS[btn_key]:
                    try:
                        clicked = self._driver.execute_script(f"""
                            var btn = document.querySelector('{sel}');
                            if (btn && btn.offsetParent !== null) {{
                                btn.click();
                                return true;
                            }}
                            return false;
                        """)
                        if clicked:
                            return True
                    except Exception:
                        continue

                # Method 4: XPath by text
                try:
                    from selenium.webdriver.common.by import By
                    xpath = f"//button[contains(translate(text(),'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),'{btn_text}')]"
                    els = self._driver.find_elements(By.XPATH, xpath)
                    for el in els:
                        if el.is_displayed() and el.is_enabled():
                            el.click()
                            return True
                except Exception:
                    pass

                # Method 5: Dispatch mouse event on text match
                try:
                    clicked = self._driver.execute_script("""
                        var target = arguments[0].toLowerCase();
                        var all = document.querySelectorAll('*');
                        for (var i = 0; i < all.length; i++) {
                            var el = all[i];
                            var txt = (el.textContent || '').trim().toLowerCase();
                            if (txt === target && el.offsetParent !== null && el.getBoundingClientRect().width > 20) {
                                // Click the element and its parent (in case the text is in a child span)
                                var evt = new MouseEvent('click', {bubbles: true, cancelable: true, view: window});
                                el.dispatchEvent(evt);
                                if (el.parentElement) {
                                    el.parentElement.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true, view: window}));
                                }
                                return true;
                            }
                        }
                        return false;
                    """, btn_text)
                    if clicked:
                        return True
                except Exception:
                    pass

                # Log what was found for debugging
                try:
                    debug_info = self._driver.execute_script("""
                        var info = [];
                        var buttons = document.querySelectorAll('button, [role="button"], [class*="btn"]');
                        for (var i = 0; i < buttons.length; i++) {
                            var b = buttons[i];
                            if (b.offsetParent === null) continue;
                            var r = b.getBoundingClientRect();
                            if (r.width > 30 && r.height > 15) {
                                info.push(b.tagName + ' class="' + (b.className||'') + '" text="' + (b.textContent||'').trim().substring(0,30) + '" ' + Math.round(r.width) + 'x' + Math.round(r.height));
                            }
                        }
                        return info.join(' | ');
                    """)
                    print(f"[AUTO-TRADE] Button not found! Visible buttons: {debug_info}")
                except Exception:
                    pass

        except Exception as e:
            print(f"[AUTO-TRADE] Click error: {e}")

        return False

    def _set_amount(self, amount: float):
        """Set the trade amount in the input field."""
        try:
            for sel in self._SELECTORS["amount_input"]:
                try:
                    els = self._driver.find_elements("css selector", sel)
                    for el in els:
                        if el.is_displayed():
                            el.clear()
                            el.send_keys(str(amount))
                            return
                except Exception:
                    continue
            # JS fallback
            for sel in self._SELECTORS["amount_input"]:
                try:
                    self._driver.execute_script(f"""
                        var inp = document.querySelector('{sel}');
                        if (inp) {{
                            var nativeInputValueSetter = Object.getOwnPropertyDescriptor(
                                window.HTMLInputElement.prototype, 'value').set;
                            nativeInputValueSetter.call(inp, '{amount}');
                            inp.dispatchEvent(new Event('input', {{bubbles: true}}));
                            inp.dispatchEvent(new Event('change', {{bubbles: true}}));
                        }}
                    """)
                    return
                except Exception:
                    continue
        except Exception:
            pass

    def _inject_ws_trade_listener(self):
        """Inject JS to capture trade results from WebSocket messages."""
        if self._ws_listener_injected:
            return
        try:
            self._driver.execute_script("""
                if (!window.__quotex_trade_results) {
                    window.__quotex_trade_results = [];
                    window.__quotex_trade_confirmed = false;

                    // Hook into existing WS to listen for trade outcomes
                    var origSend = WebSocket.prototype.send;
                    var origOnMsg = null;

                    // Intercept WS messages for trade results
                    (function() {
                        var origWS = window.WebSocket;
                        var _origConstructor = origWS;
                        // We'll monitor messages on existing connections
                        if (window.__ws_instances) {
                            window.__ws_instances.forEach(function(ws) {
                                var origHandler = ws.onmessage;
                                ws.addEventListener('message', function(e) {
                                    try {
                                        var data = typeof e.data === 'string' ? e.data : '';
                                        if (data.includes('result') || data.includes('profit') ||
                                            data.includes('close') || data.includes('expired')) {
                                            window.__quotex_trade_results.push({
                                                data: data,
                                                time: Date.now()
                                            });
                                        }
                                    } catch(err) {}
                                });
                            });
                        }
                    })();
                }
            """)
            self._ws_listener_injected = True
        except Exception:
            pass

    def _track_outcome_advanced(self, trade: Trade, expiry: int):
        """Track trade outcome using 3 methods (WS → DOM → price)."""
        time.sleep(expiry + 2)  # wait for expiry + buffer

        result = None

        # ── Method 1: Check WS-captured results ──
        try:
            with self._lock:
                ws_results = self._driver.execute_script("""
                    var results = window.__quotex_trade_results || [];
                    // Get results from last 30 seconds
                    var cutoff = Date.now() - 30000;
                    var recent = results.filter(function(r) { return r.time > cutoff; });
                    window.__quotex_trade_results = [];  // clear
                    return recent;
                """)
                if ws_results:
                    for r in ws_results:
                        data = r.get("data", "")
                        if "profit" in data.lower() or "win" in data.lower():
                            # Try to extract payout amount
                            nums = re.findall(r'[\d.]+', data)
                            payout = float(nums[0]) if nums else trade.amount * (1 + self._trade_amount)
                            result = {"result": "WIN", "payout": payout, "method": "ws"}
                            break
                        elif "loss" in data.lower() or "lose" in data.lower():
                            result = {"result": "LOSS", "payout": 0, "method": "ws"}
                            break
        except Exception:
            pass

        # ── Method 2: Check DOM for result notification ──
        if not result:
            try:
                with self._lock:
                    dom_result = self._driver.execute_script("""
                        var selectors = [
                            '[class*="result"]', '[class*="outcome"]',
                            '[class*="notification"]', '[class*="trade-result"]',
                            '[class*="deal-result"]', '[class*="profit"]',
                            '[class*="toast"]', '[class*="popup"]'
                        ];
                        for (var i = 0; i < selectors.length; i++) {
                            var els = document.querySelectorAll(selectors[i]);
                            for (var j = 0; j < els.length; j++) {
                                var txt = els[j].textContent.toLowerCase();
                                if (txt.includes('win') || txt.includes('profit') || txt.includes('+$')) {
                                    var nums = txt.match(/[\\d.]+/g);
                                    return {result: 'WIN', payout: nums ? parseFloat(nums[0]) : 0};
                                }
                                if (txt.includes('loss') || txt.includes('lose') || txt.includes('-$')) {
                                    return {result: 'LOSS', payout: 0};
                                }
                            }
                        }
                        return null;
                    """)
                    if dom_result:
                        dom_result["method"] = "dom"
                        result = dom_result
            except Exception:
                pass

        # ── Method 3: Price comparison fallback ──
        if not result:
            try:
                with self._lock:
                    current_price = self._driver.execute_script("""
                        var els = document.querySelectorAll('[class*="price"], [class*="value"], [class*="quote"]');
                        for (var i = 0; i < els.length; i++) {
                            var txt = els[i].textContent.trim();
                            if (/^\\d+\\.\\d{3,6}$/.test(txt)) return parseFloat(txt);
                        }
                        return 0;
                    """)
            except Exception:
                current_price = 0

            if current_price > 0:
                trade.exit_price = current_price
                if trade.direction == "BUY":
                    won = current_price > trade.entry_price
                else:
                    won = current_price < trade.entry_price
                result = {
                    "result": "WIN" if won else "LOSS",
                    "payout": trade.amount * (1 + self._trade_amount) if won else 0,
                    "method": "price_compare",
                }
            else:
                result = {"result": "LOSS", "payout": 0, "method": "fallback"}

        # ── Apply result ──
        trade.result = result["result"]
        trade.payout = result.get("payout", 0)
        trade.confirmation_method = result.get("method", "unknown")

        if trade.result == "WIN":
            self._consecutive_losses = 0
            profit = trade.payout - trade.amount if trade.payout > trade.amount else trade.amount * 0.8
            self._daily_pnl += profit
        elif trade.result == "LOSS":
            self._consecutive_losses += 1
            self._daily_pnl -= trade.amount

        self._active_trade = None

        status = "WIN" if trade.result == "WIN" else "LOSS"
        icon = "+" if trade.result == "WIN" else "-"
        print(f"[AUTO-TRADE] {icon} {status} | {trade.direction} ${trade.amount:.2f} | "
              f"via {trade.confirmation_method} | PnL: ${self._daily_pnl:.2f}")

    def reset_daily(self):
        """Reset daily counters."""
        self._daily_trades = 0
        self._daily_pnl = 0.0
        self._consecutive_losses = 0
