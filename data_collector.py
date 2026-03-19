"""Data collector — extracts price data from Quotex via Selenium.

Uses two parallel methods:
1. Intercepted WebSocket messages (via monkey-patched WebSocket)
2. DOM polling via JavaScript execution

Includes a diagnostic dump when no data is found after 15 seconds.
"""

import json
import re
import time
import threading
from collections import deque
import config


class PriceTick:
    """Represents a single price tick."""
    __slots__ = ("timestamp", "price", "asset")

    def __init__(self, timestamp: float, price: float, asset: str = ""):
        self.timestamp = timestamp
        self.price = price
        self.asset = asset


class DataCollector:
    """Collects real-time price data from the Quotex platform via Selenium."""

    def __init__(self, driver):
        self._driver = driver
        self._ticks: deque[PriceTick] = deque(maxlen=50000)
        self._collecting = False
        self._current_asset = ""
        self._current_timeframe = ""  # platform-selected timeframe
        self._callbacks: list = []
        self._last_price = 0.0
        self._last_ws_price = 0.0       # last price from WebSocket (trusted)
        self._last_ws_price_time = 0.0  # timestamp of last WS price
        self._ws_debug_shown = False
        self._dom_debug_shown = False
        self._ws_tick_count = 0
        self._dom_tick_count = 0
        self._start_time = 0.0
        self._diag_done = False
        self._lock = threading.Lock()  # serialize driver access

    @property
    def ticks(self):
        return self._ticks

    @property
    def current_asset(self):
        return self._current_asset

    @property
    def current_timeframe(self) -> str:
        """Return the timeframe selected on the platform."""
        return self._current_timeframe

    @property
    def latest_price(self) -> float:
        """Return the most recent price from WebSocket only."""
        return self._last_ws_price

    def on_tick(self, callback):
        self._callbacks.append(callback)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_collection(self):
        """Start collecting price data in background threads."""
        self._collecting = True
        self._start_time = time.time()

        # Force-inject the WS interceptor into the CURRENT page context
        self._inject_ws_interceptor()

        # Thread 1: poll intercepted WebSocket messages
        threading.Thread(target=self._poll_ws_messages, daemon=True).start()

        # Thread 2: DOM-based price extraction
        threading.Thread(target=self._poll_dom, daemon=True).start()

        # Thread 3: diagnostic dump if no data after 15s
        threading.Thread(target=self._diagnostic_watcher, daemon=True).start()

        print("[*] Data collection started (WS interceptor + DOM polling).")

    def _inject_ws_interceptor(self):
        """Inject the WS interceptor into the current page."""
        try:
            with self._lock:
                self._driver.execute_script(r"""
(function() {
    window.__ws_messages = window.__ws_messages || [];
    window.__ws_last_read = window.__ws_last_read || 0;
    window.__ws_sockets = window.__ws_sockets || [];

    if (window.__ws_hooked) return;
    window.__ws_hooked = true;

    var _OrigWS = window.WebSocket;

    function _hookSocket(ws, url) {
        window.__ws_sockets.push(ws);
        ws.addEventListener('message', function(evt) {
            try {
                var d = evt.data;
                var entry = {t: Date.now(), u: url || ''};
                if (typeof d === 'string') {
                    entry.d = d;
                } else if (d instanceof Blob) {
                    var reader = new FileReader();
                    reader.onload = function() {
                        window.__ws_messages.push({t: Date.now(), d: reader.result, u: url || '', bin: true});
                    };
                    reader.readAsText(d);
                    return;
                } else if (d instanceof ArrayBuffer) {
                    try { entry.d = new TextDecoder().decode(d); entry.bin = true; }
                    catch(e) { return; }
                } else { return; }
                window.__ws_messages.push(entry);
                if (window.__ws_messages.length > 5000) {
                    window.__ws_messages = window.__ws_messages.slice(-2500);
                    window.__ws_last_read = Math.max(0, window.__ws_last_read - 2500);
                }
            } catch(e) {}
        });
    }

    function PatchedWS(url, protocols) {
        var ws = protocols ? new _OrigWS(url, protocols) : new _OrigWS(url);
        _hookSocket(ws, url);
        return ws;
    }
    PatchedWS.prototype = _OrigWS.prototype;
    PatchedWS.CONNECTING = _OrigWS.CONNECTING;
    PatchedWS.OPEN       = _OrigWS.OPEN;
    PatchedWS.CLOSING    = _OrigWS.CLOSING;
    PatchedWS.CLOSED     = _OrigWS.CLOSED;
    Object.defineProperty(PatchedWS, 'name', {value: 'WebSocket'});
    window.WebSocket = PatchedWS;
    window.__ws_hookSocket = _hookSocket;
})();
                """)
                print("[+] WS interceptor injected into current page.")
        except Exception as e:
            print(f"[!] WS inject error: {e}")

    # ------------------------------------------------------------------
    # Diagnostic: if no data after 15s, dump page state
    # ------------------------------------------------------------------

    def _diagnostic_watcher(self):
        """If no ticks after 15 seconds, run a diagnostic dump."""
        time.sleep(15)
        if self._collecting and len(self._ticks) == 0 and not self._diag_done:
            self._diag_done = True
            print("\n" + "=" * 60)
            print("  DIAGNOSTIC: No data captured after 15 seconds")
            print("=" * 60)
            try:
                with self._lock:
                    diag = self._driver.execute_script(r"""
                        var result = {};

                        // 1) Page info
                        result.url = window.location.href;
                        result.title = document.title;

                        // 2) WS interceptor status
                        result.wsHooked = !!window.__ws_hooked;
                        result.wsMessageCount = window.__ws_messages ? window.__ws_messages.length : 0;
                        result.wsSamples = [];
                        if (window.__ws_messages && window.__ws_messages.length > 0) {
                            var last5 = window.__ws_messages.slice(-5);
                            for (var i = 0; i < last5.length; i++) {
                                result.wsSamples.push({
                                    d: (last5[i].d || '').substring(0, 200),
                                    u: last5[i].u || '',
                                    bin: !!last5[i].bin
                                });
                            }
                        }

                        // 3) All elements with price-like text
                        result.priceElements = [];
                        var all = document.querySelectorAll('span, div, p, td, svg text, tspan');
                        for (var j = 0; j < all.length && j < 5000; j++) {
                            var el = all[j];
                            if (el.children.length > 3) continue;
                            var txt = (el.innerText || el.textContent || '').trim();
                            if (!txt || txt.length > 20 || txt.length < 2) continue;
                            // Match any number with decimals
                            if (/^\d+\.\d+$/.test(txt) || /^\d{1,3}(,\d{3})*\.\d+$/.test(txt)) {
                                var cls = el.className || '';
                                if (typeof cls !== 'string') cls = '';
                                result.priceElements.push({
                                    tag: el.tagName,
                                    cls: cls.substring(0, 100),
                                    id: (el.id || '').substring(0, 50),
                                    txt: txt,
                                    parent: (el.parentElement && el.parentElement.className) ?
                                        el.parentElement.className.toString().substring(0, 80) : ''
                                });
                            }
                            if (result.priceElements.length >= 20) break;
                        }

                        // 4) Canvas/SVG elements (chart rendering)
                        result.canvasCount = document.querySelectorAll('canvas').length;
                        result.svgCount = document.querySelectorAll('svg').length;

                        // 5) Iframes
                        result.iframeCount = document.querySelectorAll('iframe').length;
                        result.iframeSrcs = [];
                        var iframes = document.querySelectorAll('iframe');
                        for (var k = 0; k < iframes.length && k < 5; k++) {
                            result.iframeSrcs.push(iframes[k].src || '(no src)');
                        }

                        return result;
                    """)

                print(f"  URL: {diag.get('url', '?')}")
                print(f"  Title: {diag.get('title', '?')}")
                print(f"  WS Hooked: {diag.get('wsHooked', '?')}")
                print(f"  WS Messages captured: {diag.get('wsMessageCount', 0)}")

                samples = diag.get('wsSamples', [])
                if samples:
                    print(f"  WS Samples (last {len(samples)}):")
                    for s in samples:
                        print(f"    [{s.get('u','')}] bin={s.get('bin',False)}: {s.get('d','')[:150]}")
                else:
                    print("  WS: No messages captured at all!")

                price_els = diag.get('priceElements', [])
                if price_els:
                    print(f"  Price-like elements found ({len(price_els)}):")
                    for p in price_els[:10]:
                        print(f"    <{p['tag']} class=\"{p['cls']}\" id=\"{p['id']}\"> {p['txt']} (parent: {p['parent']})")
                else:
                    print("  No price-like text elements found in DOM!")

                print(f"  Canvas elements: {diag.get('canvasCount', 0)}")
                print(f"  SVG elements: {diag.get('svgCount', 0)}")
                print(f"  Iframes: {diag.get('iframeCount', 0)}")
                for src in diag.get('iframeSrcs', []):
                    print(f"    iframe src: {src}")

                print("=" * 60)
                print("  Share this output to help fix data capture.")
                print("=" * 60 + "\n")

            except Exception as e:
                print(f"  Diagnostic error: {e}")

    # ------------------------------------------------------------------
    # WebSocket message polling
    # ------------------------------------------------------------------

    def _poll_ws_messages(self):
        """Read intercepted WebSocket messages from the browser."""
        while self._collecting:
            try:
                with self._lock:
                    batch = self._driver.execute_script("""
                        if (!window.__ws_messages) return {msgs: [], total: 0, hooked: false};
                        var cursor = window.__ws_last_read || 0;
                        var msgs = window.__ws_messages.slice(cursor);
                        window.__ws_last_read = window.__ws_messages.length;
                        return {
                            msgs: msgs.slice(-200),
                            total: window.__ws_messages.length,
                            hooked: !!window.__ws_hooked
                        };
                    """)

                if not batch:
                    time.sleep(0.2)
                    continue

                messages = batch.get("msgs", [])
                total = batch.get("total", 0)
                hooked = batch.get("hooked", False)

                if messages:
                    if not self._ws_debug_shown:
                        print(f"[+] WebSocket active — {len(messages)} new msg(s), {total} total. Hooked={hooked}")
                        for m in messages[:3]:
                            d = (m.get("d", "") or "")[:150]
                            print(f"    WS: {d}")
                        self._ws_debug_shown = True

                    for msg in messages:
                        raw = msg.get("d", "")
                        if raw:
                            self._parse_ws_payload(raw)

            except Exception:
                pass

            time.sleep(0.15)

    def _parse_ws_payload(self, payload: str):
        if not payload:
            return
        try:
            msg = str(payload)

            # Strip Engine.IO binary prefix (0x04 = message type for binary frames)
            if msg and msg[0] == '\x04':
                msg = msg[1:]

            if not msg:
                return

            # Socket.IO heartbeat / ack
            if msg in ("2", "3", "40", "41", "0"):
                return

            # Socket.IO format: 42["event", data]  or  451-["event", ...]
            sio_match = re.match(r'^\d{1,3}(?:\d+-)?\[', msg)
            if sio_match:
                bracket_start = msg.find("[")
                if bracket_start != -1:
                    try:
                        arr = json.loads(msg[bracket_start:])
                        if isinstance(arr, list) and len(arr) >= 1:
                            self._extract_price_from_socketio(arr)
                    except (json.JSONDecodeError, ValueError):
                        pass
                return

            # Quotex also sends raw arrays (quotes/stream data after binary header)
            # Format: [["ASSET", timestamp, price, flag], ...]
            if msg.lstrip().startswith("[["):
                try:
                    parsed = json.loads(msg)
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, list) and len(item) >= 3:
                                self._handle_quotex_quote(item)
                except (json.JSONDecodeError, ValueError):
                    pass
                return

        except Exception:
            pass

    def _handle_quotex_quote(self, quote_arr: list):
        """Handle a Quotex quote: ["ASSET_NAME", timestamp, price, flag]"""
        if len(quote_arr) < 3:
            return
        asset_name = quote_arr[0] if isinstance(quote_arr[0], str) else None
        if not asset_name:
            return

        try:
            price = float(quote_arr[2])
        except (ValueError, TypeError, IndexError):
            return

        if price <= 0:
            return

        # Filter: only accept quotes for the currently selected asset
        if self._current_asset:
            norm_current = self._normalize_asset(self._current_asset)
            norm_quote = self._normalize_asset(asset_name)
            if norm_current != norm_quote:
                return  # skip quotes for other assets
        else:
            # No asset detected from DOM yet — accept this quote and set as current
            self._current_asset = asset_name
            print(f"[+] Auto-detected asset from WS: {asset_name} (price: {price})")

        self._ws_tick_count += 1
        self._last_ws_price = price
        self._last_ws_price_time = time.time()
        self._add_tick(PriceTick(time.time(), price, asset_name))

    @staticmethod
    def _normalize_asset(name: str) -> str:
        """Normalize asset name for comparison.
        'EUR/USD' -> 'eurusd', 'EURUSD_otc' -> 'eurusd', 'EUR / USD (OTC)' -> 'eurusd'
        Handles reversed pairs: 'BRLUSD_otc' matches 'USD/BRL' by sorting currency codes.
        """
        s = name.lower().strip()
        # Remove OTC suffix
        s = re.sub(r'\s*\(otc\)\s*', '', s)
        s = re.sub(r'_otc$', '', s)
        # Remove separators
        s = s.replace("/", "").replace("\\", "").replace(" ", "").replace("-", "")

        # Try to split into two 3-letter currency codes and sort them
        # This handles reversed pairs like BRLUSD vs USDBRL
        if len(s) == 6 and s.isalpha():
            part1, part2 = s[:3], s[3:]
            return "".join(sorted([part1, part2]))

        return s

    def _extract_price_from_socketio(self, arr):
        """Handle Socket.IO events from Quotex."""
        event_name = arr[0] if isinstance(arr[0], str) else ""

        # Only process quote-related events
        if event_name == "quotes/stream":
            # Data comes as binary placeholder, actual data arrives separately
            return

        # Skip non-price events
        if event_name in ("depth/change", "instruments/list", "s_authorization",
                          "instruments/update", "balance", "traderesult",
                          "position", "positions", "candle", "signal",
                          "orders", "notification"):
            return

        # For other events, try to extract quotes data
        for item in arr[1:]:
            if isinstance(item, list):
                for sub in item:
                    if isinstance(sub, list) and len(sub) >= 3:
                        self._handle_quotex_quote(sub)

    # ------------------------------------------------------------------
    # DOM polling
    # ------------------------------------------------------------------

    def _poll_dom(self):
        while self._collecting:
            try:
                with self._lock:
                    result = self._driver.execute_script(r"""
                        var asset = null;
                        var timeframe = null;

                        // === Asset name ===
                        // Method A: Quotex-specific selectors
                        var assetSels = [
                            '[class*="pair"]', '[class*="asset"]',
                            '[class*="instrument"]', '[class*="symbol"]',
                            '[class*="currency"]', '[class*="active-name"]',
                            '[class*="activeName"]', '[class*="market-name"]',
                            '[class*="deal-header"]', '[class*="select"]',
                            '[class*="current-symbol"]', '[class*="trading-pair"]',
                            '[class*="header"] [class*="name"]',
                            '[class*="chosen"]', '[class*="option"]'
                        ];
                        for (var k = 0; k < assetSels.length; k++) {
                            try {
                                var aels = document.querySelectorAll(assetSels[k]);
                                for (var ai = 0; ai < aels.length; ai++) {
                                    var at = (aels[ai].innerText || aels[ai].textContent || '').trim();
                                    if (at && at.length > 2 && at.length < 30 && /[A-Z]/.test(at) &&
                                        /[A-Z]{2,}/.test(at)) {
                                        asset = at.split('\n')[0].trim();
                                        break;
                                    }
                                }
                            } catch(e) {}
                            if (asset) break;
                        }

                        // Method B: Scan for trade pair patterns (EUR/USD, BTC/USD, etc.)
                        if (!asset) {
                            var allEls = document.querySelectorAll('span, div, p, a, button, label, td, h1, h2, h3, h4');
                            var pairRe = /\b([A-Z]{2,6})\s*[\/\\]\s*([A-Z]{2,6})(\s*\(OTC\))?\b/;
                            for (var pi = 0; pi < allEls.length && pi < 3000; pi++) {
                                var pel = allEls[pi];
                                if (pel.children.length > 3) continue;
                                var ptxt = (pel.innerText || pel.textContent || '').trim();
                                if (ptxt.length < 5 || ptxt.length > 40) continue;
                                var pm = ptxt.match(pairRe);
                                if (pm) {
                                    asset = pm[0].trim();
                                    break;
                                }
                            }
                        }

                        // === Timeframe detection ===
                        // Quotex shows expiry/timeframe in various formats:
                        //   "00:30", "0:30", "1:00", "5:00", "1m", "5m", "30s"
                        // Strategy: scan ALL visible text elements for time patterns
                        var tfSels = [
                            '[class*="time"]', '[class*="period"]',
                            '[class*="expir"]', '[class*="duration"]',
                            '[class*="interval"]', '[class*="timer"]',
                            '.active[class*="time"]', '.selected[class*="time"]',
                            '[class*="chart-period"]', '[class*="timeframe"]',
                            '[class*="candle"]', '[class*="active-time"]',
                            'button.active', 'button.selected',
                            '[class*="chosen"]', '[class*="current"]'
                        ];
                        for (var ti = 0; ti < tfSels.length; ti++) {
                            try {
                                var tels = document.querySelectorAll(tfSels[ti]);
                                for (var tei = 0; tei < tels.length; tei++) {
                                    var tel = tels[tei];
                                    var tt = (tel.innerText || tel.textContent || '').trim();
                                    // Match: "30s", "1m", "5m", "0:30", "00:30", "1:00", "5:00"
                                    // Also match "30 sec", "1 min", "5 min"
                                    if (/^\d{1,2}[smhSMH]$/.test(tt) ||
                                        /^\d{1,2}\s*(sec|min|hour|s|m|h)/i.test(tt) ||
                                        /^\d{1,2}:\d{2}$/.test(tt) ||
                                        /^0{0,1}\d:\d{2}$/.test(tt)) {
                                        timeframe = tt;
                                        break;
                                    }
                                }
                            } catch(e) {}
                            if (timeframe) break;
                        }

                        // Fallback: brute-force scan visible elements
                        if (!timeframe) {
                            var allEls2 = document.querySelectorAll('span, div, button, label');
                            var tfRe = /^(\d{1,2}[smhSMH]|\d{1,2}\s*(?:sec|min|hour)|\d{1,2}:\d{2})$/i;
                            for (var fi = 0; fi < allEls2.length && fi < 2000; fi++) {
                                var fe = allEls2[fi];
                                if (fe.children.length > 2) continue;
                                var ft = (fe.innerText || fe.textContent || '').trim();
                                if (ft.length >= 2 && ft.length <= 8 && tfRe.test(ft)) {
                                    // Prefer elements that look selected/active
                                    var fcls = (fe.className || '').toLowerCase();
                                    var fpar = (fe.parentElement && fe.parentElement.className || '').toLowerCase();
                                    if (fcls.indexOf('active') >= 0 || fcls.indexOf('selected') >= 0 ||
                                        fcls.indexOf('chosen') >= 0 || fcls.indexOf('current') >= 0 ||
                                        fpar.indexOf('active') >= 0 || fpar.indexOf('selected') >= 0) {
                                        timeframe = ft;
                                        break;
                                    }
                                    // Remember first match as fallback
                                    if (!timeframe) timeframe = ft;
                                }
                            }
                        }

                        return {asset: asset, timeframe: timeframe};
                    """)

                if result:
                    if result.get("asset"):
                        self._current_asset = result["asset"]
                    if result.get("timeframe"):
                        self._current_timeframe = result["timeframe"]
                    # DOM is only used for asset/timeframe detection, NOT for price

            except Exception as e:
                if not self._dom_debug_shown and 'no such window' not in str(e).lower():
                    pass  # suppress noise

            time.sleep(0.5)

    # ------------------------------------------------------------------
    # Tick management
    # ------------------------------------------------------------------

    def _add_tick(self, tick: PriceTick):
        if (tick.price == self._last_price and
                self._ticks and
                tick.timestamp - self._ticks[-1].timestamp < 0.05):
            return

        self._last_price = tick.price
        self._ticks.append(tick)
        for cb in self._callbacks:
            try:
                cb(tick)
            except Exception:
                pass

    def stop(self):
        self._collecting = False

    def get_tick_count(self) -> int:
        return len(self._ticks)

    def get_source_stats(self) -> str:
        return f"WS: {self._ws_tick_count} | DOM: {self._dom_tick_count}"
