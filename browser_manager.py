"""Browser manager for Quotex — uses undetected-chromedriver."""

import os
import sys
import glob
import time
import undetected_chromedriver as uc
import config

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chrome_profile")


def _find_cached_driver() -> str | None:
    """Find a previously-downloaded chromedriver to skip re-patching."""
    import pathlib
    # undetected-chromedriver caches to appdata/roaming
    data_path = pathlib.Path(os.environ.get("APPDATA", "")) / "undetected_chromedriver"
    if data_path.is_dir():
        hits = sorted(data_path.rglob("chromedriver*.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return str(hits[0])
    # Also check temp dir
    tmp = pathlib.Path(os.environ.get("TEMP", ""))
    if tmp.is_dir():
        hits = sorted(tmp.glob("chromedriver*.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return str(hits[0])
    return None


def _pre_cache_driver():
    """Download and patch chromedriver ahead of time so uc.Chrome() is instant."""
    import pathlib
    data_path = pathlib.Path(os.environ.get("APPDATA", "")) / "undetected_chromedriver"
    data_path.mkdir(parents=True, exist_ok=True)
    
    patcher = uc.Patcher()
    if patcher.executable_path and os.path.isfile(patcher.executable_path):
        return patcher.executable_path
    # This downloads + patches — do it once
    try:
        patcher.auto()
        return patcher.executable_path
    except Exception:
        return None

# Comprehensive WebSocket interceptor that captures ALL message types
# (string + binary) and also hooks into existing connections.
WS_INTERCEPTOR_JS = r"""
(function() {
    // Always reset — never skip based on a flag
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
                    // Read blob as text (will be available next poll)
                    var reader = new FileReader();
                    reader.onload = function() {
                        window.__ws_messages.push({
                            t: Date.now(),
                            d: reader.result,
                            u: url || '',
                            bin: true
                        });
                    };
                    reader.readAsText(d);
                    return;
                } else if (d instanceof ArrayBuffer) {
                    // Convert to string
                    try {
                        entry.d = new TextDecoder().decode(d);
                        entry.bin = true;
                    } catch(e) { return; }
                } else {
                    return;
                }

                window.__ws_messages.push(entry);

                // Keep bounded
                if (window.__ws_messages.length > 5000) {
                    var cut = 2500;
                    window.__ws_messages = window.__ws_messages.slice(-cut);
                    window.__ws_last_read = Math.max(0, window.__ws_last_read - (window.__ws_messages.length - cut));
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
"""


class BrowserManager:
    """Manages the Chrome browser via undetected-chromedriver."""

    def __init__(self):
        self.driver = None

    def launch(self):
        """Launch an undetected Chrome instance and navigate to Quotex."""
        os.makedirs(PROFILE_DIR, exist_ok=True)

        options = uc.ChromeOptions()
        options.add_argument(f"--window-size={config.VIEWPORT_WIDTH},{config.VIEWPORT_HEIGHT}")
        options.add_argument("--no-first-run")
        options.add_argument("--no-default-browser-check")
        options.add_argument("--disable-infobars")
        options.add_argument("--disable-popup-blocking")
        options.add_argument("--disable-extensions")
        options.add_argument("--disable-background-networking")
        options.add_argument("--disable-sync")
        options.add_argument("--disable-translate")
        options.add_argument("--disable-default-apps")
        options.add_argument("--disable-component-update")
        options.add_argument("--disable-domain-reliability")
        options.add_argument("--no-pings")

        print("[*] Launching undetected Chrome...")
        
        # Try to find/create cached driver for fast launch
        cached = _find_cached_driver()
        if not cached:
            print("[*] First run — downloading chromedriver (one-time)...")
            cached = _pre_cache_driver()
        
        kwargs = dict(
            options=options,
            user_data_dir=PROFILE_DIR,
        )
        if cached and os.path.isfile(cached):
            kwargs["driver_executable_path"] = cached
            print(f"[*] Using cached driver: {os.path.basename(cached)}")
        
        self.driver = uc.Chrome(**kwargs)

        # Inject WS interceptor via CDP so it runs on every new document
        try:
            self.driver.execute_cdp_cmd(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": WS_INTERCEPTOR_JS},
            )
        except Exception as e:
            print(f"[!] CDP inject warning: {e}")

        print("[*] Navigating to Quotex platform...")
        self.driver.get(config.QUOTEX_URL)
        time.sleep(3)
        print("[+] Quotex platform loaded.")
        return self.driver

    def inject_interceptor(self):
        """Force-(re)inject the WS interceptor into the current page."""
        if not self.driver:
            return
        try:
            self.driver.execute_script(WS_INTERCEPTOR_JS)
        except Exception:
            pass

    def take_screenshot(self, path: str = "screenshot.png"):
        if self.driver:
            self.driver.save_screenshot(path)

    def close(self):
        if self.driver:
            try:
                self.driver.quit()
            except Exception:
                pass
