"""Diagnostic script — launch Quotex, let user login, then inspect the page."""
import os
import time
import json
import undetected_chromedriver as uc

PROFILE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chrome_profile")

def main():
    os.makedirs(PROFILE_DIR, exist_ok=True)
    options = uc.ChromeOptions()
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--no-first-run")
    options.add_argument("--no-default-browser-check")
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})

    print("[*] Launching Chrome...")
    driver = uc.Chrome(options=options, use_subprocess=True, user_data_dir=PROFILE_DIR, version_main=145)
    driver.get("https://quotex.io/en/trade")
    time.sleep(3)

    input("\n>>> Login, navigate to chart, then press ENTER here to diagnose...\n")

    # 1) Check performance logs
    print("\n" + "="*60)
    print("  1. PERFORMANCE LOG CHECK")
    print("="*60)
    try:
        logs = driver.get_log("performance")
        ws_count = 0
        sample_ws = []
        for entry in logs:
            try:
                msg = json.loads(entry["message"])
                method = msg.get("message", {}).get("method", "")
                if "webSocket" in method.lower() or "websocket" in method.lower():
                    ws_count += 1
                    if len(sample_ws) < 5:
                        if method == "Network.webSocketFrameReceived":
                            payload = msg["message"]["params"]["response"]["payloadData"]
                            sample_ws.append(f"  [{method}] {payload[:200]}")
                        else:
                            sample_ws.append(f"  [{method}]")
            except:
                pass
        print(f"  Total WebSocket events in log: {ws_count}")
        for s in sample_ws:
            print(s)
        if ws_count == 0:
            print("  *** No WebSocket events found in performance logs!")
            print("  *** Performance logging may not work with undetected-chromedriver.")
    except Exception as e:
        print(f"  ERROR reading performance logs: {e}")

    # 2) Check DOM elements for price
    print("\n" + "="*60)
    print("  2. DOM PRICE ELEMENT SCAN")
    print("="*60)
    result = driver.execute_script("""
        var results = [];

        // Check specific selectors
        var selectors = [
            '.current-price', '.trading-price', '.chart-price',
            '.asset-price', '.deals-price__value', '.price-value',
            '.quoted-value', '#current-price',
            '[class*="price"]', '[class*="value"]', '[class*="rate"]',
            '[class*="deal"]', '[class*="chart"]',
            'svg text', 'canvas'
        ];
        for (var i = 0; i < selectors.length; i++) {
            var els = document.querySelectorAll(selectors[i]);
            if (els.length > 0) {
                var info = [];
                for (var j = 0; j < Math.min(els.length, 3); j++) {
                    var txt = els[j].innerText || els[j].textContent || '';
                    var tag = els[j].tagName;
                    var cls = els[j].className || '';
                    if (typeof cls !== 'string') cls = '';
                    info.push({tag: tag, class: cls.substring(0,80), text: txt.substring(0,50)});
                }
                results.push({selector: selectors[i], count: els.length, samples: info});
            }
        }

        // Also look for any element whose innerText looks like a price
        var priceEls = [];
        var all = document.querySelectorAll('span, div, p, td');
        for (var k = 0; k < all.length && k < 5000; k++) {
            var t = all[k].innerText;
            if (t && /^[\d]{1,6}\.[\d]{2,8}$/.test(t.trim())) {
                var c = all[k].className || '';
                if (typeof c !== 'string') c = '';
                priceEls.push({
                    tag: all[k].tagName,
                    class: c.substring(0, 80),
                    text: t.trim(),
                    id: all[k].id || ''
                });
            }
        }

        return {selectors: results, priceElements: priceEls.slice(0, 20)};
    """)

    print("  Matching selectors:")
    for r in result.get("selectors", []):
        print(f"    {r['selector']} => {r['count']} elements")
        for s in r.get("samples", []):
            print(f"      <{s['tag']} class=\"{s['class']}\"> text=\"{s['text']}\"")

    print(f"\n  Elements with price-like text ({len(result.get('priceElements', []))} found):")
    for p in result.get("priceElements", []):
        print(f"    <{p['tag']} id=\"{p['id']}\" class=\"{p['class']}\"> => {p['text']}")

    # 3) Check for WebSocket objects in JS
    print("\n" + "="*60)
    print("  3. JAVASCRIPT WEBSOCKET CHECK")
    print("="*60)
    ws_info = driver.execute_script("""
        var info = {};
        // Check if there are any global WS references
        info.hasWebSocket = typeof WebSocket !== 'undefined';

        // Try to intercept WS
        if (window.__quotex_ws_messages) {
            info.capturedMessages = window.__quotex_ws_messages.length;
            info.sampleMessages = window.__quotex_ws_messages.slice(-5).map(function(m) {
                return typeof m === 'string' ? m.substring(0, 200) : JSON.stringify(m).substring(0, 200);
            });
        } else {
            info.capturedMessages = 0;
            info.sampleMessages = [];
        }

        return info;
    """)
    print(f"  WebSocket available: {ws_info.get('hasWebSocket')}")
    print(f"  Captured messages: {ws_info.get('capturedMessages', 0)}")

    # 4) Inject WebSocket interceptor
    print("\n" + "="*60)
    print("  4. INJECTING WEBSOCKET INTERCEPTOR...")
    print("="*60)
    driver.execute_script("""
        if (!window.__ws_intercepted) {
            window.__ws_intercepted = true;
            window.__ws_messages = [];
            var OrigWS = window.WebSocket;
            window.WebSocket = function(url, protocols) {
                var ws = protocols ? new OrigWS(url, protocols) : new OrigWS(url);
                ws.addEventListener('message', function(event) {
                    var data = event.data;
                    if (typeof data === 'string') {
                        window.__ws_messages.push({time: Date.now(), data: data.substring(0, 500)});
                        if (window.__ws_messages.length > 200) {
                            window.__ws_messages = window.__ws_messages.slice(-100);
                        }
                    }
                });
                return ws;
            };
            window.WebSocket.prototype = OrigWS.prototype;
            window.WebSocket.CONNECTING = OrigWS.CONNECTING;
            window.WebSocket.OPEN = OrigWS.OPEN;
            window.WebSocket.CLOSING = OrigWS.CLOSING;
            window.WebSocket.CLOSED = OrigWS.CLOSED;
        }
    """)
    print("  WebSocket interceptor injected. Waiting 10 seconds for messages...")
    time.sleep(10)

    ws_data = driver.execute_script("""
        return window.__ws_messages ? window.__ws_messages.slice(-20) : [];
    """)
    print(f"\n  Captured {len(ws_data)} WebSocket messages:")
    for msg in ws_data:
        print(f"    [{msg.get('time', '?')}] {msg.get('data', '')[:200]}")

    # 5) Check page URL and title
    print("\n" + "="*60)
    print("  5. PAGE INFO")
    print("="*60)
    print(f"  URL: {driver.current_url}")
    print(f"  Title: {driver.title}")

    input("\n>>> Press ENTER to close browser...")
    driver.quit()

if __name__ == "__main__":
    main()
