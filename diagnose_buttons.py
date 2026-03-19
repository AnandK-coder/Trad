"""Diagnose Quotex trading buttons — finds actual selectors."""

import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from browser_manager import BrowserManager

print("\n=== QUOTEX BUTTON DIAGNOSTICS ===\n")
print("[*] Launching browser...")

mgr = BrowserManager()
driver = mgr.launch()

input("\n>>> Log in to Quotex, go to trading page, then press ENTER... ")

print("\n[*] Scanning DOM for trading buttons...\n")

# Comprehensive scan for all buttons and clickable elements
result = driver.execute_script(r"""
var info = [];

// 1. Find ALL buttons on the page
var buttons = document.querySelectorAll('button');
info.push('=== ALL BUTTONS (' + buttons.length + ') ===');
for (var i = 0; i < buttons.length; i++) {
    var b = buttons[i];
    if (!b.offsetParent && !b.offsetWidth) continue; // skip hidden
    var cls = b.className || '';
    var id = b.id || '';
    var txt = (b.textContent || '').trim().substring(0, 50);
    var tag = b.tagName;
    var rect = b.getBoundingClientRect();
    if (rect.width > 30 && rect.height > 20) {
        info.push('  BTN: class="' + cls + '" id="' + id + '" text="' + txt + '" size=' + Math.round(rect.width) + 'x' + Math.round(rect.height) + ' pos=' + Math.round(rect.x) + ',' + Math.round(rect.y));
    }
}

// 2. Look for elements with trading-related class names
var keywords = ['up', 'down', 'call', 'put', 'buy', 'sell', 'green', 'red', 'trade', 'deal', 'order', 'invest'];
info.push('\n=== ELEMENTS WITH TRADING KEYWORDS ===');
for (var k = 0; k < keywords.length; k++) {
    var kw = keywords[k];
    var els = document.querySelectorAll('[class*="' + kw + '"]');
    for (var j = 0; j < els.length; j++) {
        var el = els[j];
        var rect = el.getBoundingClientRect();
        if (rect.width < 20 || rect.height < 15) continue;
        var cls = el.className || '';
        if (typeof cls !== 'string') cls = cls.toString();
        var txt = (el.textContent || '').trim().substring(0, 40);
        var tag = el.tagName;
        info.push('  [' + kw + '] <' + tag + '> class="' + cls + '" text="' + txt + '" size=' + Math.round(rect.width) + 'x' + Math.round(rect.height));
    }
}

// 3. Check for SVG / canvas based buttons (Quotex may use these)
var svgs = document.querySelectorAll('svg');
info.push('\n=== SVG elements: ' + svgs.length + ' ===');

// 4. Look for any large clickable elements in the trading area
info.push('\n=== LARGE INTERACTIVE ELEMENTS (>80px wide, >30px tall) ===');
var all = document.querySelectorAll('button, a, [role="button"], [onclick], [class*="btn"], div[class*="button"]');
for (var i = 0; i < all.length; i++) {
    var el = all[i];
    var rect = el.getBoundingClientRect();
    if (rect.width > 80 && rect.height > 30) {
        var cls = el.className || '';
        if (typeof cls !== 'string') cls = cls.toString();
        var txt = (el.textContent || '').trim().substring(0, 50);
        var tag = el.tagName;
        var style = window.getComputedStyle(el);
        var bg = style.backgroundColor;
        info.push('  <' + tag + '> class="' + cls + '" text="' + txt + '" bg=' + bg + ' size=' + Math.round(rect.width) + 'x' + Math.round(rect.height) + ' pos=' + Math.round(rect.x) + ',' + Math.round(rect.y));
    }
}

// 5. Specifically look at the right side panel (trading panel usually)
info.push('\n=== RIGHT PANEL ELEMENTS ===');
var rightEls = document.querySelectorAll('*');
for (var i = 0; i < rightEls.length; i++) {
    var el = rightEls[i];
    var rect = el.getBoundingClientRect();
    // Right side of screen, large enough to be a button
    if (rect.x > window.innerWidth * 0.6 && rect.width > 60 && rect.height > 25 && rect.height < 100) {
        var cls = el.className || '';
        if (typeof cls !== 'string') cls = cls.toString();
        if (cls.length > 3) {
            var txt = (el.textContent || '').trim().substring(0, 40);
            var tag = el.tagName;
            var style = window.getComputedStyle(el);
            var bg = style.backgroundColor;
            var cursor = style.cursor;
            if (cursor === 'pointer' || tag === 'BUTTON' || tag === 'A') {
                info.push('  <' + tag + '> class="' + cls + '" text="' + txt + '" bg=' + bg + ' cursor=' + cursor + ' size=' + Math.round(rect.width) + 'x' + Math.round(rect.height));
            }
        }
    }
}

return info.join('\n');
""")

print(result)

# Also try to specifically find what "Up" and "Down" look like
print("\n=== SPECIFIC UP/DOWN SEARCH ===")
specific = driver.execute_script(r"""
var info = [];
// Search all elements for text content "Up" or "Down" or arrow symbols
var walker = document.createTreeWalker(
    document.body,
    NodeFilter.SHOW_ELEMENT,
    null,
    false
);
var node;
while (node = walker.nextNode()) {
    var txt = (node.textContent || '').trim();
    var directTxt = '';
    for (var i = 0; i < node.childNodes.length; i++) {
        if (node.childNodes[i].nodeType === 3) directTxt += node.childNodes[i].textContent;
    }
    directTxt = directTxt.trim();
    if (directTxt && (directTxt.toLowerCase() === 'up' || directTxt.toLowerCase() === 'down' || 
        directTxt.toLowerCase() === 'higher' || directTxt.toLowerCase() === 'lower' ||
        directTxt.includes('▲') || directTxt.includes('▼') || directTxt.includes('↑') || directTxt.includes('↓'))) {
        var rect = node.getBoundingClientRect();
        if (rect.width > 5) {
            var cls = node.className || '';
            if (typeof cls !== 'string') cls = cls.toString();
            var tag = node.tagName;
            var parent = node.parentElement;
            var parentCls = parent ? (parent.className || '') : '';
            if (typeof parentCls !== 'string') parentCls = parentCls.toString();
            var parentTag = parent ? parent.tagName : '';
            info.push('<' + tag + '> class="' + cls + '" directText="' + directTxt + '" size=' + Math.round(rect.width) + 'x' + Math.round(rect.height) + 
                       ' | PARENT: <' + parentTag + '> class="' + parentCls + '"');
        }
    }
}
return info.join('\n');
""")

print(specific if specific else "(no Up/Down text elements found)")

input("\n>>> Press ENTER to close... ")
driver.quit()
