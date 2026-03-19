"""Quotex Trading Bot — Main Entry Point (Ultra Advanced).

Features:
1. Opens Quotex platform in an undetected Chrome browser
2. User manually logs in and passes captcha
3. Bot starts capturing price data and analyzing candles
4. Ultra-strict A-grade signal generation with 16-point quality system
5. Auto Trading — places trades automatically on the platform
6. Sound Alerts — beeps on signals and outcomes
7. Trade Logging — full CSV history of all signals and trades
8. Session Filter — trades only during high-probability sessions
9. OTC Detection — auto-adjusts strategy for OTC vs Live markets
10. Volatility-Based Expiry — dynamic trade expiry times
11. Correlation Filter — cross-validates with correlated pairs
12. Auto Reconnect — recovers from disconnections and crashes
13. Config Hot-Reload — change settings without restarting
14. Performance Analytics — deep win rate analysis
"""

import sys
import os
import time
import threading

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from browser_manager import BrowserManager
from data_collector import DataCollector
from candle_builder import CandleBuilder, MultiTimeframeCandleBuilder
from signal_engine import SignalEngine
from display import display_full_update

# New modules
from sound_alert import SoundAlert
from trade_logger import TradeLogger
from session_filter import SessionFilter
from otc_strategy import OTCStrategy
from volatility_expiry import VolatilityExpiry
from correlation_filter import CorrelationFilter
from auto_trader import AutoTrader
from auto_reconnect import AutoReconnect
from config_watcher import ConfigWatcher
from analytics import PerformanceAnalytics


def parse_timeframe_to_seconds(tf_str: str) -> int | None:
    """Parse a timeframe string like '1m', '30s', '5m', '0:30', '1:00', '00:30' to seconds."""
    if not tf_str:
        return None
    tf_str = tf_str.strip().lower()

    import re
    # Pattern: "30s", "1m", "5min", "1h" etc
    m = re.match(r'^(\d+)\s*(s|sec|m|min|h|hour)s?$', tf_str)
    if m:
        val = int(m.group(1))
        unit = m.group(2)
        if unit in ('s', 'sec'):
            return val
        elif unit in ('m', 'min'):
            return val * 60
        elif unit in ('h', 'hour'):
            return val * 3600

    # Pattern: "0:30", "1:00", "00:30", "05:00" → min:sec
    m = re.match(r'^(\d{1,2}):(\d{2})$', tf_str)
    if m:
        mins = int(m.group(1))
        secs = int(m.group(2))
        total = mins * 60 + secs
        if total > 0:
            return total

    # Pattern: plain number like "30" or "60"
    m = re.match(r'^(\d+)$', tf_str)
    if m:
        return int(m.group(1))

    return None


def format_tf_label(seconds: int) -> str:
    """Convert timeframe seconds to a human label like '5s', '1m', '5m'."""
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        m = seconds // 60
        s = seconds % 60
        return f"{m}m{s}s" if s else f"{m}m"
    else:
        return f"{seconds // 3600}h"


def main():
    browser_mgr = BrowserManager()
    mtf_builder = MultiTimeframeCandleBuilder(timeframes=[5, 15, 30, 60])
    candle_builder = mtf_builder.primary
    signal_engine = None
    collector = None

    # ── Initialize all enhancement modules ──
    sound = SoundAlert(enabled=getattr(config, 'SOUND_ALERTS_ENABLED', True))
    logger = TradeLogger(log_dir=getattr(config, 'TRADE_LOG_DIR', 'trade_logs')) \
        if getattr(config, 'LOGGING_ENABLED', True) else None
    session_filter = SessionFilter(
        timezone_offset_hours=getattr(config, 'SESSION_TIMEZONE_OFFSET', 5.5),
        enabled=getattr(config, 'SESSION_FILTER_ENABLED', True),
        allow_otc_anytime=getattr(config, 'SESSION_ALLOW_OTC_ANYTIME', True),
        strict_mode=getattr(config, 'SESSION_STRICT_MODE', False),
    )
    otc_strategy = OTCStrategy()
    vol_expiry = VolatilityExpiry(
        min_expiry=getattr(config, 'MIN_EXPIRY_SECONDS', 15),
        max_expiry=getattr(config, 'MAX_EXPIRY_SECONDS', 300),
        default_expiry=getattr(config, 'DEFAULT_EXPIRY_SECONDS', 60),
    )
    corr_filter = CorrelationFilter(
        min_confirmation=getattr(config, 'CORRELATION_MIN_CONFIRMATION', 0.5),
        enabled=getattr(config, 'CORRELATION_FILTER_ENABLED', False),
    )
    analytics = PerformanceAnalytics(
        log_dir=getattr(config, 'TRADE_LOG_DIR', 'trade_logs')
    ) if getattr(config, 'ANALYTICS_ENABLED', True) else None
    auto_trader = None  # initialized after driver is ready
    reconnector = None  # initialized after collector is ready
    config_watcher = None

    try:
        # ── Step 1: Launch browser ──
        print("\n" + "=" * 70)
        print("   QUOTEX TRADING BOT — ULTRA ADVANCED")
        print("=" * 70)

        # Show active features
        features = []
        if getattr(config, 'AUTO_TRADE_ENABLED', False): features.append("Auto-Trade")
        if sound.enabled: features.append("Sound")
        if logger: features.append("Logging")
        if session_filter.enabled: features.append("Session-Filter")
        if getattr(config, 'OTC_DETECTION_ENABLED', True): features.append("OTC-Detect")
        if getattr(config, 'VOLATILITY_EXPIRY_ENABLED', True): features.append("Vol-Expiry")
        if corr_filter.enabled: features.append("Correlation")
        if getattr(config, 'AUTO_RECONNECT_ENABLED', True): features.append("Auto-Reconnect")
        if getattr(config, 'CONFIG_HOT_RELOAD_ENABLED', True): features.append("Hot-Reload")
        if analytics: features.append("Analytics")
        print(f"  Active: {' | '.join(features)}")
        print(f"  Session: {session_filter.get_current_session()}")
        print("=" * 70)

        print("\n[*] Launching browser and loading Quotex platform...")
        driver = browser_mgr.launch()

        # ── Step 2: Wait for user to login ──
        print("\n" + "-" * 60)
        print("  INSTRUCTIONS:")
        print("  1. Log in to your Quotex account in the browser")
        print("  2. Complete any captcha verification")
        print("  3. Navigate to the trading chart")
        print("  4. Select your desired asset and timeframe")
        print("-" * 60)

        input("\n>>> Press ENTER when you are ready to start the bot... ")

        # Navigate to trading page if needed
        current_url = driver.current_url
        print(f"[*] Current URL: {current_url}")
        if "trade" not in current_url and "trading" not in current_url:
            trade_url = current_url.split("?")[0].rstrip("/")
            base = current_url.split("//")[1].split("/")[0] if "//" in current_url else ""
            if base:
                trade_url = f"https://{base}/en/trade"
                print(f"[*] Navigating to trading page: {trade_url}")
                driver.get(trade_url)
                time.sleep(3)
                print(f"[*] Now on: {driver.current_url}")

        browser_mgr.inject_interceptor()
        print("\n[+] Starting data collection and analysis...")

        # ── Step 3: Set up data collection ──
        collector = DataCollector(driver)

        def _on_tick(tick):
            """Fan out tick to all modules that need it."""
            mtf_builder.add_tick(tick)
            # Feed tick to modules for adaptive analysis
            otc_strategy.feed_tick(tick.price)
            if corr_filter.enabled:
                asset = collector.current_asset or ""
                if asset:
                    corr_filter.update_price(asset, tick.price)

        collector.on_tick(_on_tick)
        collector.start_collection()

        # ── Initialize auto-trader (needs driver) ──
        auto_trader = AutoTrader(driver)
        if getattr(config, 'AUTO_TRADE_ENABLED', False):
            auto_trader.enable()

        # ── Start auto-reconnect ──
        if getattr(config, 'AUTO_RECONNECT_ENABLED', True):
            reconnector = AutoReconnect(
                browser_mgr, collector, driver,
                max_retries=getattr(config, 'RECONNECT_MAX_RETRIES', 10),
                health_check_interval=getattr(config, 'RECONNECT_HEALTH_INTERVAL', 15),
            )
            reconnector.start()

        # ── Start config hot-reload ──
        if getattr(config, 'CONFIG_HOT_RELOAD_ENABLED', True):
            config_watcher = ConfigWatcher(
                check_interval=getattr(config, 'CONFIG_CHECK_INTERVAL', 5.0)
            )

            def _on_config_change(changes: dict):
                """Push config changes into running module instances."""
                if "AUTO_TRADE_ENABLED" in changes:
                    _, new_val = changes["AUTO_TRADE_ENABLED"]
                    if auto_trader:
                        if new_val:
                            auto_trader.enable()
                            print("[CONFIG] Auto-Trade ENABLED")
                        else:
                            auto_trader.disable()
                            print("[CONFIG] Auto-Trade DISABLED")

                if "SOUND_ALERTS_ENABLED" in changes:
                    _, new_val = changes["SOUND_ALERTS_ENABLED"]
                    if new_val:
                        sound.enable()
                        print("[CONFIG] Sound Alerts ENABLED")
                    else:
                        sound.disable()
                        print("[CONFIG] Sound Alerts DISABLED")

                if "SESSION_FILTER_ENABLED" in changes:
                    _, new_val = changes["SESSION_FILTER_ENABLED"]
                    session_filter._enabled = bool(new_val)
                    print(f"[CONFIG] Session Filter {'ENABLED' if new_val else 'DISABLED'}")

            config_watcher.on_change(_on_config_change)
            config_watcher.start()

        # ── Step 4: Auto-detect timeframe ──
        print("[*] Auto-detecting timeframe from Quotex platform...")
        tf_detected = False
        primary_tf = 60
        tf_label = "1m"
        detect_start = time.time()

        while time.time() - detect_start < 15:
            raw_tf = collector.current_timeframe
            if raw_tf:
                parsed = parse_timeframe_to_seconds(raw_tf)
                if parsed and parsed > 0:
                    primary_tf = parsed
                    tf_label = format_tf_label(primary_tf)
                    tf_detected = True
                    print(f"[+] Timeframe auto-detected: {tf_label} ({primary_tf}s) from \"{raw_tf}\"")
                    break
                else:
                    print(f"[?] Timeframe raw value: \"{raw_tf}\" — could not parse")
            time.sleep(0.5)

        if not tf_detected:
            print(f"[!] Could not detect timeframe — using default {tf_label} ({primary_tf}s)")

        mtf_builder.set_primary_timeframe(primary_tf)
        candle_builder = mtf_builder.primary
        collector._callbacks.clear()
        collector.on_tick(_on_tick)
        signal_engine = SignalEngine(candle_builder, mtf_builder=mtf_builder)

        # OTC detection
        if getattr(config, 'OTC_DETECTION_ENABLED', True):
            asset = collector.current_asset or ""
            otc_strategy.detect_market_type(asset)

        # Wait for initial ticks
        print("[*] Waiting for first price data...")
        time.sleep(3)
        initial_ticks = collector.get_tick_count()
        if initial_ticks == 0:
            print("[!] No ticks yet. Sources: " + collector.get_source_stats())
            print("[!] Make sure the trading chart is visible in the browser.")
            print("[*] Still listening... will update when data arrives.\n")
        else:
            print(f"[+] Receiving data! {initial_ticks} ticks. ({collector.get_source_stats()})")

        sound.play("STARTUP")

        # ── Step 5: Main analysis loop ──
        last_candle_count = 0
        update_interval = 1.0
        first_data_msg = initial_ticks == 0
        pending_signal = None
        pending_signal_candle = 0
        last_detected_tf = primary_tf
        last_analytics_time = time.time()
        analytics_interval = getattr(config, 'ANALYTICS_REPORT_INTERVAL', 300)

        while True:
            time.sleep(update_interval)

            current_candle_count = candle_builder.candle_count
            tick_count = collector.get_tick_count()

            if first_data_msg and tick_count > 0:
                print(f"\n[+] First data received! ({collector.get_source_stats()})")
                first_data_msg = False

            # Runtime timeframe change detection
            raw_tf = collector.current_timeframe
            if raw_tf:
                new_tf = parse_timeframe_to_seconds(raw_tf)
                if new_tf and new_tf > 0 and new_tf != last_detected_tf:
                    last_detected_tf = new_tf
                    primary_tf = new_tf
                    tf_label = format_tf_label(primary_tf)
                    mtf_builder.set_primary_timeframe(primary_tf)
                    candle_builder = mtf_builder.primary
                    collector._callbacks.clear()
                    collector.on_tick(_on_tick)
                    signal_engine = SignalEngine(candle_builder, mtf_builder=mtf_builder)
                    last_candle_count = 0
                    pending_signal = None

            # OTC re-detection on asset change
            if getattr(config, 'OTC_DETECTION_ENABLED', True):
                current_asset = collector.current_asset or ""
                if current_asset:
                    otc_strategy.detect_market_type(current_asset)

            # Track outcome of previous signal (wait for expiry worth of candles)
            expiry_candles = max(2, getattr(config, 'DEFAULT_EXPIRY_SECONDS', 60) // max(primary_tf, 1))
            if (pending_signal is not None and
                    current_candle_count >= pending_signal_candle + expiry_candles):
                outcome_price = collector.latest_price
                if outcome_price and outcome_price > 0:
                    signal_engine.track_signal_outcome(pending_signal, outcome_price)

                    # Determine result
                    if pending_signal.direction == "BUY":
                        result = "WIN" if outcome_price > pending_signal.price else "LOSS"
                    else:
                        result = "WIN" if outcome_price < pending_signal.price else "LOSS"

                    # Log outcome
                    if logger:
                        logger.log_outcome(pending_signal, outcome_price, result)

                    # Feed outcome to adaptive modules
                    asset = collector.current_asset or ""
                    from datetime import datetime as _dt
                    _now = _dt.now()
                    session_filter.record_outcome(result)
                    otc_strategy.record_outcome(asset, result)
                    vol_expiry.record_expiry_outcome(
                        getattr(config, 'DEFAULT_EXPIRY_SECONDS', 60), result)

                    # Sound alert for outcome
                    sound.alert_outcome(result)

                pending_signal = None

            # ── Run analysis ──
            signal = None
            if current_candle_count >= config.MIN_CANDLES_FOR_ANALYSIS:
                if current_candle_count > last_candle_count:
                    signal = signal_engine.analyze()
                    last_candle_count = current_candle_count

                    if signal:
                        # ── ADVANCED FILTERS ──
                        passed = True
                        asset = collector.current_asset or ""

                        # Session filter
                        if session_filter.enabled and not session_filter.is_trading_allowed(asset):
                            print(f"  [Main] Session filter blocked signal for {asset}")
                            passed = False

                        # Correlation filter
                        if passed and corr_filter.enabled:
                            corr_result = corr_filter.check_correlation(asset, signal.direction)
                            if not corr_result["confirmed"]:
                                print(f"  [Main] Correlation filter blocked signal")
                                passed = False

                        # OTC strategy adjustments
                        if passed and otc_strategy.is_otc:
                            # Require higher score for OTC
                            adjusted_threshold = otc_strategy.adjust_signal_threshold(
                                config.SIGNAL_STRENGTH_THRESHOLD)
                            if signal.score < adjusted_threshold:
                                print(f"  [Main] OTC threshold blocked: {signal.score:.1f} < {adjusted_threshold:.1f}")
                                passed = False

                        if passed:
                            # Sound alert
                            sound.alert_signal(signal)

                            # Log signal
                            if logger:
                                logger.log_signal(signal, asset=asset)

                            # Update correlation data
                            if corr_filter.enabled:
                                corr_filter.update_pair_signal(
                                    asset, signal.direction,
                                    signal.score, signal.timestamp)

                            # Calculate dynamic expiry
                            expiry = getattr(config, 'DEFAULT_EXPIRY_SECONDS', 60)
                            if getattr(config, 'VOLATILITY_EXPIRY_ENABLED', True):
                                expiry = vol_expiry.get_optimal_expiry(
                                    candle_builder, primary_tf)

                            # ── AUTO TRADE ──
                            if auto_trader and auto_trader.enabled:
                                trade = auto_trader.execute_trade(
                                    signal, asset=asset, expiry_override=expiry)
                                if trade and logger:
                                    logger.log_trade(trade)

                            pending_signal = signal
                            pending_signal_candle = current_candle_count
                        else:
                            signal = None  # filtered out, don't display

            # ── Periodic analytics ──
            if analytics and time.time() - last_analytics_time > analytics_interval:
                last_analytics_time = time.time()
                try:
                    analytics.print_report()
                except Exception:
                    pass

            # ── Update display ──
            extra_info = {}
            extra_info["session"] = session_filter.get_current_session()
            extra_info["market_type"] = otc_strategy.market_type
            if getattr(config, 'VOLATILITY_EXPIRY_ENABLED', True):
                vol_info = vol_expiry.get_volatility_info(candle_builder)
                extra_info["volatility"] = vol_info.get("class", "?")
                extra_info["expiry"] = vol_info.get("expiry", 60)
            if auto_trader:
                extra_info["auto_trade"] = auto_trader.stats

            display_full_update(
                asset=collector.current_asset,
                candle_count=current_candle_count,
                tick_count=tick_count,
                candle_builder=candle_builder,
                signal=signal,
                signal_history=signal_engine.signals if signal_engine else [],
                live_price=collector.latest_price,
                timeframe=tf_label,
                win_stats=signal_engine.win_loss_stats if signal_engine else None,
                extra_info=extra_info,
            )

    except KeyboardInterrupt:
        print(f"\n\n[!] Bot stopped by user.")
        # Print final analytics
        if analytics:
            try:
                analytics.print_report()
            except Exception:
                pass
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Write session summary before exit
        if logger:
            try:
                logger.write_session_summary()
                summary = logger.get_session_summary()
                print(f"\n[SESSION] {summary.get('trades_executed', 0)} trades | "
                      f"WR: {summary.get('win_rate', 0):.1f}% | "
                      f"P&L: ${summary.get('total_pnl', 0):.2f}")
            except Exception:
                pass
        if config_watcher:
            config_watcher.stop()
        if reconnector:
            reconnector.stop()
        if collector:
            collector.stop()
        browser_mgr.close()
        print("[*] Browser closed. Goodbye!")


if __name__ == "__main__":
    main()
