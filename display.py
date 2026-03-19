"""Display module — formats and prints signals and indicator data to the console."""

import os
import time
from datetime import datetime

from colorama import Fore, Back, Style, init as colorama_init

import config
from signal_engine import Signal
from candle_builder import CandleBuilder

colorama_init()


def clear_screen():
    if config.CLEAR_CONSOLE:
        os.system("cls" if os.name == "nt" else "clear")


def print_header(asset: str, candle_count: int, tick_count: int,
                 timeframe: str = ""):
    """Print the bot header."""
    print(f"\n{Fore.CYAN}{'='*70}")
    print(f"   QUOTEX TRADING BOT — Signal Analyzer")
    print(f"{'='*70}{Style.RESET_ALL}")
    asset_str = asset or 'Detecting...'
    tf_str = f"  |  Timeframe: {Fore.MAGENTA}{timeframe}{Style.RESET_ALL}" if timeframe else ""
    print(f"  Asset: {Fore.YELLOW}{asset_str}{Style.RESET_ALL}{tf_str}")
    print(f"  Candles: {Fore.GREEN}{candle_count}{Style.RESET_ALL}  |  "
          f"Ticks: {Fore.GREEN}{tick_count}{Style.RESET_ALL}  |  "
          f"Time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{Fore.CYAN}{'-'*70}{Style.RESET_ALL}")


def print_current_price(price: float):
    """Print the current price."""
    print(f"\n  Current Price: {Fore.WHITE}{Back.BLUE} {price:.5f} {Style.RESET_ALL}")


def print_candle_countdown(seconds_remaining: int, fraction_elapsed: float,
                           timeframe: int, current_candle=None):
    """Print the candle forming countdown with a visual timer bar."""
    if timeframe <= 0:
        return

    # Time display
    mins, secs = divmod(seconds_remaining, 60)
    if mins > 0:
        time_str = f"{mins}:{secs:02d}"
    else:
        time_str = f"{secs}s"

    # Color based on urgency
    if fraction_elapsed >= 0.85:
        timer_color = Fore.RED
        pulse = " !!!"
    elif fraction_elapsed >= 0.65:
        timer_color = Fore.YELLOW
        pulse = " !"
    else:
        timer_color = Fore.GREEN
        pulse = ""

    # Visual countdown bar (fills as candle progresses)
    bar_len = 20
    filled = int(bar_len * fraction_elapsed)
    bar = "█" * filled + "░" * (bar_len - filled)

    # Current candle OHLC if available
    candle_info = ""
    if current_candle is not None:
        c_color = Fore.GREEN if current_candle.close >= current_candle.open else Fore.RED
        arrow = "▲" if current_candle.close >= current_candle.open else "▼"
        body_pct = 0.0
        if current_candle.total_range > 0:
            body_pct = (current_candle.body_size / current_candle.total_range) * 100
        candle_info = (f"  {c_color}{arrow} O:{current_candle.open:.5f} "
                       f"H:{current_candle.high:.5f} L:{current_candle.low:.5f} "
                       f"C:{current_candle.close:.5f}{Style.RESET_ALL}")

    print(f"\n  {Fore.CYAN}Candle Forming:{Style.RESET_ALL} "
          f"{timer_color}[{bar}] {time_str}{pulse}{Style.RESET_ALL} "
          f"({int(fraction_elapsed * 100)}%)")
    if candle_info:
        print(candle_info)


def print_signal(signal: Signal):
    """Print a trading signal with formatting."""
    if signal.direction == "BUY":
        color = Fore.GREEN
        arrow = "▲▲▲"
        bg = Back.GREEN
    else:
        color = Fore.RED
        arrow = "▼▼▼"
        bg = Back.RED

    strength_color = {
        "STRONG": Fore.WHITE + Back.MAGENTA,
        "MODERATE": Fore.YELLOW,
        "WEAK": Fore.WHITE,
    }.get(signal.strength, Fore.WHITE)

    quality_color = {
        "A": Fore.GREEN,
        "B": Fore.CYAN,
        "C": Fore.YELLOW,
        "D": Fore.RED,
    }.get(signal.quality, Fore.WHITE)

    print(f"\n  {bg}{Fore.WHITE} SIGNAL: {signal.direction} {arrow} {Style.RESET_ALL}")
    print(f"  {strength_color}Strength: {signal.strength} ({signal.score:.1f}/100){Style.RESET_ALL}"
          f"  |  {quality_color}Quality: {signal.quality}{Style.RESET_ALL}"
          f"  |  Confluence: {signal.confluence}/8"
          f"  |  MTF: {signal.mtf_agreement}/3")

    # Market regime
    regime_color = {
        "trending": Fore.GREEN,
        "ranging": Fore.YELLOW,
        "transitional": Fore.WHITE,
    }.get(signal.regime, Fore.WHITE)
    print(f"  {regime_color}Market: {signal.regime.upper()}{Style.RESET_ALL}"
          f"  |  Price: {signal.price:.5f}"
          f"  |  Time: {datetime.fromtimestamp(signal.timestamp).strftime('%H:%M:%S')}")

    if signal.reasons:
        print(f"\n  {Fore.YELLOW}Reasons:{Style.RESET_ALL}")
        for r in signal.reasons:
            bullet_color = Fore.GREEN if signal.direction == "BUY" else Fore.RED
            print(f"    {bullet_color}• {r}{Style.RESET_ALL}")


def print_indicator_details(signal: Signal):
    """Print detailed indicator values."""
    if not config.SHOW_INDICATOR_DETAILS or not signal.indicator_details:
        return

    print(f"\n  {Fore.CYAN}Indicator Details:{Style.RESET_ALL}")
    for name, value in signal.indicator_details.items():
        print(f"    {Fore.WHITE}{name:15s}{Style.RESET_ALL}: {value}")


def print_signal_history(signals: list[Signal]):
    """Print recent signal history."""
    if not signals:
        return

    print(f"\n  {Fore.CYAN}Signal History (last {len(signals)}):{Style.RESET_ALL}")
    for sig in signals[-10:]:
        t = datetime.fromtimestamp(sig.timestamp).strftime("%H:%M:%S")
        color = Fore.GREEN if sig.direction == "BUY" else Fore.RED
        q_color = {"A": Fore.GREEN, "B": Fore.CYAN, "C": Fore.YELLOW, "D": Fore.RED}.get(sig.quality, Fore.WHITE)
        print(f"    {t} | {color}{sig.direction:4s}{Style.RESET_ALL} | "
              f"{sig.strength:8s} | {q_color}{sig.quality}{Style.RESET_ALL} | "
              f"Score: {sig.score:.1f} | {sig.price:.5f}")


def print_waiting(candle_count: int, required: int):
    """Print waiting message while collecting data."""
    remaining = required - candle_count
    print(f"\n  {Fore.YELLOW}Collecting data... {candle_count}/{required} candles "
          f"({remaining} more needed){Style.RESET_ALL}")
    bar_len = 40
    filled = int(bar_len * candle_count / required)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"  [{Fore.GREEN}{bar}{Style.RESET_ALL}]")


def print_no_signal():
    """Print when analysis finds no clear signal."""
    print(f"\n  {Fore.WHITE}No high-quality signal — waiting for A/B grade setup{Style.RESET_ALL}")


def print_last_candle(candle):
    """Print the last completed candle."""
    if candle is None:
        return
    color = Fore.GREEN if candle.is_bullish else Fore.RED
    body_char = "▲" if candle.is_bullish else "▼"
    print(f"\n  Last Candle: {color}{body_char} O:{candle.open:.5f} H:{candle.high:.5f} "
          f"L:{candle.low:.5f} C:{candle.close:.5f}{Style.RESET_ALL}")


def print_footer():
    """Print footer."""
    print(f"\n{Fore.CYAN}{'-'*70}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Press Ctrl+C to stop the bot{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*70}{Style.RESET_ALL}\n")


def print_win_rate(win_stats: dict):
    """Print win rate statistics."""
    rate = win_stats.get("rate", -1)
    wins = win_stats.get("wins", 0)
    losses = win_stats.get("losses", 0)
    total = win_stats.get("total", 0)

    if total < 1:
        return

    if rate >= 70:
        color = Fore.GREEN
    elif rate >= 50:
        color = Fore.YELLOW
    else:
        color = Fore.RED

    print(f"\n  {Fore.CYAN}Win Rate:{Style.RESET_ALL} "
          f"{color}{rate:.1f}%{Style.RESET_ALL} "
          f"({Fore.GREEN}{wins}W{Style.RESET_ALL} / "
          f"{Fore.RED}{losses}L{Style.RESET_ALL} / {total} total)")


def print_advanced_status(extra_info: dict):
    """Print advanced module statuses (session, OTC, volatility, money, auto-trade)."""
    if not extra_info:
        return

    parts = []
    if "session" in extra_info:
        parts.append(f"Session: {Fore.MAGENTA}{extra_info['session']}{Style.RESET_ALL}")
    if "market_type" in extra_info:
        mt = extra_info['market_type']
        mt_color = Fore.YELLOW if mt == "OTC" else Fore.GREEN
        parts.append(f"Market: {mt_color}{mt}{Style.RESET_ALL}")
    if "volatility" in extra_info:
        parts.append(f"Vol: {Fore.CYAN}{extra_info['volatility']}{Style.RESET_ALL}")
    if "expiry" in extra_info:
        parts.append(f"Expiry: {extra_info['expiry']}s")
    if parts:
        print(f"  {' | '.join(parts)}")

    # Money management line
    money = extra_info.get("money", {})
    if money:
        bal = money.get('balance', 0)
        pnl = money.get('daily_pnl', 0)
        pnl_color = Fore.GREEN if pnl >= 0 else Fore.RED
        strat = money.get('strategy', '?')
        print(f"  Money: {Fore.CYAN}{strat.upper()}{Style.RESET_ALL} | "
              f"Bal: ${bal:.2f} | "
              f"Daily P&L: {pnl_color}${pnl:+.2f}{Style.RESET_ALL}")

    # Auto-trade stats
    at = extra_info.get("auto_trade", {})
    if at:
        total = at.get('total', 0)
        wins = at.get('wins', 0)
        losses = at.get('losses', 0)
        enabled = at.get('enabled', False)
        status_str = f"{Fore.GREEN}ON{Style.RESET_ALL}" if enabled else f"{Fore.RED}OFF{Style.RESET_ALL}"
        print(f"  Auto-Trade: {status_str} | "
              f"Trades: {total} ({Fore.GREEN}{wins}W{Style.RESET_ALL}/{Fore.RED}{losses}L{Style.RESET_ALL})")


def display_full_update(asset: str, candle_count: int, tick_count: int,
                        candle_builder: CandleBuilder,
                        signal: Signal | None,
                        signal_history: list[Signal],
                        live_price: float = 0.0,
                        timeframe: str = "",
                        win_stats: dict = None,
                        extra_info: dict = None):
    """Full screen update with all information."""
    clear_screen()
    print_header(asset, candle_count, tick_count, timeframe=timeframe)

    candles = candle_builder.candles
    if candles:
        print_last_candle(candles[-1])

    # Show live price from latest tick (real-time), fall back to candle close
    price = live_price if live_price > 0 else (candles[-1].close if candles else 0)
    if price > 0:
        print_current_price(price)

    # Candle countdown timer
    secs_remaining, frac_elapsed = candle_builder.get_countdown()
    print_candle_countdown(secs_remaining, frac_elapsed,
                           candle_builder.timeframe,
                           candle_builder.current_candle)

    if candle_count < config.MIN_CANDLES_FOR_ANALYSIS:
        print_waiting(candle_count, config.MIN_CANDLES_FOR_ANALYSIS)
    elif signal:
        print_signal(signal)
        print_indicator_details(signal)
    else:
        print_no_signal()

    if signal_history:
        print_signal_history(signal_history)

    if win_stats and isinstance(win_stats, dict):
        print_win_rate(win_stats)

    print_advanced_status(extra_info)

    print_footer()
