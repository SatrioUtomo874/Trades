#!/usr/bin/env python3
from __future__ import annotations

"""Volumatic v2.4.0 mirrored live engine.

Analysis: confirmed M15 Volumatic LEN40 bubble; BTC + final-side ALT H4 EMA9/21
and H1 EMA9/21 entry filters; M15 Supertrend ATR10 Factor3.
Original target is 3R, optionally extended to an unmitigated Volume Liquidity
pool up to 4R. The final trade mirrors the signal direction and swaps the
absolute original SL/TP levels. Those prices remain fixed after the fill.
Filled trades exit by fixed SL/TP or a confirmed inverse H1 EMA9/21 cross;
there is no Supertrend trailing or M15 opposite-bubble force close. An opposite
M15 source bubble cancels only an unfilled pending trace.

The main process owns Binance REST/private execution, WebSocket streams,
Telegram, PAPER/REAL ledger, scanner, logging, safety controls and persistence.
"""

import asyncio
import base64
import contextvars
import ctypes
import gc
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
from collections import deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_DOWN, ROUND_UP
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import requests
import numpy as np
from dotenv import load_dotenv
from websockets.exceptions import ConnectionClosed

try:
    from websockets.asyncio.client import connect as ws_connect
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Dependency 'websockets' belum terpasang. Tambahkan "
        "'websockets>=17,<18' ke requirements.txt lalu redeploy."
    ) from exc
except ImportError:
    try:
        from websockets import connect as ws_connect
    except ImportError as exc:
        raise RuntimeError("Library websockets tidak kompatibel; gunakan websockets>=17,<18.") from exc

import strategy as volumatic

# Fail fast on an incompatible/stale strategy module. try.py installs the exact
# STRATEGY_FILE as sys.modules["strategy"] before executing this engine.
if not isinstance(getattr(volumatic, "TIMEFRAME_MS", None), dict) or not {"M15", "H4"}.issubset(volumatic.TIMEFRAME_MS):
    raise RuntimeError("strategy module mismatch: TIMEFRAME_MS M15/H4 tidak tersedia. Pastikan try.py dan STRATEGY_FILE satu versi.")
if not isinstance(getattr(volumatic, "TIMEFRAME_INTERVALS", None), dict) or not {"M15", "H4"}.issubset(volumatic.TIMEFRAME_INTERVALS):
    raise RuntimeError("strategy module mismatch: TIMEFRAME_INTERVALS M15/H4 tidak tersedia.")
if str(getattr(volumatic, "STRATEGY_VERSION", "")) != "2.4.0":
    raise RuntimeError(
        "strategy module mismatch: dibutuhkan STRATEGY_VERSION 2.4.0 (M15 LEN40, BTC+ALT H4 EMA9/21, ST10x3). "
        "Sinkronkan main.py dan strategy.py."
    )
if (
    not callable(getattr(volumatic, "detect_backtest_signal", None))
    or not callable(getattr(volumatic, "h1_ema_filter_state", None))
    or not callable(getattr(volumatic, "ema_sma_seeded", None))
    or int(getattr(volumatic, "DEFAULT_TREND_LENGTH", 0)) != 40
    or tuple(getattr(volumatic, "DEFAULT_EMA_FILTER_LENGTH", ())) != (9, 21)
):
    raise RuntimeError("strategy module mismatch: API v2.4.0 / EMA9-21 mirror tidak lengkap.")

# ---------------------------------------------------------------------------
# Environment and runtime configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / "trades.env")
load_dotenv(BASE_DIR / ".env")

ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0") or "0")
GITHUB_TOKEN = (os.getenv("GITHUB_TOKEN") or "").strip()
REPO_NAME = (os.getenv("REPO_NAME") or "").strip()
GITHUB_BRANCH = (os.getenv("GITHUB_BRANCH") or "main").strip()
MAIN_FILE = "main.py"  # canonical runtime/source name; descriptive names are download labels only
BINANCE_API_KEY = (os.getenv("BINANCE_API_KEY") or "").strip()
BINANCE_API_SECRET = (os.getenv("BINANCE_API_SECRET") or "").strip()
TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()

TIMEZONE_NAME = "Asia/Jakarta"
TZ = ZoneInfo(TIMEZONE_NAME)
BINANCE_REST_BASE = "https://fapi.binance.com"
BINANCE_REAL_REST_BASE = "https://fapi.binance.com"
BINANCE_WS_BASE = "wss://fstream.binance.com/market/stream"
# Binance migrated USD-M streams to separated public/market/private routes in 2026.
BINANCE_PRIVATE_WS_BASE = "wss://fstream.binance.com/private/ws"
BINANCE_WS_API_BASE = "wss://ws-fapi.binance.com/ws-fapi/v1"
# Binance PAPER and REAL must use the VPS public IP directly. Ignore all
# proxy environment variables so every Binance REST/WebSocket request shares
# the same egress identity and IP-wide rate-limit/cooldown state.
BINANCE_PROXY_URL = ""
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "WS_PROXY", "WSS_PROXY"):
    os.environ.pop(_name, None)
    os.environ.pop(_name.lower(), None)
BINANCE_REQUEST_PROXIES = None
BINANCE_WS_PROXY_KWARGS = {}
BINANCE_EGRESS_ID = (os.getenv("BINANCE_EGRESS_ID") or "direct").strip() or "direct"
BINANCE_TRADING_MODE = "live"
REAL_EXECUTION_ENABLED = (os.getenv("REAL_EXECUTION_ENABLED", "1") or "1").strip().lower() not in {
    "0", "false", "off", "no", "disabled"
}
GITHUB_API = "https://api.github.com"
# IP cooldown markers are machine/egress-IP specific. Keep them local by default;
# enable GitHub sharing only when the process restarts behind the same public IP.
BINANCE_COOLDOWN_GITHUB_SYNC = (os.getenv("BINANCE_COOLDOWN_GITHUB_SYNC", "0") or "0").strip().lower() in {
    "1", "true", "yes", "on", "enabled"
}

HISTORY_TRADES_PATH = "data/trades.json"
HISTORY_EVENTS_PATH = "data/events.jsonl"
HISTORY_MARKDOWN_PATH = "data/trade_history.md"
NOTES_PATH = "data/notes.json"
SETUPS_PATH = "data/setups.json"
RUNTIME_SETTINGS_PATH = "data/runtime_settings.json"
BANNED_SYMBOLS_PATH = "data/banned_symbols.json"
REAL_GUARD_PATH = "data/real_equity_guard.json"
DEFERRED_COMMANDS_PATH = "data/deferred_commands.json"
BINANCE_COOLDOWN_PATH = "data/binance_cooldown_state.json"
SIGNAL_DEDUPE_PATH = "data/volumatic_signal_dedupe.json"
SIGNAL_DEDUPE_DB_NAME = "volumatic_signal_dedupe.sqlite3"

BINANCE_USER_STREAM_KEEPALIVE_SECONDS = 45 * 60
BINANCE_USER_STREAM_RETRY_SECONDS = 30.0
BINANCE_RECOVERY_NOTICE_INTERVAL_SECONDS = 60.0

HTTP_REQUEST_SECONDS = 20
GITHUB_REQUEST_SECONDS = 30
BINANCE_RECV_WINDOW = 5000
# Conservative per-IP pacing. PAPER and REAL share this VPS egress IP, so
# their public REST traffic is serialized through one shared limiter.
BINANCE_PUBLIC_REQUEST_SPACING_SECONDS = float(os.getenv("BINANCE_PUBLIC_REQUEST_SPACING_SECONDS", "0.75") or "0.75")
BINANCE_RATE_LIMIT_FALLBACK_SECONDS = 60
BINANCE_RATE_LIMIT_SAFETY_SECONDS = 60
BINANCE_BAN_418_SAFETY_SECONDS = 600  # extra quiet time after an IP ban (418); retrying early escalates the ban


def rate_limit_safety(status: Any) -> int:
    return BINANCE_BAN_418_SAFETY_SECONDS if int(status or 0) == 418 else BINANCE_RATE_LIMIT_SAFETY_SECONDS
BINANCE_RATE_LIMIT_PRIORITY_SAFETY_SECONDS = 60
BINANCE_BAN_FALLBACK_SECONDS = 120
REAL_PENDING_POLL_SECONDS = 5.0
REAL_RECONCILE_INTERVAL_SECONDS = 20.0
REAL_RECONCILE_WS_COVERED_SECONDS = 300.0  # private WS (ACCOUNT_UPDATE/ALGO_UPDATE) already reports fills/closes
H1_MS = 3_600_000
EMA_EXIT_INIT_RETRY_SECONDS = 30.0
EMA_EXIT_RECONCILE_SECONDS = 20.0
EMA_EXIT_UNKNOWN_RECHECK_SECONDS = 120.0
SIGNAL_TF = volumatic.SIGNAL_TIMEFRAME
SIGNAL_MS = int(volumatic.TIMEFRAME_MS[SIGNAL_TF])
SIGNAL_API = volumatic.TIMEFRAME_INTERVALS[SIGNAL_TF]
SIGNAL_STREAM = f"kline_{SIGNAL_API}"
TREND_API = volumatic.TIMEFRAME_INTERVALS[volumatic.TREND_TIMEFRAME]
TREND_MS = int(volumatic.TIMEFRAME_MS[volumatic.TREND_TIMEFRAME])
NO_SLTP = "NO_SLTP"
ENTRY_ORDER_TTL_SECONDS = 60 * 60  # legacy GTC uses order creation; v5 signal trace expiry comes from the signal
REAL_POSITION_SETTLE_SECONDS = 15.0  # grace window after a WebSocket fill before REST position reconciliation
POSITION_CACHE_MAX_AGE_SECONDS = 30.0
BALANCE_STALE_SECONDS = 60.0
WS_RECONNECT_MIN = 2
WS_RECONNECT_MAX = 60
PRICE_STALE_SECONDS = 15
HISTORY_REFRESH_SECONDS = 30
AUTOSTOP_CHECK_SECONDS = 5.0
AUTOSTOP_BALANCE_REFRESH_SECONDS = 60.0
AUTOSTOP_PERSIST_SECONDS = 60.0
STATS_REFRESH_SECONDS = 15.0  # Telegram dashboard refresh; uses local caches only
MEMORY_SOFT_LIMIT_MB = float(os.getenv("MEMORY_SOFT_LIMIT_MB", "360") or "360")

DEFAULT_MARGIN_USDT = Decimal(os.getenv("DEFAULT_MARGIN_USDT", "0.55") or "0.55")
DEFAULT_LEVERAGE = int(os.getenv("DEFAULT_LEVERAGE", "10") or "10")
SIM_START_BALANCE = Decimal(os.getenv("SIM_START_BALANCE", "100") or "100")
PAPER_TAKER_FEE = Decimal(os.getenv("PAPER_TAKER_FEE_PCT", "0.05") or "0.05") / Decimal("100")
CONFIG_AUTOSTOP = (os.getenv("AUTOSTOP_PERCENT") or "").strip()
# Fixed-margin sizing must stay close to the requested margin. Binance LOT_SIZE
# rounding that cannot fit inside this +/-5% band is rejected, never rounded up
# into a materially larger position. Market-fill slippage can still move final margin.
REAL_NOTIONAL_MIN_RATIO = Decimal("0.95")
REAL_NOTIONAL_MAX_RATIO = Decimal("1.05")
REAL_FEE_BUFFER = Decimal("0.001")


MARKET_ENTRY_PROTECTION_ATTEMPTS = 3
MARKET_ENTRY_MAX_PRESEND_ATTEMPTS = 3
LEVERAGE_CACHE_SECONDS = 900.0
QTY_FILTER_CODES = (-1013, -1111, -4004, -4005, -4164)
MAX_ACTIVE_TRADES = max(1, int(os.getenv("MAX_ACTIVE_TRADES", "10") or "10"))
SCAN_MAX_PAIRS_PER_CYCLE = 50
UNIVERSE_REFRESH_SECONDS = 60 * 60  # refresh symbol/filter metadata hourly; retain cache during recovery
SCAN_PAIR_DELAY_SECONDS = float(os.getenv("SCAN_PAIR_DELAY_SECONDS", "0.15") or "0.15")
SCAN_POLL_SECONDS = 2.0
# One-time scanner activation slots in Asia/Jakarta (WIB). 12:00 is an
# additional user-requested slot; the other six align with H4 closes.
SCAN_SCHEDULE_SLOTS = (
    ("1", "07:00"),
    ("2", "11:00"),
    ("3", "15:00"),
    ("4", "19:00"),
    ("5", "23:00"),
    ("6", "03:00"),
    ("7", "12:00"),
)
SCAN_SCHEDULE_BY_NUMBER = dict(SCAN_SCHEDULE_SLOTS)
MAINTENANCE_POLL_SECONDS = 2.0
# Base request remains 499 candles. _kline_history_limit() expands history only
# when /length is raised, capped below Binance USD-M per-request maximum.
KLINE_HISTORY = max(400, min(499, int(os.getenv("VOLUMATIC_KLINE_HISTORY", "499") or "499")))
# BTC is excluded from the ALT-coin scan universe, but is still fetched as the
# mandatory H4 EMA market-regime reference for every scan cycle.
BTC_EMA_FILTER_SYMBOL = "BTCUSDT"
# BTC and ETH are always excluded from the ALT-coin strategy universe; optional
# environment exclusions are additive and cannot re-enable either benchmark.
EXCLUDED_SYMBOLS = {"BTCUSDT", "ETHUSDT"} | {
    x.strip().upper() for x in (os.getenv("EXCLUDED_SYMBOLS", "") or "").split(",") if x.strip()
}
STRATEGY_PROFILE = "H4_CONFLUENCE_V1"

REAL_PRIORITY: contextvars.ContextVar[bool] = contextvars.ContextVar("real_priority", default=False)
REAL_EARLY: contextvars.ContextVar[bool] = contextvars.ContextVar("real_early", default=False)
FORCED_CLOSE_PRIORITY: contextvars.ContextVar[bool] = contextvars.ContextVar("forced_close_priority", default=False)
FC_ATR_PERIOD = 14
FC_ATR_MULTIPLIER = 2.5        # ATR(14) M1 live >= 2.5x rata-rata ATR(14) M1 koin itu -> mode waspada
FC_ATR_BASE_CANDLES = 60       # rata-rata ATR(14) dari 60 candle M1 closed terakhir
FC_ADVERSE_MOVE_PCT = 0.8      # close M5 bergerak >= 0.8% berlawanan arah posisi -> forced close
FC_ALERT_M5_CHECKS = 3         # waspada dicek pada 3 close M5 berturut-turut, lalu padam
FC_IDLE_KEEP_SECONDS = 600.0   # state koin dipertahankan 10 menit setelah tidak ada trade
FC_CONCURRENCY = 8
LOSS_CUT_ENABLED = True
LOSS_CUT_PCT = Decimal("10")   # floating <= -10% (gerak harga vs entry, sama seperti % di /stats) -> cut market
LOSS_CUT_REASON = "FORCED_CLOSE_LOSS_CUT"
MIRROR_ENTRY_AT_LEVEL = True   # trade mirror: entry hanya saat harga menyentuh level entry (konfirmasi), dari sisi mana pun
FC_MAX_PASSES = 3


class _NullAsyncLock:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *exc: Any) -> bool:
        return False


class _FcPair:
    def __init__(self) -> None:
        self.m1: deque = deque(maxlen=200)  # closed M1: (t, o, h, l, c)
        self.atr_hist: deque = deque(maxlen=FC_ATR_BASE_CANDLES + 1)
        self.atr_closed: float | None = None
        self.m5_open: tuple[int, float] | None = None
        self.alert = False
        self.ref = 0.0
        self.m5_t = 0
        self.checks = 0
        self.peak_ratio = 0.0
        self.last_ratio: float | None = None
        self.need_calm = False
        self.idle_since: float | None = None


_FC_NULL_LOCK = _NullAsyncLock()
FC_SEMAPHORE = asyncio.Semaphore(FC_CONCURRENCY)

if not ALLOWED_USER_ID:
    raise RuntimeError("ALLOWED_USER_ID belum diset.")
if not GITHUB_TOKEN:
    raise RuntimeError("GITHUB_TOKEN belum diset.")
if not REPO_NAME or "/" not in REPO_NAME:
    raise RuntimeError("REPO_NAME belum diset atau formatnya tidak valid.")

# ---------------------------------------------------------------------------
# Logging and common helpers
# ---------------------------------------------------------------------------
log = logging.getLogger("main.trading_engine")


def ema_filter_label(value: Any) -> str:
    """Stable label for single, dual, or disabled EMA filter mode."""
    try:
        return volumatic.format_ema_filter_length(value)
    except Exception:
        return "EMA CONFIG INVALID"


def ema_filter_values_label(value: Any, fast_value: Any, slow_value: Any = None) -> str:
    """Render the EMA values calculated from the latest fully closed H4 candle."""
    try:
        selected = volumatic.normalize_ema_filter_length(value)
    except Exception:
        return "EMA CONFIG INVALID"
    if selected is None:
        return "OFF"
    if isinstance(selected, tuple):
        fast_text = fmt_price(Decimal(str(fast_value))) if fast_value not in (None, "") else "WARMING UP"
        slow_text = fmt_price(Decimal(str(slow_value))) if slow_value not in (None, "") else "WARMING UP"
        return f"EMA{selected[0]}={fast_text} · EMA{selected[1]}={slow_text}"
    one_text = fmt_price(Decimal(str(fast_value))) if fast_value not in (None, "") else "WARMING UP"
    return f"EMA{selected}={one_text}"
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    log.addHandler(handler)
log.setLevel(logging.INFO)
log.propagate = False


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_local() -> datetime:
    return now_utc().astimezone(TZ)


def iso_utc(value: datetime | None = None) -> str:
    dt = value or now_utc()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def format_wib(value: datetime | None) -> str:
    if value is None:
        return "-"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(TZ).strftime("%d-%m-%Y %H:%M WIB")


def decimal_to_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def parse_decimal(value: Any) -> Decimal:
    try:
        number = Decimal(str(value).strip().replace(",", "."))
    except (InvalidOperation, AttributeError, TypeError) as exc:
        raise ValueError(f"Nilai desimal tidak valid: {value!r}") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("Nilai harus berupa angka positif.")
    return number


def parse_signed_decimal(value: Any) -> Decimal:
    try:
        number = Decimal(str(value).strip().replace(",", "."))
    except (InvalidOperation, AttributeError, TypeError) as exc:
        raise ValueError(f"Angka bertanda tidak valid: {value!r}") from exc
    if not number.is_finite():
        raise ValueError("Angka harus finite.")
    return number


def normalize_symbol(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "").upper().replace("/", "").replace("-", "").replace("_", ""))


def generate_trade_id(pair: str) -> str:
    return f"{pair}-{now_local():%Y%m%d-%H%M%S}-{uuid4().hex[:6].upper()}"


def generate_session_id() -> str:
    return f"{now_local():%Y%m%d-%H%M%S}-{uuid4().hex[:4].upper()}"


def duration_text(seconds: float | int | None) -> str:
    if seconds is None:
        return "-"
    total = max(0, int(seconds))
    days, total = divmod(total, 86400)
    hours, total = divmod(total, 3600)
    minutes, secs = divmod(total, 60)
    parts = []
    if days: parts.append(f"{days}h")
    if hours: parts.append(f"{hours}j")
    if minutes: parts.append(f"{minutes}m")
    if secs or not parts: parts.append(f"{secs}s")
    return " ".join(parts)


def fmt_price(value: Decimal | None) -> str:
    if value is None:
        return "-"
    try:
        return decimal_to_str(value.quantize(Decimal("0.0000000001"))) or "0"
    except InvalidOperation:
        return decimal_to_str(value) or "0"


def fmt_num(value: Any, digits: int = 2) -> str:
    try:
        return str(Decimal(str(value)).quantize(Decimal("1").scaleb(-digits)))
    except (InvalidOperation, ValueError, TypeError):
        return "-" if value is None else str(value)


def directional_reward_r(
    direction: str, entry: Decimal, target: Decimal, risk: Decimal
) -> Decimal | None:
    """Calculate the direction-adjusted reward multiple for a candidate TP."""
    if risk is None or risk <= 0:
        return None
    side = Decimal("1") if str(direction).upper() == "LONG" else (
        Decimal("-1") if str(direction).upper() == "SHORT" else Decimal("0")
    )
    if side == 0:
        return None
    value = ((target - entry) * side) / risk
    return value if value.is_finite() else None


def is_valid_liquidity_reward_r(
    value: Decimal | None,
    rr_min: Decimal = Decimal("3"),
    rr_max: Decimal = Decimal("5"),
) -> bool:
    """A liquidity TP must remain inside the trade's configured RR band."""
    if value is None:
        return False
    try:
        low, high = Decimal(str(rr_min)), Decimal(str(rr_max))
        return value.is_finite() and low.is_finite() and high.is_finite() and low <= value <= high
    except (InvalidOperation, TypeError, ValueError):
        return False


def as_decimal_number(value: Any, field_name: str = "nilai") -> Decimal:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} bukan angka yang valid.")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} bukan angka yang valid: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"{field_name} harus finite.")
    return result


def quantized_price(value: Decimal, tick_size: Decimal) -> Decimal:
    value, tick_size = as_decimal_number(value, "harga"), as_decimal_number(tick_size, "tick size")
    return value if tick_size <= 0 else (value / tick_size).to_integral_value(rounding=ROUND_DOWN) * tick_size


def quantized_price_ceiling(value: Decimal, tick_size: Decimal) -> Decimal:
    value, tick_size = as_decimal_number(value, "harga"), as_decimal_number(tick_size, "tick size")
    return value if tick_size <= 0 else (value / tick_size).to_integral_value(rounding=ROUND_UP) * tick_size


def round_step_down(value: Decimal, step: Decimal) -> Decimal:
    return value if step <= 0 else (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def round_step_up(value: Decimal, step: Decimal) -> Decimal:
    return value if step <= 0 else (value / step).to_integral_value(rounding=ROUND_CEILING) * step


def compute_minimum_order(
    entry: Decimal,
    leverage: int,
    filters: dict[str, Any],
    available_balance: Decimal | None = None,
    leverage_max_notional: Decimal | None = None,
) -> tuple[Decimal | None, Decimal | None, Decimal | None, str]:
    """Find the smallest exchange-valid LIMIT quantity and its initial margin.

    The minimum is derived from Binance LOT_SIZE (minQty/stepSize) and
    MIN_NOTIONAL/NOTIONAL filters. Leverage changes margin, not minimum
    order notional. No arbitrary percentage buffer is added to the quantity.
    """
    try:
        price = Decimal(str(entry))
        lev = Decimal(str(leverage))
        step = Decimal(str(filters.get("step_size") or "0"))
        min_qty = Decimal(str(filters.get("min_qty") or "0"))
        max_qty = Decimal(str(filters.get("max_qty") or "0"))
        min_notional = Decimal(str(filters.get("min_notional") or "0"))
        max_notional = Decimal(str(filters.get("max_notional") or "0"))
        min_price = Decimal(str(filters.get("min_price") or "0"))
        max_price = Decimal(str(filters.get("max_price") or "0"))
    except (InvalidOperation, TypeError, ValueError):
        return None, None, None, "INVALID_FILTER_NUMERIC"

    values = (price, lev, step, min_qty, max_qty, min_notional, max_notional, min_price, max_price)
    if not all(v.is_finite() for v in values):
        return None, None, None, "NON_FINITE_FILTER"
    if price <= 0 or lev < 1 or lev != lev.to_integral_value() or step <= 0:
        return None, None, None, "INVALID_INPUT_OR_STEP_SIZE"
    if min_price > 0 and price < min_price:
        return None, None, None, "PRICE_BELOW_EXCHANGE_MINIMUM"
    if max_price > 0 and price > max_price:
        return None, None, None, "PRICE_ABOVE_EXCHANGE_MAXIMUM"

    # The quantity must satisfy both LOT_SIZE and notional minimums. Round UP
    # to the next exchange step; rounding down can create an invalid order.
    required_qty = max(min_qty, step)
    if min_notional > 0:
        required_qty = max(required_qty, min_notional / price)
    quantity = round_step_up(required_qty, step)
    notional = quantity * price

    # Protect against decimal boundary effects and ensure all minimums pass.
    while min_notional > 0 and notional < min_notional:
        quantity += step
        notional = quantity * price

    caps = [v for v in (max_notional, leverage_max_notional) if v is not None and v > 0]
    effective_max_notional = min(caps) if caps else Decimal("0")
    if max_qty > 0 and quantity > max_qty:
        return None, None, None, "MINIMUM_QUANTITY_EXCEEDS_MAX_QTY"
    if effective_max_notional > 0 and notional > effective_max_notional:
        return None, None, None, "MINIMUM_NOTIONAL_EXCEEDS_LEVERAGE_OR_SYMBOL_CAP"

    margin = notional / lev
    if available_balance is not None:
        balance = Decimal(str(available_balance))
        if not balance.is_finite() or balance < 0:
            return None, None, None, "INVALID_AVAILABLE_BALANCE"
        if margin + notional * REAL_FEE_BUFFER > balance:
            return None, None, None, "INSUFFICIENT_AVAILABLE_BALANCE"
    return quantity, notional, margin, "OK"


def format_qty(qty: Decimal) -> str:
    return format(qty.normalize(), "f")


def parse_max_notional(response: Any) -> Decimal | None:
    raw = (response or {}).get("maxNotionalValue") if isinstance(response, dict) else None
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, TypeError):
        return None
    return value if value.is_finite() and value > 0 else None


def compute_quantity(entry: Decimal, margin: Decimal, leverage: int, filters: dict[str, Any], available_balance: Decimal | None = None) -> tuple[Decimal | None, str]:
    try:
        price, margin_d = Decimal(str(entry)), Decimal(str(margin))
        lev = Decimal(str(leverage))
    except (InvalidOperation, ValueError, TypeError):
        return None, "INVALID_NUMERIC_INPUT"
    if not all(x.is_finite() for x in (price, margin_d, lev)) or price <= 0 or margin_d <= 0 or lev < 1 or lev != lev.to_integral_value():
        return None, "INVALID_INPUT_RANGE"
    step = Decimal(str(filters.get("step_size") or "0"))
    min_qty = Decimal(str(filters.get("min_qty") or "0"))
    max_qty = Decimal(str(filters.get("max_qty") or "0"))
    min_notional = Decimal(str(filters.get("min_notional") or "0"))
    max_notional = Decimal(str(filters.get("max_notional") or "0"))
    if step <= 0:
        return None, "INVALID_STEP_SIZE"
    target = margin_d * lev
    lo = max(target * REAL_NOTIONAL_MIN_RATIO / price, min_qty)
    hi = target * REAL_NOTIONAL_MAX_RATIO / price
    if max_qty > 0: hi = min(hi, max_qty)
    if min_notional > 0: lo = max(lo, min_notional / price)
    if max_notional > 0: hi = min(hi, max_notional / price)
    lower = ((lo / step).to_integral_value(rounding=ROUND_CEILING)) * step
    upper = ((hi / step).to_integral_value(rounding=ROUND_DOWN)) * step
    if lower <= 0 or lower > upper:
        return None, "MARGIN_DEVIATION_OUT_OF_BOUND"
    target_qty = target / price
    candidates = {lower, upper, round_step_down(target_qty, step), ((target_qty / step).to_integral_value(rounding=ROUND_CEILING)) * step}
    valid = [q for q in candidates if lower <= q <= upper and q > 0 and (max_qty <= 0 or q <= max_qty)]
    if not valid:
        return None, "NO_VALID_QUANTITY"
    qty = min(valid, key=lambda q: abs(q * price - target))
    notional = qty * price
    if not (target * REAL_NOTIONAL_MIN_RATIO <= notional <= target * REAL_NOTIONAL_MAX_RATIO):
        return None, "MARGIN_DEVIATION_OUT_OF_BOUND"
    required_margin = notional / lev
    if available_balance is not None and required_margin + notional * REAL_FEE_BUFFER > available_balance:
        return None, "INSUFFICIENT_AVAILABLE_BALANCE"
    return qty, "OK"


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def release_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class TelegramErrorHandler(logging.Handler):
    def __init__(self, engine: "TradingEngine") -> None:
        super().__init__(level=logging.WARNING)
        self.engine = engine
        self.loop: asyncio.AbstractEventLoop | None = None

    def attach(self) -> None:
        try: self.loop = asyncio.get_running_loop()
        except RuntimeError: self.loop = None

    def emit(self, record: logging.LogRecord) -> None:
        if self.loop is None or "Gagal mengirim Telegram" in record.getMessage():
            return
        try:
            self.loop.call_soon_threadsafe(lambda: asyncio.create_task(self.engine._send_log_error_to_telegram(record)))
        except Exception:
            pass


@dataclass(slots=True)
class SymbolMeta:
    symbol: str
    status: str
    contract_type: str
    quote_asset: str
    tick_size: Decimal
    min_price: Decimal = Decimal("0")
    max_price: Decimal = Decimal("0")
    min_qty: Decimal = Decimal("0")
    max_qty: Decimal = Decimal("0")
    step_size: Decimal = Decimal("0")
    min_notional: Decimal = Decimal("0")
    max_notional: Decimal = Decimal("0")
    market_max_qty: Decimal = Decimal("0")
    quantity_precision: int = 0
    price_precision: int = 0


@dataclass(slots=True)
class PriceSnapshot:
    symbol: str
    price: Decimal
    event_time_ms: int
    received_at: datetime
    source: str = "WEBSOCKET"

    @property
    def age_seconds(self) -> float:
        return max(0.0, (now_utc() - self.received_at).total_seconds())

    @property
    def live(self) -> bool:
        return self.age_seconds <= PRICE_STALE_SECONDS


@dataclass(slots=True)
class Trade:
    trade_id: str
    session_id: str
    pair: str
    direction: str                    # LONG / SHORT
    timeframe: str
    trend_length: int
    signal: str                       # BLUE / RED
    signal_time: datetime
    bubble_price: Decimal
    signal_atr: Decimal | None
    reference_sl: Decimal | None      # M15 Supertrend line from confirmed signal candle
    entry: Decimal                    # v4: visual bubble-candle close retest target; legacy rows retain their saved entry
    expires_at: datetime              # v4: four-candle visual-marker trace expiry; legacy rows retain old deadline
    bubble_time: datetime | None = None  # M15 candle open on which the bubble formed
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    rr_target: Decimal = Decimal("3")  # legacy alias; always equals this trade's RR_MIN
    rr_min: Decimal = Decimal("3")
    rr_max: Decimal = Decimal("5")
    take_profit_source: str = "RR_MIN_BASE"
    take_profit_rr: Decimal = Decimal("3")
    liquidity_pool_price: Decimal | None = None
    liquidity_pool_timeframe: str | None = None
    supertrend_atr_length: int = volumatic.SUPERTREND_ATR_LENGTH
    supertrend_factor: float = volumatic.SUPERTREND_FACTOR
    sl_algo_id: int | None = None
    tp_algo_id: int | None = None
    # Older wider trailing stops are retained here until Binance confirms cancel.
    retired_sl_algo_orders: list[dict[str, Any]] = field(default_factory=list)
    sl_client_algo_id: str | None = None
    tp_client_algo_id: str | None = None
    sl_algo_status: str = "NOT_PLACED"
    tp_algo_status: str = "NOT_PLACED"
    protection_state: str = "NOT_REQUIRED"
    protection_error: str | None = None
    protection_warning_sent: bool = False
    protection_exit_reason: str | None = None
    sl_submit_ambiguous: bool = False
    tp_submit_ambiguous: bool = False
    signal_close_price: Decimal | None = None  # v4: close of the visual bubble candle; legacy field semantics are preserved
    ema_filter_length: int | tuple[int, int] | None = (9, 21)
    ema_filter_value: Decimal | None = None
    ema_filter_slow_value: Decimal | None = None
    ema_filter_passed: bool | None = None
    # Legacy EMA/H1 fields are retained only to deserialize and safely manage
    # pre-v4 filled positions; new v4 trades do not use these fields.
    ema_exit_fast_length: int | None = None
    ema_exit_slow_length: int | None = None
    ema_exit_config_source: str = "NOT_SET"
    # Legacy exit fields carry pre-v4 M15 forced-exit state so old filled
    # positions can finish under their original management after migration.
    ema_exit_state: str = "DISABLED"
    ema_exit_last_open_ms: int = 0
    ema_exit_last_fast: Decimal | None = None
    ema_exit_last_slow: Decimal | None = None
    ema_exit_last_close: Decimal | None = None
    # On an OFF->ON transition, closed candles at/before this boundary are
    # baseline only; they must not cause a delayed forced close.
    ema_exit_ignore_cross_until_ms: int = 0
    ema_exit_trigger_close_ms: int | None = None
    ema_exit_trigger_price: Decimal | None = None
    ema_exit_reason: str | None = None
    ema_exit_client_order_id: str | None = None
    ema_exit_order_id: int | None = None
    ema_exit_order_status: str = "NOT_SUBMITTED"
    ema_exit_attempts: int = 0
    ema_exit_last_error: str | None = None
    status: str = "PENDING"
    created_at: datetime = field(default_factory=now_utc)
    entry_order_created_at: datetime | None = None  # actual local/Binance MARKET dispatch timestamp
    entry_window_closes_at: datetime | None = None  # next M15 candle close; entry-window deadline
    filled_at: datetime | None = None
    closed_at: datetime | None = None
    fill_price: Decimal | None = None
    exit_price: Decimal | None = None
    result: str | None = None
    result_reason: str | None = None
    pnl_percent: Decimal | None = None
    pnl_usdt: Decimal | None = None
    initial_risk: Decimal | None = None
    realized_r: Decimal | None = None
    quantity: Decimal | None = None
    margin_usdt: Decimal = DEFAULT_MARGIN_USDT
    leverage: int = DEFAULT_LEVERAGE
    min_margin_mode: bool = False
    target_notional: Decimal | None = None
    actual_notional: Decimal | None = None
    real_enabled: bool = False
    real_state: str = "SIMULATION"
    position_side: str | None = None
    entry_order_id: int | None = None
    entry_client_order_id: str | None = None
    real_error: str | None = None
    # True when a POST may have reached Binance but its result was not confirmed.
    # Such an order is queried by clientOrderId and NEVER re-POSTed automatically.
    real_submit_ambiguous: bool = False
    last_real_check_monotonic: float = 0.0
    last_real_order_status_check: float = 0.0
    # Entry order may be partially filled while the remaining LIMIT is still open.
    entry_executed_qty: Decimal | None = None
    entry_order_status: str = "UNKNOWN"
    entry_order_terminal: bool = False
    pending_cancel_reason: str | None = None
    last_ws_event_key: str | None = None
    late_fill_during_api_cooldown: bool = False
    # Legacy field retained for safely reconciling pre-v3 GTC orders only.
    preserve_gtc_after_cooldown: bool = False
    # Live exchange snapshot adoption is not a local-history restore. It lets a
    # fresh /try session display/manage existing bot-created Binance exposure.
    exchange_adopted: bool = False
    exchange_adoption_source: str | None = None
    # In v4, real_intent means a future retest-touch MARKET request. Legacy
    # pending GTC orders are still deserialized/reconciled by their saved version.
    real_intent: bool = False
    entry_inflight: bool = False  # runtime-only single-flight guard; never persisted
    entry_triggered_at: datetime | None = None
    entry_trigger_price: Decimal | None = None
    strategy_version: str = volumatic.STRATEGY_VERSION
    entry_touch_armed: bool = False
    entry_cross_from: str = ""
    entry_touch_missed: bool = False
    trailing_last_close_ms: int = 0
    trailing_last_st: Decimal | None = None
    trailing_last_reason: str | None = None
    # A trailing STOP_MARKET POST may succeed even if the response is lost.
    # Persist its clientAlgoId/trigger so restart/retry performs lookup only and
    # never submits a duplicate stop with a new client ID.
    trailing_pending_algo_client_id: str | None = None
    trailing_pending_algo_trigger: Decimal | None = None
    # Durable cancel-confirm-replace state for Binance closePosition Algo SLs.
    # Binance rejects overlapping closePosition conditional orders (-4130), so
    # the previous stop must be confirmed terminal before a tighter one is sent.
    trailing_replace_phase: str | None = None
    trailing_replace_old_algo_id: int | None = None
    trailing_replace_old_client_id: str | None = None
    trailing_replace_old_trigger: Decimal | None = None
    trailing_replace_submit_ambiguous: bool = False
    trailing_conflict_warning_sent: bool = False
    # Exchange-adopted positions must have their live Algo orders inventoried
    # before the engine is allowed to install/replace a protective stop.
    exchange_algo_sync_complete: bool = False
    # TP shifts with every SL trail (same price delta); the target is persisted
    # until Binance confirms the new SL, then the TP Algo order is repriced.
    tp_follow_st: bool = False
    trailing_tp_target: Decimal | None = None
    mirror_trade: bool = False
    signal_direction: str | None = None
    mirror_stop_source: str | None = None

    @property
    def entry_side(self) -> str:
        return "BUY" if self.direction == "LONG" else "SELL"

    def to_record(self) -> dict[str, Any]:
        return {
            "trade_id": self.trade_id, "session_id": self.session_id,
            "pair": self.pair, "direction": self.direction,
            "timeframe": self.timeframe, "trend_length": self.trend_length,
            "signal": self.signal,
            "signal_time": iso_utc(self.signal_time),
            "bubble_time": iso_utc(self.bubble_time) if self.bubble_time else None,
            "bubble_price": decimal_to_str(self.bubble_price),
            "signal_atr": decimal_to_str(self.signal_atr),
            "reference_sl": decimal_to_str(self.reference_sl),
            "stop_loss": decimal_to_str(self.stop_loss), "take_profit": decimal_to_str(self.take_profit),
            "rr_target": decimal_to_str(self.rr_target),
            "rr_min": decimal_to_str(self.rr_min),
            "rr_max": decimal_to_str(self.rr_max),
            "take_profit_source": self.take_profit_source,
            "take_profit_rr": decimal_to_str(self.take_profit_rr),
            "liquidity_pool_price": decimal_to_str(self.liquidity_pool_price),
            "liquidity_pool_timeframe": self.liquidity_pool_timeframe,
            "supertrend_atr_length": self.supertrend_atr_length,
            "supertrend_factor": self.supertrend_factor,
            "sl_algo_id": self.sl_algo_id, "tp_algo_id": self.tp_algo_id,
            "retired_sl_algo_orders": list(self.retired_sl_algo_orders),
            "sl_client_algo_id": self.sl_client_algo_id, "tp_client_algo_id": self.tp_client_algo_id,
            "sl_algo_status": self.sl_algo_status, "tp_algo_status": self.tp_algo_status,
            "protection_state": self.protection_state, "protection_error": self.protection_error,
            "protection_warning_sent": self.protection_warning_sent,
            "protection_exit_reason": self.protection_exit_reason,
            "sl_submit_ambiguous": self.sl_submit_ambiguous, "tp_submit_ambiguous": self.tp_submit_ambiguous,
            "entry": decimal_to_str(self.entry), "signal_close_price": decimal_to_str(self.signal_close_price),
            "ema_filter_length": list(self.ema_filter_length) if isinstance(self.ema_filter_length, tuple) else self.ema_filter_length,
            "ema_filter_value": decimal_to_str(self.ema_filter_value),
            "ema_filter_slow_value": decimal_to_str(self.ema_filter_slow_value),
            "ema_filter_passed": self.ema_filter_passed,
            "ema_exit_fast_length": self.ema_exit_fast_length,
            "ema_exit_slow_length": self.ema_exit_slow_length,
            "ema_exit_config_source": self.ema_exit_config_source,
            "ema_exit_state": self.ema_exit_state,
            "ema_exit_last_open_ms": int(self.ema_exit_last_open_ms or 0),
            "ema_exit_last_fast": decimal_to_str(self.ema_exit_last_fast),
            "ema_exit_last_slow": decimal_to_str(self.ema_exit_last_slow),
            "ema_exit_last_close": decimal_to_str(self.ema_exit_last_close),
            "ema_exit_ignore_cross_until_ms": int(self.ema_exit_ignore_cross_until_ms or 0),
            "ema_exit_trigger_close_ms": self.ema_exit_trigger_close_ms,
            "ema_exit_trigger_price": decimal_to_str(self.ema_exit_trigger_price),
            "ema_exit_reason": self.ema_exit_reason,
            "ema_exit_client_order_id": self.ema_exit_client_order_id,
            "ema_exit_order_id": self.ema_exit_order_id,
            "ema_exit_order_status": self.ema_exit_order_status,
            "ema_exit_attempts": int(self.ema_exit_attempts or 0),
            "ema_exit_last_error": self.ema_exit_last_error,
            "expires_at": iso_utc(self.expires_at),
            "status": self.status, "created_at": iso_utc(self.created_at),
            "entry_order_created_at": iso_utc(self.entry_order_created_at) if self.entry_order_created_at else None,
            "entry_window_closes_at": iso_utc(self.entry_window_closes_at) if self.entry_window_closes_at else None,
            "filled_at": iso_utc(self.filled_at) if self.filled_at else None,
            "closed_at": iso_utc(self.closed_at) if self.closed_at else None,
            "fill_price": decimal_to_str(self.fill_price), "exit_price": decimal_to_str(self.exit_price),
            "result": self.result, "result_reason": self.result_reason,
            "pnl_percent": decimal_to_str(self.pnl_percent), "pnl_usdt": decimal_to_str(self.pnl_usdt),
            "initial_risk": decimal_to_str(self.initial_risk), "realized_r": decimal_to_str(self.realized_r),
            "quantity": decimal_to_str(self.quantity), "margin_usdt": decimal_to_str(self.margin_usdt),
            "leverage": self.leverage, "min_margin_mode": self.min_margin_mode,
            "target_notional": decimal_to_str(self.target_notional),
            "actual_notional": decimal_to_str(self.actual_notional), "real_enabled": self.real_enabled,
            "real_state": self.real_state, "position_side": self.position_side,
            "entry_order_id": self.entry_order_id, "entry_client_order_id": self.entry_client_order_id,
            "real_error": self.real_error,
            "real_submit_ambiguous": self.real_submit_ambiguous,
            "entry_executed_qty": decimal_to_str(self.entry_executed_qty),
            "entry_order_status": self.entry_order_status,
            "entry_order_terminal": self.entry_order_terminal,
            "pending_cancel_reason": self.pending_cancel_reason,
            "last_ws_event_key": self.last_ws_event_key,
            "late_fill_during_api_cooldown": self.late_fill_during_api_cooldown,
            "preserve_gtc_after_cooldown": self.preserve_gtc_after_cooldown,
            "exchange_adopted": self.exchange_adopted,
            "exchange_adoption_source": self.exchange_adoption_source,
            "real_intent": self.real_intent,
            "entry_triggered_at": iso_utc(self.entry_triggered_at) if self.entry_triggered_at else None,
            "entry_trigger_price": decimal_to_str(self.entry_trigger_price),
            "strategy_name": volumatic.STRATEGY_NAME, "strategy_version": self.strategy_version,
            "entry_touch_armed": bool(self.entry_touch_armed),
            "entry_cross_from": str(self.entry_cross_from or ""),
            "entry_touch_missed": bool(self.entry_touch_missed),
            "trailing_last_close_ms": int(self.trailing_last_close_ms or 0),
            "trailing_last_st": decimal_to_str(self.trailing_last_st),
            "trailing_last_reason": self.trailing_last_reason,
            "trailing_pending_algo_client_id": self.trailing_pending_algo_client_id,
            "trailing_pending_algo_trigger": decimal_to_str(self.trailing_pending_algo_trigger),
            "trailing_replace_phase": self.trailing_replace_phase,
            "trailing_replace_old_algo_id": self.trailing_replace_old_algo_id,
            "trailing_replace_old_client_id": self.trailing_replace_old_client_id,
            "trailing_replace_old_trigger": decimal_to_str(self.trailing_replace_old_trigger),
            "trailing_replace_submit_ambiguous": bool(self.trailing_replace_submit_ambiguous),
            "trailing_conflict_warning_sent": bool(self.trailing_conflict_warning_sent),
            "tp_follow_st": bool(self.tp_follow_st),
            "trailing_tp_target": decimal_to_str(self.trailing_tp_target),
            "mirror_trade": bool(self.mirror_trade),
            "signal_direction": self.signal_direction,
            "mirror_stop_source": self.mirror_stop_source,
            "exchange_algo_sync_complete": bool(self.exchange_algo_sync_complete),
            "entry_reason": f"M15 Volumatic LEN{self.trend_length} confirmed bubble, BTC + ALT H4 EMA9/21 and H1 EMA9/21 filters; mirrored direction with absolute SL/TP swapped; fixed exits plus inverse H1 EMA9/21 cross",
            "price_exp_reason": (
                "Unfilled local entry watch expires 1 hour after the M15 bubble candle formed; an opposite bubble cancels the trace."
            ),
        }

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> "Trade":
        def dec(key: str, default: Decimal | None = None) -> Decimal | None:
            value = row.get(key)
            if value in (None, ""):
                return default
            try:
                result = Decimal(str(value))
                return result if result.is_finite() else default
            except (InvalidOperation, ValueError):
                return default
        signal_time = parse_iso(row.get("signal_time") or row.get("created_at")) or now_utc()
        saved_bubble_time = parse_iso(row.get("bubble_time"))
        if saved_bubble_time is None and str(row.get("timeframe") or "M15").upper() == "M15":
            # Older M15 records stored signal_time at candle close. The bubble
            # itself was formed at the prior/open timestamp, one M15 interval earlier.
            saved_bubble_time = signal_time - timedelta(milliseconds=volumatic.TIMEFRAME_MS["M15"])
        try:
            saved_trend_length = volumatic.normalize_trend_length(row.get("trend_length", volumatic.DEFAULT_TREND_LENGTH))
        except (TypeError, ValueError):
            saved_trend_length = volumatic.DEFAULT_TREND_LENGTH
        try:
            saved_supertrend_atr_length = volumatic.normalize_supertrend_atr_length(
                row.get("supertrend_atr_length", volumatic.SUPERTREND_ATR_LENGTH)
            )
        except (TypeError, ValueError):
            saved_supertrend_atr_length = volumatic.SUPERTREND_ATR_LENGTH
        try:
            saved_supertrend_factor = volumatic.normalize_supertrend_factor(
                row.get("supertrend_factor", volumatic.SUPERTREND_FACTOR)
            )
        except (TypeError, ValueError):
            saved_supertrend_factor = volumatic.SUPERTREND_FACTOR
        saved_created_at = parse_iso(row.get("created_at")) or signal_time
        saved_entry_window_closes_at = parse_iso(row.get("entry_window_closes_at"))
        if saved_entry_window_closes_at is None and str(row.get("timeframe") or "M15").upper() == "M15":
            saved_entry_window_closes_at = signal_time + timedelta(milliseconds=volumatic.TIMEFRAME_MS["M15"])
        saved_real_enabled = bool(row.get("real_enabled"))
        saved_real_state = str(row.get("real_state") or ("REAL_PENDING" if saved_real_enabled else "SIMULATION")).upper()
        saved_retired_sl_orders: list[dict[str, Any]] = []
        raw_retired_sl_orders = row.get("retired_sl_algo_orders")
        if isinstance(raw_retired_sl_orders, list):
            for item in raw_retired_sl_orders[:100]:
                if not isinstance(item, dict):
                    continue
                raw_algo_id = item.get("algo_id")
                try:
                    parsed_algo_id = int(raw_algo_id) if raw_algo_id not in (None, "") else None
                except (TypeError, ValueError, OverflowError):
                    parsed_algo_id = None
                parsed_client_id = str(item.get("client_id") or "").strip()
                if parsed_algo_id is not None or parsed_client_id:
                    saved_retired_sl_orders.append({
                        "algo_id": parsed_algo_id, "client_id": parsed_client_id,
                    })
        try:
            saved_ema_filter_length = volumatic.normalize_ema_filter_length(row.get("ema_filter_length"))
        except (TypeError, ValueError):
            saved_ema_filter_length = None

        def saved_positive_period(key: str) -> int | None:
            raw = row.get(key)
            if raw in (None, ""):
                return None
            try:
                value = int(raw)
            except (TypeError, ValueError, OverflowError):
                return None
            return value if value > 0 and str(raw).strip() in {str(value), f"+{value}"} else None

        saved_h1_fast = saved_positive_period("ema_exit_fast_length")
        saved_h1_slow = saved_positive_period("ema_exit_slow_length")
        if saved_h1_fast is None or saved_h1_slow is None:
            if isinstance(saved_ema_filter_length, tuple):
                saved_h1_fast, saved_h1_slow = saved_ema_filter_length
        saved_h1_source = str(row.get("ema_exit_config_source") or "").strip()
        if not saved_h1_source:
            saved_h1_source = "LEGACY_TRADE_EMA_PAIR" if saved_h1_fast and saved_h1_slow else "NO_DUAL_EMA_SNAPSHOT"
        saved_entry_order_created_at = parse_iso(row.get("entry_order_created_at"))
        # Backward compatibility for records written before entry_order_created_at existed.
        # Local M15 traces use bubble_time as their expiry anchor; exchange-side
        # GTC orders retain the legacy order-creation-based timeout below.
        if saved_entry_order_created_at is None:
            has_submitted_order = bool(row.get("entry_order_id") or row.get("entry_client_order_id"))
            if not saved_real_enabled or (saved_real_state != "REAL_PREPARED" and has_submitted_order):
                saved_entry_order_created_at = saved_created_at
        if str(row.get("timeframe") or "M15").upper() == "M15" and not saved_real_enabled and saved_bubble_time is not None:
            saved_expiry = saved_bubble_time + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS)
        else:
            saved_expiry = (
                saved_entry_order_created_at + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS)
                if saved_entry_order_created_at else
                (parse_iso(row.get("expires_at")) or saved_created_at + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS))
            )
        return cls(
            trade_id=str(row.get("trade_id") or generate_trade_id(str(row.get("pair") or "UNKNOWN"))),
            session_id=str(row.get("session_id") or "RECOVERED"),
            pair=normalize_symbol(str(row.get("pair") or "")),
            direction=str(row.get("direction") or "LONG").upper(),
            timeframe=str(row.get("timeframe") or "M15").upper(),
            trend_length=saved_trend_length,
            signal=str(row.get("signal") or ("BLUE" if str(row.get("direction")).upper() == "LONG" else "RED")).upper(),
            signal_time=signal_time, bubble_time=saved_bubble_time,
            bubble_price=dec("bubble_price", dec("entry", Decimal("0"))) or Decimal("0"),
            signal_atr=dec("signal_atr"), reference_sl=dec("reference_sl"),
            stop_loss=dec("stop_loss", dec("reference_sl")), take_profit=dec("take_profit"),
            rr_target=dec("rr_target", dec("rr_min", Decimal("3"))) or Decimal("3"),
            rr_min=dec("rr_min", dec("rr_target", Decimal("3"))) or Decimal("3"),
            rr_max=dec("rr_max", Decimal("4")) or Decimal("4"),
            take_profit_source=str(row.get("take_profit_source") or "RR_MIN_BASE").upper(),
            take_profit_rr=dec("take_profit_rr", dec("rr_min", Decimal("3"))) or Decimal("3"),
            liquidity_pool_price=dec("liquidity_pool_price"),
            liquidity_pool_timeframe=(str(row.get("liquidity_pool_timeframe") or "").upper() or None),
            supertrend_atr_length=saved_supertrend_atr_length,
            supertrend_factor=saved_supertrend_factor,
            sl_algo_id=int(row["sl_algo_id"]) if row.get("sl_algo_id") not in (None, "") else None,
            tp_algo_id=int(row["tp_algo_id"]) if row.get("tp_algo_id") not in (None, "") else None,
            retired_sl_algo_orders=saved_retired_sl_orders,
            sl_client_algo_id=row.get("sl_client_algo_id"), tp_client_algo_id=row.get("tp_client_algo_id"),
            sl_algo_status=str(row.get("sl_algo_status") or "NOT_PLACED"),
            tp_algo_status=str(row.get("tp_algo_status") or "NOT_PLACED"),
            protection_state=str(row.get("protection_state") or "NOT_REQUIRED"),
            protection_error=row.get("protection_error"),
            protection_warning_sent=bool(row.get("protection_warning_sent", False)),
            protection_exit_reason=row.get("protection_exit_reason"),
            sl_submit_ambiguous=bool(row.get("sl_submit_ambiguous", False)),
            tp_submit_ambiguous=bool(row.get("tp_submit_ambiguous", False)),
            entry=dec("entry", Decimal("0")) or Decimal("0"),
            expires_at=saved_expiry,
            status=str(row.get("status") or "PENDING").upper(),
            created_at=saved_created_at,
            entry_order_created_at=saved_entry_order_created_at,
            entry_window_closes_at=saved_entry_window_closes_at,
            filled_at=parse_iso(row.get("filled_at")), closed_at=parse_iso(row.get("closed_at")),
            fill_price=dec("fill_price"), exit_price=dec("exit_price"),
            result=row.get("result"), result_reason=row.get("result_reason"),
            pnl_percent=dec("pnl_percent"), pnl_usdt=dec("pnl_usdt"),
            initial_risk=dec("initial_risk"), realized_r=dec("realized_r"),
            quantity=dec("quantity"), margin_usdt=dec("margin_usdt", DEFAULT_MARGIN_USDT) or DEFAULT_MARGIN_USDT,
            leverage=int(row.get("leverage") or DEFAULT_LEVERAGE),
            min_margin_mode=bool(row.get("min_margin_mode", False)),
            target_notional=dec("target_notional"),
            actual_notional=dec("actual_notional"), real_enabled=bool(row.get("real_enabled")),
            real_state=str(row.get("real_state") or ("REAL_PENDING" if row.get("real_enabled") else "SIMULATION")),
            position_side=row.get("position_side"),
            entry_order_id=int(row["entry_order_id"]) if row.get("entry_order_id") not in (None, "") else None,
            entry_client_order_id=row.get("entry_client_order_id"), real_error=row.get("real_error"),
            real_submit_ambiguous=bool(row.get("real_submit_ambiguous", False)),
            signal_close_price=dec("signal_close_price", dec("entry", Decimal("0"))),
            ema_filter_length=saved_ema_filter_length,
            ema_filter_value=dec("ema_filter_value"),
            ema_filter_slow_value=dec("ema_filter_slow_value"),
            ema_filter_passed=(bool(row.get("ema_filter_passed")) if row.get("ema_filter_passed") is not None else None),
            ema_exit_fast_length=saved_h1_fast,
            ema_exit_slow_length=saved_h1_slow,
            ema_exit_config_source=saved_h1_source,
            ema_exit_state=str(row.get("ema_exit_state") or "UNINITIALIZED").upper(),
            ema_exit_last_open_ms=max(0, int(row.get("ema_exit_last_open_ms") or 0)),
            ema_exit_last_fast=dec("ema_exit_last_fast"),
            ema_exit_last_slow=dec("ema_exit_last_slow"),
            ema_exit_last_close=dec("ema_exit_last_close"),
            ema_exit_ignore_cross_until_ms=max(0, int(row.get("ema_exit_ignore_cross_until_ms") or 0)),
            ema_exit_trigger_close_ms=(int(row["ema_exit_trigger_close_ms"]) if row.get("ema_exit_trigger_close_ms") not in (None, "") else None),
            ema_exit_trigger_price=dec("ema_exit_trigger_price"),
            ema_exit_reason=row.get("ema_exit_reason"),
            ema_exit_client_order_id=row.get("ema_exit_client_order_id"),
            ema_exit_order_id=(int(row["ema_exit_order_id"]) if row.get("ema_exit_order_id") not in (None, "") else None),
            ema_exit_order_status=str(row.get("ema_exit_order_status") or "NOT_SUBMITTED").upper(),
            ema_exit_attempts=max(0, int(row.get("ema_exit_attempts") or 0)),
            ema_exit_last_error=row.get("ema_exit_last_error"),
            entry_executed_qty=dec("entry_executed_qty"),
            entry_order_status=str(row.get("entry_order_status") or "UNKNOWN").upper(),
            entry_order_terminal=bool(row.get("entry_order_terminal", False)),
            pending_cancel_reason=row.get("pending_cancel_reason"),
            last_ws_event_key=row.get("last_ws_event_key"),
            late_fill_during_api_cooldown=bool(row.get("late_fill_during_api_cooldown", False)),
            preserve_gtc_after_cooldown=bool(row.get("preserve_gtc_after_cooldown", False)),
            exchange_adopted=bool(row.get("exchange_adopted", False)),
            exchange_adoption_source=row.get("exchange_adoption_source"),
            real_intent=bool(row.get("real_intent", False)),
            entry_triggered_at=parse_iso(row.get("entry_triggered_at")),
            entry_trigger_price=dec("entry_trigger_price"),
            strategy_version=str(row.get("strategy_version") or "3.0.0"),
            entry_touch_armed=bool(row.get("entry_touch_armed", False)),
            entry_cross_from=str(row.get("entry_cross_from") or ""),
            entry_touch_missed=bool(row.get("entry_touch_missed", False)),
            trailing_last_close_ms=max(0, int(row.get("trailing_last_close_ms") or 0)),
            trailing_last_st=dec("trailing_last_st"),
            trailing_last_reason=(str(row.get("trailing_last_reason"))[:160] if row.get("trailing_last_reason") else None),
            trailing_pending_algo_client_id=(str(row.get("trailing_pending_algo_client_id") or "").strip() or None),
            trailing_pending_algo_trigger=dec("trailing_pending_algo_trigger"),
            trailing_replace_phase=(str(row.get("trailing_replace_phase") or "").strip().upper() or None),
            trailing_replace_old_algo_id=(int(row["trailing_replace_old_algo_id"]) if row.get("trailing_replace_old_algo_id") not in (None, "") else None),
            trailing_replace_old_client_id=(str(row.get("trailing_replace_old_client_id") or "").strip() or None),
            trailing_replace_old_trigger=dec("trailing_replace_old_trigger"),
            trailing_replace_submit_ambiguous=bool(row.get("trailing_replace_submit_ambiguous", False)),
            trailing_conflict_warning_sent=bool(row.get("trailing_conflict_warning_sent", False)),
            exchange_algo_sync_complete=bool(row.get("exchange_algo_sync_complete", False)),
            tp_follow_st=bool(row.get("tp_follow_st", False)),
            mirror_trade=bool(row.get("mirror_trade", False)),
            signal_direction=(str(row.get("signal_direction") or "").upper() or None),
            mirror_stop_source=(str(row.get("mirror_stop_source") or "").strip() or None),
            trailing_tp_target=dec("trailing_tp_target"),
        )


# ============================================================
# BINANCE REST MARKET DATA
# ============================================================

BINANCE_IP_WEIGHT_LIMIT = 2400
# Bobot per endpoint (estimasi dari dokumentasi Binance; default 1).
ENDPOINT_WEIGHTS = {
    "/fapi/v1/ticker/24hr": 40,
    "/fapi/v2/positionRisk": 5,
    "/fapi/v3/balance": 5,
    "/fapi/v2/account": 5,
    "/fapi/v1/accountConfig": 5,
    "/fapi/v1/openAlgoOrders": 1,
    "/fapi/v1/klines": 2,  # fallback; estimator below accounts for the requested limit
    "/fapi/v1/exchangeInfo": 1,
    "/fapi/v1/time": 1,
    "/fapi/v2/ticker/price": 1,
}


def estimate_request_weight(path: str, params: dict[str, Any] | None = None) -> int:
    """Best local estimate; Binance response header remains authoritative."""
    params = params or {}
    if path == "/fapi/v1/klines":
        try:
            limit = int(params.get("limit", 500) or 500)
        except (TypeError, ValueError):
            limit = 500
        if limit < 100:
            return 1
        if limit < 500:
            return 2
        if limit <= 1000:
            return 5
        return 10
    if path == "/fapi/v1/ticker/24hr" and params.get("symbol"):
        return 1
    if path == "/fapi/v2/positionRisk" and not params.get("symbol"):
        return 10
    return max(1, int(ENDPOINT_WEIGHTS.get(path, 1)))


def parse_ban_until_ms(text: Any) -> int | None:
    match = re.search(r"banned until (\d{10,13})", str(text or ""), re.IGNORECASE)
    if match is None:
        return None
    value = int(match.group(1))
    return value * 1000 if value < 10**11 else value


def rate_limit_wait(response: Any, offset_ms: int = 0) -> tuple[float, bool]:
    """Detik tunggu dari Retry-After dan/atau 'banned until' (ambil yang terpanjang)."""
    retry: float | None = None
    try:
        retry = max(0.0, float(response.headers.get("Retry-After") or ""))
    except (TypeError, ValueError):
        retry = None
    ban_ms = parse_ban_until_ms(getattr(response, "text", ""))
    if ban_ms is not None:
        ban_s = max(0.0, ban_ms / 1000.0 - (time.time() + offset_ms / 1000.0))
        retry = ban_s if retry is None else max(retry, ban_s)
    if retry is not None:
        return retry, True
    status = getattr(response, "status_code", 0)
    return float(BINANCE_BAN_FALLBACK_SECONDS if status == 418 else BINANCE_RATE_LIMIT_FALLBACK_SECONDS), False


# ---------------------------------------------------------------------------
# Legacy proxy-routing helpers; current PAPER and REAL routes are VPS DIRECT only.
# ---------------------------------------------------------------------------
def _env_flag(name: str, default: str = "1") -> bool:
    return (os.getenv(name, default) or default).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _env_number(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(os.getenv(name, str(default)) or default)
    except (TypeError, ValueError):
        value = float(default)
    return min(high, max(low, value))


PROXY_AUTO_FAILOVER = _env_flag("PROXY_AUTO_FAILOVER", "1")
# ProxyScrape free-list API v4 (no key). Override with PROXYSCRAPE_API_URL; the
# URL may also return `ip:port`, `scheme://ip:port` or JSON {"proxies": [...]}.
PROXYSCRAPE_API_URL = (os.getenv("PROXYSCRAPE_API_URL") or (
    "https://api.proxyscrape.com/v4/free-proxy-list/get"
    "?request=display_proxies&protocol=http&proxy_format=ipport&format=text&timeout=10000"
)).strip()
PROXYSCRAPE_MIRROR_URLS = tuple(
    item.strip() for item in (os.getenv("PROXYSCRAPE_MIRROR_URLS") or (
        "https://cdn.jsdelivr.net/gh/proxyscrape/free-proxy-list@main/proxies/protocols/https/data.txt,"
        "https://cdn.jsdelivr.net/gh/proxyscrape/free-proxy-list@main/proxies/protocols/http/data.txt"
    )).split(",") if item.strip()
)
PROXY_POOL_SIZE = int(_env_number("PROXY_POOL_SIZE", 3, 1, 10))
PROXY_MAX_CANDIDATES = int(_env_number("PROXY_MAX_CANDIDATES", 400, 10, 3000))
PROXY_TEST_TIMEOUT_SECONDS = _env_number("PROXY_TEST_TIMEOUT_SECONDS", 6.0, 2.0, 30.0)
PROXY_HEALTH_SAMPLES = int(_env_number("PROXY_HEALTH_SAMPLES", 3, 1, 5))
PROXY_HEALTH_MAX_LATENCY_MS = _env_number("PROXY_HEALTH_MAX_LATENCY_MS", 3000.0, 250.0, 30000.0)
PROXY_PREFLIGHT_MAX_AUTO_SWITCHES = int(_env_number("PROXY_PREFLIGHT_MAX_AUTO_SWITCHES", 6, 1, 20))
PROXY_TEST_CONCURRENCY = int(_env_number("PROXY_TEST_CONCURRENCY", 40, 1, 150))
PROXY_FAIL_THRESHOLD = int(_env_number("PROXY_FAIL_THRESHOLD", 3, 1, 20))
PROXY_BLACKLIST_SECONDS = _env_number("PROXY_BLACKLIST_SECONDS", 1800.0, 60.0, 86400.0)
PROXY_HOME_CHECK_SECONDS = _env_number("PROXY_HOME_CHECK_SECONDS", 120.0, 30.0, 3600.0)
PROXY_REFETCH_MIN_SECONDS = _env_number("PROXY_REFETCH_MIN_SECONDS", 45.0, 10.0, 900.0)
# 418 (explicit IP ban) and 451 (restricted location) always trigger a switch.
# A plain 429 switches only when Binance's own Retry-After / "banned until"
# duration is strictly greater than five minutes (bot safety padding is excluded).
PROXY_SWITCH_MIN_COOLDOWN_SECONDS = 300.0
BINANCE_POSITION_SYNC_TIMEOUT_SECONDS = 10.0


def mask_proxy_url(url: str | None) -> str:
    """Never print proxy credentials: scheme://***@host:port."""
    if not url:
        return "DIRECT"
    try:
        parts = urlsplit(url)
        auth = "***@" if (parts.username or parts.password) else ""
        return f"{parts.scheme or 'http'}://{auth}{parts.hostname or '?'}:{parts.port or ''}".rstrip(":")
    except Exception:
        return "proxy:?"


def parse_proxy_list(text: str, limit: int = 5000) -> list[str]:
    """Parse ProxyScrape text/JSON into unique http(s) proxy URLs."""
    found: list[str] = []
    seen: set[str] = set()

    def add(raw: Any) -> None:
        value = str(raw or "").strip()
        if not value or len(value) > 200:
            return
        if "://" not in value:
            value = f"http://{value}"
        try:
            parts = urlsplit(value)
            port = parts.port
        except ValueError:
            return
        if parts.scheme not in {"http", "https"} or not parts.hostname or not port or not 1 <= port <= 65535:
            return  # SOCKS is not supported by requests/websockets proxy settings here
        if not re.fullmatch(r"[A-Za-z0-9.\-]+", parts.hostname):
            return
        if value not in seen:
            seen.add(value)
            found.append(value)

    body = (text or "").strip()
    if body[:1] in "{[":
        try:
            data = json.loads(body)
            rows = data.get("proxies") if isinstance(data, dict) else data
            for row in rows or []:
                if isinstance(row, dict):
                    add(row.get("proxy") or (f"{row.get('ip')}:{row.get('port')}" if row.get("ip") and row.get("port") else ""))
                else:
                    add(row)
        except (ValueError, TypeError):
            pass
    else:
        for line in body.splitlines():
            add(line)
    return found[:limit]


class ProxyFailoverManager:
    """Legacy proxy manager. The active bot configuration uses one DIRECT manager.

    No proxy manager instance is created for PAPER; PAPER and REAL share the VPS
    public IP. The older paper_only implementation remains inactive compatibility
    code and is not started by TradingEngine. A route is abandoned on 418/451,
    on proxy-side failures (402/407/tunnel errors/repeated transport errors), and
    the manager returns to the primary route when its ban/dead window expires.
    Every candidate is validated against Binance /fapi/v1/time over verified TLS
    before use. All steps are logged with the "[PROXY]" prefix.
    """

    DIRECT, STATIC, AUTO = "DIRECT", "STATIC", "AUTO"
    PROXY_FAILURE_MARKERS = (
        "proxyerror", "unable to connect to proxy", "tunnel connection failed",
        "proxy authentication", "cannot connect to proxy", "proxy connect", "502 bad gateway",
        "402 payment required", "407 proxy",
    )

    def __init__(self, *, paper_only: bool = False) -> None:
        self.paper_only = bool(paper_only)
        # Manager REAL tidak pernah failover: selalu DIRECT dari IP server.
        self.enabled = PROXY_AUTO_FAILOVER and self.paper_only
        self._lock = threading.RLock()
        # Legacy paper_only behavior is retained but is not instantiated by the
        # current engine. The active manager has paper_only=False and stays DIRECT.
        self.static_url = ""
        self._direct_egress = "paper:uninitialized" if self.paper_only else "direct"
        self._static_egress = ""
        self.mode = self.AUTO if self.paper_only else (self.STATIC if self.static_url else self.DIRECT)
        self.active_url: str = "" if self.paper_only else self.static_url
        self.egress_id: str = self._static_egress if self.static_url else self._direct_egress
        self.generation = 0
        self.fail_count = 0
        self.pool: list[tuple[str, float]] = []  # (url, latency_ms) best first
        self.blacklist: dict[str, float] = {}
        self.static_dead_until = 0.0
        self.direct_ban_until = 0.0
        self._needs_failover = False
        self._retry_at = 0.0
        self._retry_backoff = 60.0
        self._last_fetch = 0.0
        self._home_check_at = 0.0
        self._heartbeat_at = 0.0
        self._worker_running = False
        self._pending_reason = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listener: Any = None
        self.switch_count = 0
        self.last_switch_at = 0.0
        # Test seam: tests replace these with fakes (no network).
        self._probe_fn = self._probe_binance
        self._fetch_fn = self._fetch_candidates
        self.exit_ip = ""  # public IP Binance sees for the active route (for API-key IP whitelist)
        self._exit_ip_fn = self._lookup_exit_ip

    # ------------------------------------------------------------ accessors
    def request_proxies(self) -> dict[str, str] | None:
        url = self.active_url
        return {"http": url, "https": url} if url else None

    def ws_kwargs(self) -> dict[str, str]:
        url = self.active_url
        return {"proxy": url} if url else {}

    async def wait_until_ready(self, timeout: float = 90.0) -> None:
        """Legacy wait helper for an inactive paper-only proxy manager."""
        deadline = time.monotonic() + max(1.0, float(timeout))
        while True:
            with self._lock:
                ready = bool(self.active_url) and not self._needs_failover
                enabled = self.enabled
            if ready:
                return
            if not enabled:
                raise RuntimeError("Legacy proxy manager is disabled; no proxy route is active.")
            if time.monotonic() >= deadline:
                raise TimeoutError("Legacy proxy discovery did not find a validated route.")
            await asyncio.sleep(0.25)

    def start_initial_discovery(self) -> None:
        """Start ProxyScrape discovery in a daemon worker without blocking the bot."""
        if self.paper_only and self.enabled:
            self._schedule("PAPER startup: mencari proxy ProxyScrape")

    @property
    def home_mode(self) -> str:
        if self.paper_only:
            return "PROXYSCRAPE_ONLY"
        return self.STATIC if self.static_url else self.DIRECT

    def describe(self) -> str:
        # An empty PAPER route means discovery is in progress, not DIRECT.
        route = (
            "PROXYSCRAPE-WAITING"
            if self.paper_only and not self.active_url
            else mask_proxy_url(self.active_url)
        )
        return f"{self.mode}:{route} egress={self.egress_id}"

    def bind(self, loop: asyncio.AbstractEventLoop | None, listener: Any) -> None:
        self._loop = loop
        self._listener = listener

    # ------------------------------------------------------------- observers
    def observe_http(self, status: int | None, cooldown_seconds: float = 0.0) -> None:
        """Called for every Binance HTTP response (status only)."""
        if not self.enabled or status is None:
            return
        status = int(status)
        # `cooldown_seconds` is the exchange-reported duration, not the bot's
        # longer local cooldown (which includes our safety margin).
        if status in (418, 451) or (
            status == 429 and (
                self.paper_only
                or float(cooldown_seconds or 0.0) > PROXY_SWITCH_MIN_COOLDOWN_SECONDS
            )
        ) or (self.paper_only and status >= 500):
            self._on_blocked(status, cooldown_seconds or 60.0)
        elif status < 500 and status != 429:
            self.fail_count = 0

    def observe_transport_error(self, text: str) -> None:
        """Fail over after repeated Binance transport failures on any route.

        A single timeout is treated as transient. Three consecutive failures
        can quarantine DIRECT as well as proxy egress; each replacement still
        has to pass the Binance public health probe before it becomes active.
        """
        if not self.enabled:
            return
        low = str(text or "").lower()
        fatal_billing = "402 payment required" in low or "407 proxy" in low or "proxy authentication" in low
        proxy_side = fatal_billing or any(marker in low for marker in self.PROXY_FAILURE_MARKERS)
        with self._lock:
            if self._needs_failover and self._worker_running:
                return
            self.fail_count += 1
            count = self.fail_count
            url, mode = self.active_url, self.mode
        if not (proxy_side or self.paper_only or count >= PROXY_FAIL_THRESHOLD):
            log.info(
                "[PROXY] transport error #%d/%d via %s: %s",
                count, PROXY_FAIL_THRESHOLD, mask_proxy_url(url), low[:160],
            )
            return
        now = time.monotonic()
        if fatal_billing:
            ttl = 6 * 3600.0
            why = "HTTP 402/407 dari proxy (saldo/kuota/izin proxy habis atau ditolak)"
        else:
            ttl = PROXY_BLACKLIST_SECONDS if mode == self.AUTO else 600.0
            why = "egress tidak merespons Binance (%s)" % (low[:120] or "transport error")
        with self._lock:
            if mode == self.DIRECT:
                self.direct_ban_until = max(self.direct_ban_until, now + ttl)
            elif mode == self.STATIC:
                self.static_dead_until = max(self.static_dead_until, now + ttl)
            else:
                self.blacklist[url] = max(self.blacklist.get(url, 0.0), now + ttl)
                self.pool = [item for item in self.pool if item[0] != url]
        log.warning(
            "[PROXY] egress %s dinyatakan tidak sehat setelah %d kegagalan: %s | karantina %.0f menit",
            mode, count, why, ttl / 60.0,
        )
        self._schedule(f"{mode} egress {mask_proxy_url(url)} gagal: {why}")

    def _on_blocked(self, status: int, seconds: float) -> None:
        now = time.monotonic()
        ttl = max(float(seconds or 0.0), 600.0 if status == 451 else 60.0)
        with self._lock:
            mode, url = self.mode, self.active_url
            if mode == self.DIRECT:
                self.direct_ban_until = max(self.direct_ban_until, now + ttl)
            elif mode == self.STATIC:
                self.static_dead_until = max(self.static_dead_until, now + ttl)
            else:
                self.blacklist[url] = max(self.blacklist.get(url, 0.0), now + ttl)
                self.pool = [item for item in self.pool if item[0] != url]
            if self._needs_failover and self._worker_running:
                return
        label = (
            {418: "IP BANNED (HTTP 418)", 451: "LOKASI DIBLOKIR (HTTP 451)"}.get(
                status, f"SERVER/ROUTE UNAVAILABLE (HTTP {status})" if status >= 500
                else f"RATE LIMIT PANJANG (HTTP {status})"
            )
        )
        log.info("[PROXY] Binance menolak egress %s: %s, ban/cooldown %.0fs", self.describe(), label, ttl)
        self._schedule(f"egress {mode} {mask_proxy_url(url)} -> {label}")

    # ------------------------------------------------------------- scheduling
    def _schedule(self, reason: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._needs_failover = True
            if self._worker_running:
                self._pending_reason = reason
                return
            self._worker_running = True
        threading.Thread(target=self._worker, args=("failover", reason), name="proxy-failover", daemon=True).start()

    def tick(self) -> None:
        """Cheap periodic hook from the maintenance loop."""
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            if self._worker_running:
                return
            kind = ""
            if self._needs_failover and now >= self._retry_at:
                kind = "failover"
            elif self._home_check_useful(now) and now >= self._home_check_at:
                kind = "home"
            if self.mode == self.AUTO and now >= self._heartbeat_at:
                self._heartbeat_at = now + 600.0
                log.info(
                    "[PROXY] status | route=%s | pool=%d sehat | blacklist=%d | switches=%d | cek rute utama tiap %.0fs",
                    self.describe(), len(self.pool), len(self.blacklist), self.switch_count, PROXY_HOME_CHECK_SECONDS,
                )
            if not kind:
                return
            self._worker_running = True
        threading.Thread(
            target=self._worker, args=(kind, "retry terjadwal" if kind == "failover" else "cek rute utama"),
            name="proxy-failover", daemon=True,
        ).start()

    def _home_check_useful(self, now: float) -> bool:
        """A return-home probe only makes sense if it could land on a *different* route."""
        if self.paper_only:
            return False
        if self.mode == self.AUTO:
            return True
        if self.mode == self.DIRECT and self.static_url and now >= self.static_dead_until:
            return True  # configured proxy's dead window expired; try it again
        return False

    def _worker(self, kind: str, reason: str) -> None:
        try:
            if kind == "failover":
                self._failover(reason)
            else:
                self._return_home()
        except Exception:
            log.exception("[PROXY] worker error")
        finally:
            with self._lock:
                self._worker_running = False
                pending = self._pending_reason
                self._pending_reason = ""
            if pending and self._needs_failover:
                self._schedule(pending)

    # ------------------------------------------------------------- probing
    @staticmethod
    def _probe_binance(url: str | None, timeout: float) -> tuple[bool, str, float]:
        """GET /fapi/v1/time through `url` (None=direct). Returns (ok, detail, latency_ms)."""
        proxies = {"http": url, "https": url} if url else None
        started = time.monotonic()
        try:
            response = requests.get(
                f"{BINANCE_REST_BASE}/fapi/v1/time", proxies=proxies, timeout=(timeout, timeout),
                headers={"Accept": "application/json"},
            )
        except requests.RequestException as exc:
            return False, f"{type(exc).__name__}: {str(exc)[:100]}", 0.0
        latency = (time.monotonic() - started) * 1000.0
        if response.status_code == 200:
            try:
                if isinstance(response.json().get("serverTime"), int):
                    return True, "OK", latency
            except (ValueError, AttributeError):
                pass
            return False, "respons bukan JSON Binance", latency
        if response.status_code in (418, 429, 451):
            return False, f"Binance HTTP {response.status_code}", latency
        return False, f"HTTP {response.status_code}", latency

    @staticmethod
    def _lookup_exit_ip(url: str | None) -> str:
        """Public egress IP of a route (None=direct), via echo services; '' if unknown."""
        proxies = {"http": url, "https": url} if url else None
        for service in ("https://api.ipify.org", "https://checkip.amazonaws.com", "https://ifconfig.me/ip"):
            try:
                text = requests.get(service, proxies=proxies, timeout=(8, 8)).text.strip()
                ipaddress.ip_address(text)
                return text
            except (requests.RequestException, ValueError):
                continue
        return ""

    def refresh_exit_ip(self, reason: str = "") -> str:
        """Resolve and log the exit IP of the active route (blocking; run in a thread)."""
        url, mode = self.active_url, self.mode
        ip = self._exit_ip_fn(url or None)
        with self._lock:
            if url == self.active_url:
                self.exit_ip = ip
        if ip:
            log.info("[PROXY] IP KELUAR terdeteksi: %s | route=%s %s | %s", ip, mode, mask_proxy_url(url), reason)
        else:
            log.info("[PROXY] IP keluar route %s tidak bisa dideteksi (%s)", self.describe(), reason)
        return ip

    def refresh_exit_ip_async(self, reason: str = "") -> None:
        threading.Thread(target=self.refresh_exit_ip, args=(reason,), name="proxy-exit-ip", daemon=True).start()

    def _probe(self, url: str | None, timeout: float | None = None) -> tuple[bool, str, float]:
        """Require repeated fast Binance responses, not a one-off lucky success."""
        request_timeout = timeout if timeout is not None else PROXY_TEST_TIMEOUT_SECONDS
        worst_latency = 0.0
        for sample in range(1, PROXY_HEALTH_SAMPLES + 1):
            ok, detail, latency = self._probe_fn(url, request_timeout)
            if not ok:
                return False, f"sampel {sample}/{PROXY_HEALTH_SAMPLES}: {detail}", latency
            worst_latency = max(worst_latency, float(latency or 0.0))
            if latency and latency > PROXY_HEALTH_MAX_LATENCY_MS:
                return (
                    False,
                    f"latensi terlalu tinggi {latency:.0f} ms "
                    f"> batas {PROXY_HEALTH_MAX_LATENCY_MS:.0f} ms",
                    latency,
                )
            if sample < PROXY_HEALTH_SAMPLES:
                time.sleep(0.15)
        return True, f"OK {PROXY_HEALTH_SAMPLES}x; max {worst_latency:.0f} ms", worst_latency

    def reject_active_route(self, reason: str, *, ttl_seconds: float = 1800.0) -> bool:
        """Quarantine the active egress and immediately start trying another route."""
        if not self.enabled:
            return False
        now = time.monotonic()
        ttl = max(60.0, float(ttl_seconds))
        with self._lock:
            mode, url = self.mode, self.active_url
            if mode == self.DIRECT:
                self.direct_ban_until = max(self.direct_ban_until, now + ttl)
            elif mode == self.STATIC:
                self.static_dead_until = max(self.static_dead_until, now + ttl)
            elif url:
                self.blacklist[url] = max(self.blacklist.get(url, 0.0), now + ttl)
                self.pool = [item for item in self.pool if item[0] != url]
        log.info(
            "[PROXY] route ditolak preflight | route=%s | quarantine=%.0fs | alasan=%s",
            self.describe(), ttl, str(reason)[:220],
        )
        self._schedule(reason)
        return True

    def mark_active_route_healthy(self) -> None:
        """Clear a prior quarantine after an explicit successful preflight."""
        with self._lock:
            if self.mode == self.DIRECT:
                self.direct_ban_until = 0.0
            elif self.mode == self.STATIC:
                self.static_dead_until = 0.0
            elif self.active_url:
                self.blacklist.pop(self.active_url, None)

    def _fetch_candidates(self) -> list[str]:
        sources = [("ProxyScrape API v4", PROXYSCRAPE_API_URL)] + [
            (f"mirror {index + 1}", url) for index, url in enumerate(PROXYSCRAPE_MIRROR_URLS)
        ]
        for label, url in sources:
            try:
                started = time.monotonic()
                response = requests.get(url, timeout=20, headers={"Accept": "text/plain,application/json"})
                if response.status_code != 200:
                    log.warning("[PROXY] %s HTTP %s", label, response.status_code)
                    continue
                items = parse_proxy_list(response.text)
                log.info("[PROXY] %s -> %d proxy dalam %.1fs", label, len(items), time.monotonic() - started)
                if items:
                    return items
            except requests.RequestException as exc:
                log.warning("[PROXY] %s gagal: %s", label, str(exc)[:160])
        return []

    # ------------------------------------------------------------- failover
    def _usable(self, url: str) -> bool:
        return self.blacklist.get(url, 0.0) <= time.monotonic() and url != self.static_url

    def _home_candidates(self, exclude_current: bool) -> list[tuple[str, str | None]]:
        if self.paper_only:
            return []
        now = time.monotonic()
        rows: list[tuple[str, str | None]] = []
        if self.static_url and now >= self.static_dead_until and not (exclude_current and self.mode == self.STATIC):
            rows.append((self.STATIC, self.static_url))
        if now >= self.direct_ban_until and not (exclude_current and self.mode == self.DIRECT):
            rows.append((self.DIRECT, None))
        return rows

    def _try_home(self, exclude_current: bool, reason: str) -> bool:
        for kind, url in self._home_candidates(exclude_current):
            label = "DIRECT (IP VPS)" if kind == self.DIRECT else f"proxy terkonfigurasi {mask_proxy_url(url)}"
            log.info("[PROXY] STEP uji rute utama: %s", label)
            ok, detail, latency = self._probe(url)
            if ok:
                self._switch(kind, url, reason, latency)
                return True
            log.info("[PROXY] rute %s belum bisa: %s", label, detail)
            with self._lock:
                retry_ttl = 600.0
                if "418" in detail:
                    retry_ttl = 300.0
                elif "451" in detail:
                    retry_ttl = 1800.0
                elif "429" in detail:
                    retry_ttl = 300.0
                if kind == self.DIRECT:
                    self.direct_ban_until = max(self.direct_ban_until, time.monotonic() + retry_ttl)
                else:
                    self.static_dead_until = max(self.static_dead_until, time.monotonic() + retry_ttl)
        return False

    def _failover(self, reason: str) -> None:
        started = time.monotonic()
        log.info("[PROXY] ===== FAILOVER MULAI | alasan=%s | route sekarang=%s =====", reason, self.describe())
        if self._try_home(exclude_current=True, reason=reason):
            return
        # AUTO pool: reuse validated entries first, otherwise refresh via ProxyScrape.
        refreshed = False
        for _ in range(4):
            candidate = self._next_pool_entry()
            if candidate is None:
                if refreshed or (
                    not self.paper_only
                    and time.monotonic() - self._last_fetch < PROXY_REFETCH_MIN_SECONDS
                    and self._last_fetch
                ):
                    break
                refreshed = True
                self._refresh_pool()
                candidate = self._next_pool_entry()
                if candidate is None:
                    break
            url, latency = candidate
            if self.paper_only:
                self._switch(self.AUTO, url, reason, latency)
                return
            ok, detail, latency_now = self._probe(url)
            if ok:
                self._switch(self.AUTO, url, reason, latency_now or latency)
                return
            log.info("[PROXY] kandidat %s gagal uji ulang: %s", mask_proxy_url(url), detail)
            with self._lock:
                self.blacklist[url] = time.monotonic() + PROXY_BLACKLIST_SECONDS
                self.pool = [item for item in self.pool if item[0] != url]
        with self._lock:
            wait = 2.0 if self.paper_only else self._retry_backoff
            self._retry_at = time.monotonic() + wait
            self._retry_backoff = 2.0 if self.paper_only else min(300.0, self._retry_backoff * 2)
        log.info(
            "[PROXY] ===== FAILOVER GAGAL setelah %.1fs: tidak ada rute Binance yang sehat. Coba lagi %.0fs lagi "
            "(route tetap %s) =====", time.monotonic() - started, wait, self.describe(),
        )
        self._notify({"kind": "exhausted", "reason": reason, "retry_seconds": wait, "route": self.describe()})

    def _next_pool_entry(self) -> tuple[str, float] | None:
        with self._lock:
            now = time.monotonic()
            self.blacklist = {k: v for k, v in self.blacklist.items() if v > now}
            for url, latency in self.pool:
                if self._usable(url) and not (self.mode == self.AUTO and url == self.active_url):
                    return url, latency
        return None

    def _refresh_pool(self) -> None:
        self._last_fetch = time.monotonic()
        log.info("[PROXY] STEP ambil daftar proxy dari ProxyScrape ...")
        raw = self._fetch_fn()
        with self._lock:
            candidates = [url for url in raw if self._usable(url) and url != self.active_url]
        if not candidates:
            log.warning("[PROXY] daftar proxy kosong / semua sudah diblokir")
            return
        random.shuffle(candidates)
        candidates = candidates[:PROXY_MAX_CANDIDATES]
        log.info(
            "[PROXY] STEP validasi %d kandidat ke Binance /fapi/v1/time (concurrency=%d, timeout=%.0fs, target=%d sehat)",
            len(candidates), PROXY_TEST_CONCURRENCY, PROXY_TEST_TIMEOUT_SECONDS, PROXY_POOL_SIZE,
        )
        healthy: list[tuple[str, float]] = []
        tested = failed = 0
        executor = ThreadPoolExecutor(max_workers=PROXY_TEST_CONCURRENCY, thread_name_prefix="proxy-test")
        try:
            futures = {executor.submit(self._probe, url): url for url in candidates}
            for future in as_completed(futures):
                url = futures[future]
                tested += 1
                try:
                    ok, detail, latency = future.result()
                except Exception as exc:  # pragma: no cover - defensive
                    ok, detail, latency = False, f"error {exc}", 0.0
                if ok:
                    healthy.append((url, latency))
                    log.info("[PROXY] OK   %s | %.0f ms (%d/%d sehat)", mask_proxy_url(url), latency, len(healthy), PROXY_POOL_SIZE)
                    if len(healthy) >= PROXY_POOL_SIZE:
                        break
                else:
                    failed += 1
                    if "Binance HTTP" in detail:
                        log.info("[PROXY] BAN %s | %s", mask_proxy_url(url), detail)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        healthy.sort(key=lambda item: item[1])
        with self._lock:
            self.pool = healthy
        log.info("[PROXY] validasi selesai | diuji=%d | gagal=%d | sehat=%d", tested, failed, len(healthy))

    def _return_home(self) -> None:
        if self.paper_only:
            return
        with self._lock:
            self._home_check_at = time.monotonic() + PROXY_HOME_CHECK_SECONDS
        if not self._home_candidates(exclude_current=True):
            return
        log.info("[PROXY] cek apakah rute utama sudah pulih (route sekarang=%s)", self.describe())
        self._try_home(exclude_current=True, reason="rute utama sudah pulih")

    # ------------------------------------------------------------- switching
    def _switch(self, kind: str, url: str | None, reason: str, latency_ms: float) -> None:
        with self._lock:
            if kind == self.mode and (url or "") == self.active_url:
                self._needs_failover = False
                log.info("[PROXY] route %s masih sehat; tidak ada pergantian", self.describe())
                return
            old_egress, old_desc = self.egress_id, self.describe()
            self.mode = kind
            self.active_url = url or ""
            if kind == self.DIRECT:
                self.egress_id = self._direct_egress
            elif kind == self.STATIC:
                self.egress_id = self._static_egress
            else:
                parts = urlsplit(self.active_url)
                self.egress_id = f"auto-proxy:{parts.hostname}:{parts.port or 0}"
            self.generation += 1
            self.switch_count += 1
            self.fail_count = 0
            self._needs_failover = False
            self._retry_at = 0.0
            self._retry_backoff = 60.0
            self._home_check_at = time.monotonic() + PROXY_HOME_CHECK_SECONDS
            self.last_switch_at = time.time()
            new_egress, new_desc = self.egress_id, self.describe()
            if kind == self.STATIC:
                self.static_dead_until = 0.0
            if kind == self.DIRECT:
                self.direct_ban_until = 0.0
        cooldown_name = "PAPER_BINANCE_COOLDOWN" if self.paper_only else "BINANCE_COOLDOWN"
        cooldown_gate = globals().get(cooldown_name)
        if cooldown_gate is not None:
            cooldown_gate.rebind(old_egress, new_egress)
        old_ip = self.exit_ip
        self.exit_ip = ""
        if self.paper_only:
            # PAPER does not require an API-key whitelist. Never delay the route
            # swap or scanner recovery on third-party IP-echo requests.
            new_ip = ""
            self._notify({
                "kind": "switched", "reason": reason, "old": old_desc, "new": new_desc,
                "mode": kind, "latency_ms": latency_ms, "generation": self.generation,
                "exit_ip": "", "old_ip": old_ip,
            })
            threading.Thread(
                target=self.refresh_exit_ip,
                args=(f"background setelah switch ({reason})",),
                name="paper-proxy-exit-ip", daemon=True,
            ).start()
        else:
            new_ip = self.refresh_exit_ip(f"setelah switch ({reason})")
            self._notify({
                "kind": "switched", "reason": reason, "old": old_desc, "new": new_desc,
                "mode": kind, "latency_ms": latency_ms, "generation": self.generation,
                "exit_ip": new_ip, "old_ip": old_ip,
            })
        log.info(
            "[PROXY] ===== SWITCH EGRESS: %s  ->  %s | IP KELUAR BARU=%s (sebelumnya %s) | latency=%.0fms | alasan=%s "
            "| REST + WebSocket diarahkan ke egress baru =====",
            old_desc, new_desc, new_ip or "sedang dideteksi / tidak tersedia", old_ip or "?", latency_ms, reason,
        )

    def _notify(self, info: dict[str, Any]) -> None:
        loop, listener = self._loop, self._listener
        if loop is None or listener is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(listener(info), loop)
        except Exception:
            log.debug("[PROXY] listener gagal dijadwalkan", exc_info=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            return {
                "enabled": self.enabled, "mode": self.mode, "route": mask_proxy_url(self.active_url),
                "egress_id": self.egress_id, "pool": [mask_proxy_url(url) for url, _ in self.pool],
                "blacklist": sum(1 for v in self.blacklist.values() if v > now),
                "static_dead_s": max(0.0, self.static_dead_until - now),
                "direct_ban_s": max(0.0, self.direct_ban_until - now),
                "switches": self.switch_count, "exit_ip": self.exit_ip,
            }


PROXY_MANAGER = ProxyFailoverManager()  # Shared Binance route: PAPER + REAL use VPS DIRECT.


class BinanceCooldownGate:
    """One IP-wide cooldown shared by public REST and signed Futures REST.

    Keep the last ban interval on disk so an order that expired while the bot
    was offline can still be recognized after the IP cooldown has elapsed.
    """
    def __init__(self, *, persist_state: bool = True) -> None:
        self._persist_state = bool(persist_state)
        self._lock = threading.Lock()
        self._until = 0.0
        self._last_request = 0.0
        self._reason = ""
        self._started_epoch = 0.0
        self._until_epoch = 0.0
        # Preserve multiple recent ban windows. A bot may be offline across more
        # than one rate-limit event; old trade expiries must remain attributable.
        self._ban_intervals: list[list[float]] = []
        # Fresh-engine policy: cooldown is process/session memory only.
        # Do not load a previous process' IP ban marker on /try.
        self._state_path = BASE_DIR / "data" / "binance_cooldown_state.json"
        # Cooldowns belong to one egress IP. When the proxy manager changes the
        # route, the old IP's cooldown is parked here and the new IP starts clean.
        self._parked: dict[str, tuple[float, str]] = {}

    def _restore_persisted_cooldown(self) -> None:
        """Restore a server IP ban and its historical time range."""
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return
            saved_egress = str(payload.get("egress_id") or "").strip()
            if not saved_egress or saved_egress != PROXY_MANAGER.egress_id:
                log.info(
                    "[BINANCE] persisted cooldown diabaikan: egress berbeda/legacy "
                    "(saved=%s, current=%s).",
                    saved_egress or "unknown", PROXY_MANAGER.egress_id,
                )
                return
            now_epoch = time.time()
            self._started_epoch = float(payload.get("started_epoch") or 0.0)
            self._until_epoch = float(payload.get("until_epoch") or 0.0)
            intervals = payload.get("ban_intervals")
            if isinstance(intervals, list):
                for item in intervals[-64:]:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        start, end = float(item[0]), float(item[1])
                        if start > 0 and end > start:
                            self._ban_intervals.append([start, end])
            if not self._ban_intervals and self._started_epoch > 0 and self._until_epoch > self._started_epoch:
                self._ban_intervals.append([self._started_epoch, self._until_epoch])
            remaining = max(0.0, self._until_epoch - now_epoch)
            self._reason = str(payload.get("reason") or "Persisted Binance cooldown")[:500]
            if remaining > 0:
                self._until = time.monotonic() + remaining
                log.info("[BINANCE] persisted cooldown restored | remaining=%.0fs | reason=%s", remaining, self._reason)
            elif self._until_epoch and now_epoch - self._until_epoch > 14 * 86400:
                self._state_path.unlink(missing_ok=True)
                self._started_epoch = self._until_epoch = 0.0
                self._ban_intervals = []
                self._reason = ""
        except FileNotFoundError:
            return
        except Exception:
            log.warning("[BINANCE] cooldown marker invalid; ignoring it", exc_info=True)

    def merge_persisted_payload(self, payload: dict[str, Any]) -> None:
        """Merge a GitHub/local snapshot without shortening an active cooldown."""
        if not isinstance(payload, dict):
            return
        saved_egress = str(payload.get("egress_id") or "").strip()
        if not saved_egress or saved_egress != PROXY_MANAGER.egress_id:
            log.info(
                "[BINANCE] cooldown snapshot eksternal diabaikan: egress berbeda/legacy "
                "(saved=%s, current=%s).",
                saved_egress or "unknown", PROXY_MANAGER.egress_id,
            )
            return
        try:
            now_epoch = time.time()
            remote_start = float(payload.get("started_epoch") or 0.0)
            remote_until = float(payload.get("until_epoch") or 0.0)
            remote_intervals: list[list[float]] = []
            rows = payload.get("ban_intervals")
            if isinstance(rows, list):
                for item in rows[-64:]:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        a, b = float(item[0]), float(item[1])
                        if a > 0 and b > a:
                            remote_intervals.append([a, b])
            if not remote_intervals and remote_start > 0 and remote_until > remote_start:
                remote_intervals.append([remote_start, remote_until])
        except (TypeError, ValueError):
            return

        with self._lock:
            combined = self._ban_intervals + remote_intervals
            combined.sort(key=lambda item: item[0])
            deduped: list[list[float]] = []
            for start, end in combined:
                if deduped and start <= deduped[-1][1] + 1.0:
                    deduped[-1][1] = max(deduped[-1][1], end)
                else:
                    deduped.append([start, end])
            self._ban_intervals = deduped[-64:]

            local_until_epoch = self._until_epoch
            if remote_until > local_until_epoch:
                self._started_epoch = remote_start
                self._until_epoch = remote_until
                self._reason = str(payload.get("reason") or "Persisted Binance cooldown")[:500]
            elif not self._reason and payload.get("reason"):
                self._reason = str(payload.get("reason"))[:500]

            remaining = max(0.0, self._until_epoch - now_epoch)
            if remaining > 0:
                self._until = max(self._until, time.monotonic() + remaining)
            if self._until_epoch > 0:
                self._persist_locked()

    def _persist_locked(self) -> None:
        if not self._persist_state:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            now_epoch = time.time()
            remaining = max(0.0, self._until - time.monotonic())
            if self._until > 0:
                self._until_epoch = max(self._until_epoch, now_epoch + remaining)
            payload = {
                "egress_id": PROXY_MANAGER.egress_id,
                "started_epoch": self._started_epoch,
                "until_epoch": self._until_epoch,
                "ban_intervals": self._ban_intervals[-64:],
                "reason": self._reason,
                "updated_epoch": now_epoch,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            temp = self._state_path.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self._state_path)
        except Exception:
            log.warning("[BINANCE] gagal menyimpan cooldown marker lokal", exc_info=True)

    def rebind(self, old_egress: str, new_egress: str) -> None:
        """Park the old egress cooldown and load the new egress' (usually none)."""
        if old_egress == new_egress:
            return
        with self._lock:
            now = time.monotonic()
            if self._until > now:
                self._parked[old_egress] = (self._until, self._reason)
            parked = self._parked.pop(new_egress, None)
            if parked and parked[0] > now:
                self._until, self._reason = parked
                log.info("[PROXY] cooldown egress %s dipulihkan: %.0fs tersisa", new_egress, parked[0] - now)
            else:
                self._until, self._reason = 0.0, ""
                log.info("[PROXY] cooldown Binance dikosongkan untuk egress baru %s (cooldown lama %s disimpan)", new_egress, old_egress)

    def remaining(self) -> float:
        with self._lock:
            remaining = max(0.0, self._until - time.monotonic())
            if remaining <= 0 and self._until > 0:
                self._until = 0.0
                self._reason = ""
                # Retain started/until epochs to reconcile expiries after restart.
                self._persist_locked()
            return remaining

    def reason(self) -> str:
        with self._lock:
            return self._reason

    def covered_by_last_ban(self, epoch_seconds: float) -> bool:
        """Return True when a timestamp fell inside the most recently recorded IP ban."""
        try:
            stamp = float(epoch_seconds)
        except (TypeError, ValueError):
            return False
        with self._lock:
            intervals = self._ban_intervals or (
                [[self._started_epoch, self._until_epoch]]
                if self._started_epoch > 0 and self._until_epoch > self._started_epoch else []
            )
            return any(start <= stamp <= end for start, end in intervals)

    def extend(self, seconds: float, reason: str = "Binance rate limit") -> float:
        seconds = max(0.0, float(seconds))
        with self._lock:
            now_mono = time.monotonic()
            now_epoch = time.time()
            if self._until <= now_mono:
                self._started_epoch = now_epoch
                self._until_epoch = now_epoch + seconds
                self._ban_intervals.append([self._started_epoch, self._until_epoch])
            else:
                self._until_epoch = max(self._until_epoch, now_epoch + seconds)
                if self._ban_intervals:
                    self._ban_intervals[-1][1] = max(self._ban_intervals[-1][1], self._until_epoch)
                else:
                    self._ban_intervals.append([self._started_epoch or now_epoch, self._until_epoch])
            self._ban_intervals = self._ban_intervals[-64:]
            self._until = max(self._until, now_mono + seconds)
            self._reason = str(reason or "Binance rate limit")[:500]
            self._persist_locked()
            return max(0.0, self._until - time.monotonic())

    def wait_for_request_slot(self, spacing: float) -> float:
        adaptive = max(0.0, float(spacing))
        stats = globals().get("API_STATS")
        if stats is not None:
            try:
                adaptive = max(adaptive, float(stats.adaptive_spacing()))
            except Exception:
                pass
        with self._lock:
            return max(0.0, self._last_request + adaptive - time.monotonic())

    def record_request(self) -> None:
        with self._lock:
            self._last_request = time.monotonic()


BINANCE_COOLDOWN = BinanceCooldownGate()
BINANCE_HTTP_LOCK = asyncio.Lock()
PAPER_BINANCE_COOLDOWN = BinanceCooldownGate(persist_state=False)
PAPER_BINANCE_HTTP_LOCK = asyncio.Lock()


def _local_rate_limit_error(
    endpoint: str, gate: "BinanceCooldownGate" | None = None,
) -> "BinanceRateLimitError":
    active_gate = gate or BINANCE_COOLDOWN
    remaining = max(1.0, active_gate.remaining())
    exc = BinanceRateLimitError(
        f"Binance REST sedang cooldown global ({remaining:.0f}s); request ditahan tanpa dikirim.",
        status_code=429, code=-1003, endpoint=endpoint,
        server_cooldown_seconds=remaining,
        bot_cooldown_seconds=remaining,
        retry_after_known=False,
    )
    exc.internal = True
    return exc


def binance_limit_log(exc: Any, cooldown: float, where: str, impact: str) -> str:
    """Pesan log rate limit Binance yang mudah dibaca."""
    status = getattr(exc, "status_code", None) or 429
    server = max(
        float(getattr(exc, "server_cooldown_seconds", 0.0) or 0.0),
        float(getattr(exc, "retry_after_seconds", 0.0) or 0.0),
    )
    known = bool(getattr(exc, "retry_after_known", True))
    match = re.search(r"limit of IP\([^)]*\) is (\d+) requests? per minute", str(exc))
    limit = int(match.group(1)) if match else BINANCE_IP_WEIGHT_LIMIT
    if status == 418:
        cause = "IP server diblokir sementara (ban) karena request tetap dikirim setelah kena limit"
    else:
        cause = f"total request REST dari IP server melewati batas {limit}/menit"
    retry_text = f"Retry-After Binance {server:.0f} dtk" if known else f"perkiraan {server:.0f} dtk (Binance tidak kirim Retry-After)"
    lines = [
        f"⛔ BINANCE MEMBATASI REQUEST (HTTP {status})",
        f"• Penyebab  : {cause}",
        f"• Terjadi di: {where}",
        f"• Jeda bot  : {cooldown:.0f} dtk ({retry_text} + pengaman {BINANCE_RATE_LIMIT_SAFETY_SECONDS} dtk)",
    ]
    now = time.monotonic()
    if API_STATS.used_weight is not None and API_STATS.used_weight_at is not None and now - API_STATS.used_weight_at <= 120.0:
        lines.append(f"• Bobot IP  : {API_STATS.used_weight}/{limit} per menit")
    counts = API_STATS.window(60.0)
    top = sorted(counts.items(), key=lambda kv: ENDPOINT_WEIGHTS.get(kv[0], 1) * kv[1], reverse=True)[:3]
    if top:
        lines.append("• Terbanyak 1 menit terakhir: " + ", ".join(f"{p.replace('/fapi/v1/', '')} {n}x" for p, n in top))
    lines.append(f"• Dampak    : {impact}")
    return "\n".join(lines)


class ApiStats:
    """Hitung request Binance per endpoint + bobot IP dari header Binance."""

    def __init__(self) -> None:
        # Store the estimate per request so variable-weight endpoints (notably
        # klines) are not flattened into one inaccurate constant.
        self.calls: deque[tuple[float, str, int, int]] = deque(maxlen=50000)
        self.total = 0
        self.limit_hits = 0
        self.last_limit_at: datetime | None = None
        self.used_weight: int | None = None
        self.used_weight_at: float | None = None
        self.max_used_weight = 0

    def record(
        self, path: str, status: int, used_weight: str | None,
        estimated_weight: int | None = None,
    ) -> None:
        now = time.monotonic()
        estimate = max(1, int(estimated_weight if estimated_weight is not None else estimate_request_weight(path)))
        self.calls.append((now, path, status, estimate))
        self.total += 1
        if status in (418, 429):
            self.limit_hits += 1
            self.last_limit_at = now_utc()
        try:
            weight = int(used_weight) if used_weight not in (None, "") else None
        except (TypeError, ValueError):
            weight = None
        if weight is not None:
            self.used_weight = weight
            self.used_weight_at = now
            self.max_used_weight = max(self.max_used_weight, weight)

    def window(self, seconds: float, end: float | None = None) -> dict[str, int]:
        end = end if end is not None else time.monotonic()
        cutoff = end - seconds
        counts: dict[str, int] = {}
        for ts, path, _, _ in reversed(self.calls):
            if ts > end:
                continue
            if ts < cutoff:
                break
            counts[path] = counts.get(path, 0) + 1
        return counts

    def window_weight(self, seconds: float, end: float | None = None) -> int:
        end = end if end is not None else time.monotonic()
        cutoff = end - seconds
        total = 0
        for ts, _, _, estimate in reversed(self.calls):
            if ts > end:
                continue
            if ts < cutoff:
                break
            total += estimate
        return total

    @staticmethod
    def weight_of(counts: dict[str, int]) -> int:
        return sum(ENDPOINT_WEIGHTS.get(path, 1) * n for path, n in counts.items())

    def adaptive_spacing(self) -> float:
        """Back off before Binance reaches its shared IP request-weight ceiling."""
        base = max(0.10, BINANCE_PUBLIC_REQUEST_SPACING_SECONDS)
        if self.used_weight is None or self.used_weight_at is None:
            return base
        age = time.monotonic() - self.used_weight_at
        if age > 60.0:
            return base
        ratio = max(0.0, float(self.used_weight) / float(BINANCE_IP_WEIGHT_LIMIT))
        if ratio >= 0.92:
            return max(base, 6.0)
        if ratio >= 0.85:
            return max(base, 4.0)
        if ratio >= 0.75:
            return max(base, 2.5)
        if ratio >= 0.65:
            return max(base, 1.5)
        if ratio >= 0.50:
            return max(base, 1.0)
        return base


API_STATS = ApiStats()

# Compact representation of the seven fields used by the H4/D1 strategy:
# open time, OHLC, base volume, and quote volume. Taker-buy volume is unused.
# NumPy arrays keep historical OHLCV data compact and reduce RAM pressure.
KLINE_CACHE_DTYPE = np.dtype([
    ("t", "<i8"), ("o", "<f8"), ("h", "<f8"), ("l", "<f8"),
    ("c", "<f8"), ("v", "<f8"), ("qv", "<f8"),
])


class BinanceREST:
    """
    Public market-data REST only.

    Tidak ada signing.
    Tidak ada API order.
    """

    def __init__(self, proxy_manager_getter: Any | None = None) -> None:
        self.base_url = BINANCE_REST_BASE
        self._proxy_manager_getter = proxy_manager_getter or (lambda: PROXY_MANAGER)
        self._exchange_info_cache: dict[str, SymbolMeta] | None = None
        self._exchange_info_cached_at = 0.0
        self._exchange_info_cache_ttl_seconds = float(UNIVERSE_REFRESH_SECONDS)
        self._ticker_24h_cache: list[dict[str, Any]] | None = None
        self._ticker_24h_cached_at = 0.0
        # Universe ranking is based on rolling 24h volume; refreshing every 5 minutes
        # is sufficient and avoids repeating the 40-weight all-symbol ticker call per batch.
        self._ticker_24h_cache_ttl_seconds = 300.0
        # One REST owner for the whole process. Kline cache is bounded by both
        # entry count and candle count; strategy.py never opens its own socket.
        self._request_lock = asyncio.Lock()
        # Reuse TCP/TLS connections for sequential REST calls; request lock means
        # this session is never used concurrently by the public market-data client.
        self._session = requests.Session()
        self._last_request_monotonic = 0.0
        self._rest_cooldown_until = 0.0
        # Bounded LRU and ephemeral-disk cache for repeated H4/D1 kline requests.
        self._kline_disk_cache_dir = Path(
            os.getenv("BINANCE_KLINE_DISK_CACHE_DIR")
            or (Path(tempfile.gettempdir()) / "volumatic_kline_cache")
        )
        self._kline_disk_cache_max_bytes = max(32, int(os.getenv("KLINE_DISK_CACHE_MAX_MB", "512") or "512")) * 1024 * 1024
        self._kline_disk_cache_lock = threading.RLock()
        self._kline_disk_cache_hits = 0
        self._kline_disk_cache_misses = 0
        self._kline_disk_cache_writes = 0
        self._kline_cache: OrderedDict[tuple[str, str, int], tuple[float, np.ndarray]] = OrderedDict()
        self._kline_locks: dict[tuple[str, str, int], asyncio.Lock] = {}
        self._kline_cache_candles = 0
        self._kline_cache_max_entries = 32
        self._kline_cache_max_candles = 350_000
        self._kline_cache_ttl = {"5m": 300.0, "15m": 45.0, "1h": 120.0, "4h": 300.0, "1d": 900.0}
        # One current M15 row plus at most eight closed WebSocket rows per
        # symbol. The maps are explicitly bounded for Render Free memory.
        self._forming_klines: OrderedDict[tuple[str, str], tuple[int, float, float, float, float, float, float]] = OrderedDict()
        self._ws_closed_klines: OrderedDict[tuple[str, str], deque[tuple[int, float, float, float, float, float, float]]] = OrderedDict()
        self._ws_kline_max_symbols = 1024
        self._ws_kline_closed_rows_per_symbol = 8

    def update_kline_from_ws(self, symbol: str, kline: dict[str, Any]) -> None:
        """Accept one Binance kline event without retaining the full event payload."""
        if not isinstance(kline, dict):
            return
        pair = normalize_symbol(symbol)
        interval = self._binance_interval(str(kline.get("i") or "15m"))
        if not pair:
            return
        try:
            open_ms = int(kline["t"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        key = (pair, interval)
        is_closed = kline.get("x") is True
        if not is_closed:
            # The active candle's open timestamp and open price never change.
            # Skip repeated 250ms updates before converting the remaining
            # OHLCV strings; the final x=True event remains authoritative.
            previous = self._forming_klines.get(key)
            if previous is not None and int(previous[0]) == open_ms:
                self._forming_klines.move_to_end(key)
                return
        try:
            row = (
                open_ms,
                float(kline["o"]), float(kline["h"]), float(kline["l"]),
                float(kline["c"]), float(kline.get("v") or 0.0),
                float(kline.get("q") or 0.0),
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if not all(math.isfinite(value) for value in row[1:]):
            return
        if min(row[1:5]) <= 0 or row[2] < max(row[1], row[4], row[3]) or row[3] > min(row[1], row[2], row[4]):
            return
        if row[5] < 0 or row[6] < 0:
            return

        if not is_closed:
            self._forming_klines[key] = row
            self._forming_klines.move_to_end(key)
            while len(self._forming_klines) > self._ws_kline_max_symbols:
                self._forming_klines.popitem(last=False)
            return

        # The completed candle is appended to a tiny bounded replay buffer.
        closed = self._ws_closed_klines.get(key)
        if closed is None:
            closed = deque(maxlen=self._ws_kline_closed_rows_per_symbol)
            self._ws_closed_klines[key] = closed
        if not closed or open_ms > closed[-1][0]:
            closed.append(row)
        elif open_ms == closed[-1][0]:
            closed[-1] = row
        self._ws_closed_klines.move_to_end(key)
        while len(self._ws_closed_klines) > self._ws_kline_max_symbols:
            self._ws_closed_klines.popitem(last=False)
        self._forming_klines.pop(key, None)

        # Update only cache entries already resident in RAM. Disk-only histories
        # are reconciled from the small replay buffer when next requested.
        one = np.asarray([row], dtype=KLINE_CACHE_DTYPE)
        span_ms = self._interval_ms(interval)
        for cache_key in list(self._kline_cache.keys()):
            if cache_key[0] != pair or cache_key[1] != interval:
                continue
            cached_rows = self._kline_cache[cache_key][1]
            if not cached_rows.size:
                continue
            last_open = int(cached_rows["t"][-1])
            if open_ms == last_open:
                merged = np.concatenate((cached_rows[:-1], one))
            elif open_ms == last_open + span_ms:
                merged = np.concatenate((cached_rows, one))
            else:
                continue
            self._store_kline_cache(cache_key, merged[-cache_key[2]:])

    def _merge_ws_closed_klines(
        self, symbol: str, interval: str, rows: np.ndarray, count: int,
    ) -> tuple[np.ndarray, bool, bool]:
        """Merge contiguous closed WS rows; report a gap so REST can fill it."""
        key = (normalize_symbol(symbol), self._binance_interval(interval))
        buffered = self._ws_closed_klines.get(key)
        if not buffered or not isinstance(rows, np.ndarray) or not rows.size:
            return rows, False, False
        span_ms = self._interval_ms(key[1])
        merged = rows
        last_open = int(merged["t"][-1])
        changed = False
        gap = False
        for row in buffered:
            open_ms = int(row[0])
            if open_ms <= last_open:
                continue
            if open_ms != last_open + span_ms:
                gap = True
                break
            one = np.asarray([row], dtype=KLINE_CACHE_DTYPE)
            merged = np.concatenate((merged, one))
            last_open = open_ms
            changed = True
        return np.ascontiguousarray(merged[-int(count):]), gap, changed

    async def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Public market REST always uses the shared direct VPS egress."""
        params = params or {}
        manager = self._proxy_manager_getter()
        if getattr(manager, "paper_only", False):
            await manager.wait_until_ready()
        # Re-read after waiting in case /real on changed the active lane.
        manager = self._proxy_manager_getter()
        is_paper = bool(getattr(manager, "paper_only", False))
        if is_paper:
            await manager.wait_until_ready()
        # PAPER and REAL share one VPS egress IP, so they must also share the
        # same Binance cooldown gate and serialized public REST request lock.
        gate = BINANCE_COOLDOWN
        http_lock = BINANCE_HTTP_LOCK

        async with self._request_lock:
            async with http_lock:
                cooldown = gate.remaining()
                if cooldown > 0:
                    raise _local_rate_limit_error(path, gate)
                spacing = gate.wait_for_request_slot(BINANCE_PUBLIC_REQUEST_SPACING_SECONDS)
                if spacing > 0:
                    await asyncio.sleep(spacing)
                if gate.remaining() > 0:
                    raise _local_rate_limit_error(path, gate)

                def request() -> tuple[int, Any, dict[str, str], str]:
                    response = self._session.get(
                        f"{self.base_url}{path}", params=params,
                        proxies=manager.request_proxies(),
                        timeout=HTTP_REQUEST_SECONDS,
                    )
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = None
                    return response.status_code, payload, dict(response.headers), response.text[:700]

                try:
                    status, payload, headers, body_text = await asyncio.to_thread(request)
                except requests.RequestException as exc:
                    manager.observe_transport_error(str(exc))
                    raise BinanceAPIError(
                        f"Transport error Binance REST {path}: {exc}",
                        status_code=None, code=None, endpoint=path,
                    ) from exc
                self._last_request_monotonic = time.monotonic()
                gate.record_request()

                used = headers.get("X-MBX-USED-WEIGHT-1M") or headers.get("x-mbx-used-weight-1m")
                API_STATS.record(path, status, used, estimate_request_weight(path, params))
                code = payload.get("code") if isinstance(payload, dict) else None
                message = payload.get("msg") if isinstance(payload, dict) else body_text
                limited = (
                    status in {418, 429}
                    or str(code) in {"-1003", "-1015"}
                    or "too many requests" in str(message).lower()
                    or "way too many requests" in str(message).lower()
                )
                if limited:
                    server_seconds, known = rate_limit_wait(type("ResponseLike", (), {
                        "headers": headers, "status_code": status, "text": body_text,
                    })())
                    cooldown = max(1.0, server_seconds + rate_limit_safety(status))
                    if not is_paper:
                        self._rest_cooldown_until = max(self._rest_cooldown_until, time.monotonic() + cooldown)
                    gate.extend(cooldown, f"HTTP {status} {path}: {message}")
                    proxy_status = status if status in {418, 429, 451} else (429 if str(code) in {"-1003", "-1015"} else status)
                    manager.observe_http(proxy_status, server_seconds)
                    raise BinanceRateLimitError(
                        f"Binance REST {path}: HTTP {status}, code={code}, {message}",
                        status_code=status or 429,
                        code=int(code) if str(code).lstrip("-").isdigit() else None,
                        endpoint=path,
                        server_cooldown_seconds=server_seconds,
                        bot_cooldown_seconds=cooldown,
                        retry_after_known=known,
                    )

        manager.observe_http(status)
        if status >= 400:
            raise BinanceAPIError(
                f"Binance REST {path}: HTTP {status}: {message}",
                status_code=status, code=int(code) if str(code).lstrip("-").isdigit() else None,
                endpoint=path,
            )
        if payload is None:
            raise RuntimeError(f"Binance REST {path}: respons JSON tidak valid")
        return payload

    @staticmethod
    def _interval_ms(interval: str) -> int:
        token = str(interval or "").strip().lower()
        aliases = {
            "5": 300_000, "5m": 300_000, "15": 900_000, "15m": 900_000,
            "60": 3_600_000, "1h": 3_600_000, "240": 14_400_000,
            "4h": 14_400_000, "d": 86_400_000, "1d": 86_400_000,
        }
        if token not in aliases:
            raise ValueError(f"Interval Binance tidak didukung: {interval}")
        return aliases[token]

    @staticmethod
    def _binance_interval(interval: str) -> str:
        token = str(interval or "").strip()
        aliases = {"5": "5m", "15": "15m", "60": "1h", "240": "4h", "D": "1d"}
        return aliases.get(token, aliases.get(token.upper(), token.lower()))

    @staticmethod
    def _pack_kline_rows(
        rows: list[list[Any]], span_ms: int, now_ms: int, *, include_forming: bool = False
    ) -> np.ndarray:
        """Convert Binance kline rows; default drops the active candle."""
        packed: list[tuple[int, float, float, float, float, float, float]] = []
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 10:
                continue
            try:
                open_ms = int(row[0])
                if open_ms > now_ms:
                    continue
                if not include_forming and open_ms + span_ms > now_ms:
                    continue  # closed candles only
                # The strategy consumes OHLC; volume is retained for audit/extension.
                values = (
                    float(row[1]), float(row[2]), float(row[3]), float(row[4]),
                    float(row[5]), float(row[7]),
                )
                if not all(math.isfinite(value) for value in values):
                    continue
                if min(values[0:4]) <= 0 or values[1] < max(values[0], values[2], values[3]):
                    continue
                if values[2] > min(values[0], values[1], values[3]):
                    continue
                packed.append((open_ms, *values))
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
        if not packed:
            return np.empty(0, dtype=KLINE_CACHE_DTYPE)
        return np.asarray(packed, dtype=KLINE_CACHE_DTYPE)

    @staticmethod
    def _merge_packed_klines(parts: list[np.ndarray], count: int) -> np.ndarray:
        nonempty = [part for part in parts if isinstance(part, np.ndarray) and part.size]
        if not nonempty:
            return np.empty(0, dtype=KLINE_CACHE_DTYPE)
        rows = nonempty[0] if len(nonempty) == 1 else np.concatenate(nonempty)
        if rows.size > 1 and np.any(rows["t"][1:] <= rows["t"][:-1]):
            order = np.argsort(rows["t"], kind="stable")
            rows = rows[order]
            # Keep the last copy of a duplicated open timestamp, matching the old dict merge.
            keep = np.r_[rows["t"][1:] != rows["t"][:-1], True]
            rows = rows[keep]
        if rows.shape[0] > count:
            rows = rows[-count:]
        return np.ascontiguousarray(rows)

    def _store_kline_cache(self, key: tuple[str, str, int], rows: np.ndarray) -> None:
        old = self._kline_cache.pop(key, None)
        if old is not None:
            self._kline_cache_candles -= int(old[1].shape[0])
        packed = np.ascontiguousarray(rows, dtype=KLINE_CACHE_DTYPE)
        self._kline_cache[key] = (time.monotonic(), packed)
        self._kline_cache_candles += int(packed.shape[0])
        self._kline_cache.move_to_end(key)
        while (len(self._kline_cache) > self._kline_cache_max_entries
               or self._kline_cache_candles > self._kline_cache_max_candles):
            _old_key, (_at, old_rows) = self._kline_cache.popitem(last=False)
            self._kline_cache_candles = max(0, self._kline_cache_candles - int(old_rows.shape[0]))

    def _kline_disk_path(self, key: tuple[str, str, int]) -> Path:
        """Return a collision-resistant cache path for the exact normalized pair.

        Do not derive identity from an ASCII-only sanitized symbol: non-ASCII
        Binance symbols would all collapse to the same filename and could load
        another contract's H1/M15 history. The digest includes symbol, interval,
        and requested count while the readable prefix remains filesystem-safe.
        """
        symbol, interval, count = key
        symbol = normalize_symbol(str(symbol))
        interval = self._binance_interval(str(interval))
        count = int(count)
        identity = f"{symbol}\0{interval}\0{count}".encode("utf-8")
        digest = hashlib.sha256(identity).hexdigest()[:24]
        safe_symbol = re.sub(r"[^A-Z0-9]", "", symbol.upper())[-20:] or "SYMBOL"
        safe_interval = re.sub(r"[^a-z0-9]", "", interval.lower()) or "interval"
        return self._kline_disk_cache_dir / f"{safe_symbol}_{safe_interval}_{count}_{digest}.npy"

    def _load_kline_disk_cache(
        self, key: tuple[str, str, int], count: int, min_rows: int | None = None
    ) -> tuple[float, np.ndarray] | None:
        """Load a validated read-only .npy memmap; disk is only a rebuildable cache."""
        path = self._kline_disk_path(key)
        try:
            stat = path.stat()
            if stat.st_size <= 0:
                raise ValueError("file cache kosong")
            # On Windows, a read-only memmap keeps the .npy file mapped. Later
            # os.replace(tmp_path, path) cannot replace a mapped destination and
            # raises WinError 5 (Access is denied). Load a regular ndarray there;
            # the in-memory LRU below is already bounded, so this remains safe.
            mmap_mode = None if os.name == "nt" else "r"
            rows = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
            if (
                not isinstance(rows, np.ndarray)
                or rows.ndim != 1
                or rows.dtype != KLINE_CACHE_DTYPE
                or rows.shape[0] < int(min_rows or count)
            ):
                try:
                    rows._mmap.close()
                except Exception:
                    pass
                raise ValueError("schema/ukuran cache tidak cocok")
            rows = rows[-int(count):]
            age_seconds = max(0.0, time.time() - stat.st_mtime)
            self._kline_disk_cache_hits += 1
            return time.monotonic() - age_seconds, rows
        except FileNotFoundError:
            self._kline_disk_cache_misses += 1
            return None
        except Exception as exc:
            self._kline_disk_cache_misses += 1
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            log.warning("[KLINE CACHE] disk cache %s diabaikan: %s", path.name, str(exc)[:120])
            return None

    def _prune_kline_disk_cache(self, keep_path: Path | None = None) -> None:
        """Bound ephemeral disk use without touching the in-memory/watch cache."""
        try:
            files = []
            total_bytes = 0
            for path in self._kline_disk_cache_dir.glob("*.npy"):
                try:
                    stat = path.stat()
                    files.append((stat.st_mtime, stat.st_size, path))
                    total_bytes += stat.st_size
                except OSError:
                    continue
            if total_bytes <= self._kline_disk_cache_max_bytes:
                return
            files.sort(key=lambda item: item[0])
            for _mtime, size, path in files:
                if total_bytes <= self._kline_disk_cache_max_bytes:
                    break
                if keep_path is not None and path == keep_path:
                    continue
                try:
                    path.unlink(missing_ok=True)
                    total_bytes -= size
                except OSError:
                    continue
        except Exception as exc:
            log.debug("[KLINE CACHE] prune disk dilewati: %s", str(exc)[:120])

    def _write_kline_disk_cache(self, key: tuple[str, str, int], rows: np.ndarray) -> None:
        """Atomically persist one compact history; failure never blocks Binance trading."""
        path = self._kline_disk_path(key)
        tmp_path: Path | None = None
        try:
            with self._kline_disk_cache_lock:
                self._kline_disk_cache_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="wb", prefix=path.name + ".", suffix=".tmp",
                    dir=self._kline_disk_cache_dir, delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    np.save(handle, rows, allow_pickle=False)
                    handle.flush()
                os.replace(tmp_path, path)
                self._kline_disk_cache_writes += 1
                self._prune_kline_disk_cache(keep_path=path)
        except Exception as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            log.warning("[KLINE CACHE] gagal menyimpan disk cache %s: %s", path.name, str(exc)[:120])

    def _adopt_disk_kline_cache(
        self, key: tuple[str, str, int], cached: tuple[float, np.ndarray]
    ) -> None:
        """Adopt a validated disk cache into the bounded RAM LRU."""
        old = self._kline_cache.pop(key, None)
        if old is not None:
            self._kline_cache_candles = max(0, self._kline_cache_candles - int(old[1].shape[0]))
        self._kline_cache[key] = cached
        self._kline_cache_candles += int(cached[1].shape[0])
        self._kline_cache.move_to_end(key)
        while (
            len(self._kline_cache) > self._kline_cache_max_entries
            or self._kline_cache_candles > self._kline_cache_max_candles
        ):
            _old_key, (_at, old_rows) = self._kline_cache.popitem(last=False)
            self._kline_cache_candles = max(0, self._kline_cache_candles - int(old_rows.shape[0]))

    async def get_klines(
        self, symbol: str, interval: str, count: int, interval_ms: int | None = None,
        *, force_refresh: bool = False, min_count: int | None = None,
    ) -> np.ndarray:
        """Single-flight wrapper; returns a read-only-by-convention compact kline array."""
        symbol = normalize_symbol(symbol)
        api_interval = self._binance_interval(interval)
        lock_key = (symbol, api_interval, 0)
        lock = self._kline_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            result = await self._get_klines_locked(
                symbol, api_interval, count, interval_ms,
                force_refresh=force_refresh, min_count=min_count,
            )
        if len(self._kline_locks) > 512:
            for old_key, old_lock in list(self._kline_locks.items()):
                if old_key != lock_key and not old_lock.locked():
                    self._kline_locks.pop(old_key, None)
                    if len(self._kline_locks) <= 384:
                        break
        return result

    async def get_klines_with_forming(
        self, symbol: str, interval: str, count: int, interval_ms: int | None = None,
    ) -> np.ndarray:
        """Return closed history plus the current row, preferring market WebSocket.

        The strategy consumes the current row's open timestamp/open price; all
        indicators, Supertrend and liquidity calculations use closed rows only.
        REST remains a safe fallback when this symbol has no current WS kline.
        """
        symbol = normalize_symbol(symbol)
        api_interval = self._binance_interval(interval)
        span_ms = int(interval_ms or self._interval_ms(api_interval))
        count = max(3, min(1500, int(count)))
        now_ms = int(time.time() * 1000)
        expected_open = (now_ms // span_ms) * span_ms

        forming = self._forming_klines.get((symbol, api_interval))
        if forming is not None and int(forming[0]) == expected_open:
            try:
                closed = await self.get_klines(symbol, api_interval, count - 1, span_ms)
            except BinanceRateLimitError:
                raise
            except Exception as exc:
                # Newly listed contracts may have fewer historical candles than
                # the requested window. Preserve the legacy fallback's shorter
                # ATR warm-up allowance instead of rejecting those symbols.
                if not getattr(exc, "insufficient_history", False):
                    raise
                closed = None
            if (
                isinstance(closed, np.ndarray)
                and closed.size >= count - 1
                and int(closed["t"][-1]) + span_ms == expected_open
            ):
                current = np.asarray([forming], dtype=KLINE_CACHE_DTYPE)
                return np.ascontiguousarray(np.concatenate((closed[-(count - 1):], current)))

        # Fallback when a current WS row has not arrived yet. Reuse the cached
        # closed history and fetch only the active candle (limit=1). On cold
        # start, keep the one-request full snapshot and seed the history cache.
        history_key = (symbol, api_interval, count - 1)
        has_history_cache = (
            (history_key in self._kline_cache
             and self._kline_cache[history_key][1].shape[0] >= count - 1)
            or self._kline_disk_path(history_key).exists()
            or any(
                cache_key[0] == symbol and cache_key[1] == api_interval
                and cached[1].shape[0] >= count - 1
                for cache_key, cached in self._kline_cache.items()
            )
        )

        if has_history_cache:
            try:
                closed = await self.get_klines(symbol, api_interval, count - 1, span_ms)
            except BinanceRateLimitError:
                raise
            except Exception as exc:
                if not getattr(exc, "insufficient_history", False):
                    raise
                closed = None

            if (
                isinstance(closed, np.ndarray)
                and closed.size >= count - 1
                and int(closed["t"][-1]) + span_ms == expected_open
            ):
                payload = None
                current = np.empty(0, dtype=KLINE_CACHE_DTYPE)
                for attempt in range(2):
                    request_now = int(time.time() * 1000)
                    payload = await self._get("/fapi/v1/klines", {
                        "symbol": symbol, "interval": api_interval,
                        "endTime": request_now + 20_000, "limit": 1,
                    })
                    if isinstance(payload, list) and payload:
                        current = self._pack_kline_rows(
                            payload, span_ms, request_now + 20_000, include_forming=True
                        )
                        if current.size and int(current["t"][-1]) == expected_open:
                            break
                    if attempt == 0:
                        await asyncio.sleep(0.8)
                        now_ms = int(time.time() * 1000)
                        new_expected_open = (now_ms // span_ms) * span_ms
                        if new_expected_open != expected_open:
                            # The candle we just crossed is now closed; update
                            # the history tail before appending the next active row.
                            closed = await self.get_klines(
                                symbol, api_interval, count - 1, span_ms
                            )
                        expected_open = new_expected_open
                if current.size and int(current["t"][-1]) == expected_open:
                    return np.ascontiguousarray(
                        np.concatenate((closed[-(count - 1):], current[-1:]))
                    )
                raise RuntimeError(
                    f"Candle aktif belum tersedia untuk {symbol} {api_interval}; "
                    f"expected_open={expected_open}; REST tidak mengembalikan candle berjalan."
                )

        # Cold start or a newly-listed symbol without a reusable full history:
        # one REST snapshot supplies closed history and the current row.
        payload = None
        rows = np.empty(0, dtype=KLINE_CACHE_DTYPE)
        for attempt in range(2):
            request_now = int(time.time() * 1000)
            try:
                payload = await self._get("/fapi/v1/klines", {
                    "symbol": symbol, "interval": api_interval,
                    "endTime": request_now + 20_000, "limit": count,
                })
                if isinstance(payload, list) and payload:
                    rows = self._pack_kline_rows(
                        payload, span_ms, request_now + 20_000, include_forming=True
                    )
                    if rows.size and int(rows["t"][-1]) == expected_open:
                        break
            except BinanceRateLimitError:
                # Never retry a request after Binance has explicitly limited the IP.
                raise
            except Exception:
                if attempt == 1:
                    raise
            if attempt == 0:
                await asyncio.sleep(0.8)
                now_ms = int(time.time() * 1000)
                expected_open = (now_ms // span_ms) * span_ms

        if not isinstance(payload, list) or not payload:
            raise RuntimeError(f"Binance tidak mengembalikan kline live untuk {symbol} {api_interval}.")
        if rows.size < max(3, min(count - 1, volumatic.ATR_LENGTH + 5)):
            raise RuntimeError(f"Kline live {symbol} {api_interval} tidak cukup: {rows.shape[0]}/{count}.")
        last_open = int(rows["t"][-1])
        now_ms = int(time.time() * 1000)
        if last_open != expected_open or not (last_open <= now_ms < last_open + span_ms):
            raise RuntimeError(
                f"Candle aktif belum dipublikasikan Binance untuk {symbol} {api_interval}; "
                f"last_open={last_open}, expected_open={expected_open}, now={now_ms}; retry pada batch berikutnya."
            )

        # Seed a bounded closed-history cache from the same fallback payload so
        # later no-WS cycles need only the single current-candle endpoint call.
        closed_rows = np.ascontiguousarray(rows[:-1])
        if closed_rows.shape[0] >= count - 1:
            cache_key = (symbol, api_interval, count - 1)
            self._store_kline_cache(cache_key, closed_rows[-(count - 1):])
            await asyncio.to_thread(
                self._write_kline_disk_cache, cache_key, self._kline_cache[cache_key][1]
            )
        return rows

    async def _get_klines_locked(
        self, symbol: str, interval: str, count: int, interval_ms: int | None = None,
        *, force_refresh: bool = False, min_count: int | None = None,
    ) -> np.ndarray:
        """Return closed USD-M klines in compact arrays; refresh only bars after the cached close."""
        symbol = normalize_symbol(symbol)
        count = max(1, min(20_000, int(count)))
        api_interval = self._binance_interval(interval)
        span_ms = int(interval_ms or self._interval_ms(api_interval))
        key = (symbol, api_interval, count)
        # `floor` = minimum rows the caller can actually work with. Recently
        # listed symbols may have fewer than `count` candles on the exchange.
        floor = min(int(min_count), count) if min_count else count
        floor = max(1, floor)
        cached_exact = self._kline_cache.get(key)
        if cached_exact is None:
            disk_cached = self._load_kline_disk_cache(key, count, floor)
            if disk_cached is not None:
                self._adopt_disk_kline_cache(key, disk_cached)
                cached_exact = self._kline_cache.get(key)

        if cached_exact is None and not force_refresh:
            reusable = [
                (cache_key, cache_value)
                for cache_key, cache_value in self._kline_cache.items()
                if cache_key[0] == symbol and cache_key[1] == api_interval
                and cache_value[1].shape[0] >= floor
            ]
            if reusable:
                _cache_key, cached = min(reusable, key=lambda item: item[1][1].shape[0])
                self._store_kline_cache(key, cached[1][-count:])
                cached_exact = self._kline_cache.get(key)

        if cached_exact and cached_exact[1].shape[0] >= floor:
            cached_rows, ws_gap, ws_changed = self._merge_ws_closed_klines(
                symbol, api_interval, cached_exact[1][-count:], count
            )
            if ws_changed:
                self._store_kline_cache(key, cached_rows)
                cached_exact = self._kline_cache.get(key)
                cached_rows = cached_exact[1][-count:]

            now_ms = int(time.time() * 1000)
            expected_last_open = (now_ms // span_ms) * span_ms - span_ms
            cache_is_current = int(cached_rows["t"][-1]) >= expected_last_open
            if not force_refresh and cache_is_current and not ws_gap:
                self._kline_cache.move_to_end(key)
                return cached_rows

            last_open = int(cached_rows["t"][-1])
            next_open = last_open + span_ms
            additions: list[np.ndarray] = []
            attempts = 0
            while next_open + span_ms <= now_ms and attempts < 24:
                attempts += 1
                remaining_closed = max(1, (now_ms - next_open) // span_ms)
                page_limit = min(1000, int(remaining_closed) + 1)
                payload = await self._get("/fapi/v1/klines", {
                    "symbol": symbol, "interval": api_interval,
                    "startTime": next_open, "limit": page_limit,
                })
                if not isinstance(payload, list) or not payload:
                    break
                page_max_open = None
                for row in payload:
                    if isinstance(row, (list, tuple)) and row:
                        try:
                            open_ms = int(row[0])
                        except (TypeError, ValueError):
                            continue
                        page_max_open = open_ms if page_max_open is None else max(page_max_open, open_ms)
                packed = self._pack_kline_rows(payload, span_ms, now_ms)
                if packed.size:
                    packed = packed[packed["t"] >= next_open]
                    if packed.size:
                        additions.append(packed)
                if page_max_open is None or len(payload) < page_limit:
                    break
                advanced = page_max_open + span_ms
                if advanced <= next_open:
                    break
                next_open = advanced

            rows = self._merge_packed_klines([cached_rows, *additions], count)
            rows, _ws_gap_after_rest, _ws_changed_after_rest = self._merge_ws_closed_klines(
                symbol, api_interval, rows, count
            )
            if rows.shape[0] < floor:
                raise RuntimeError(
                    f"Riwayat incremental Binance {symbol} {api_interval} tidak lengkap: "
                    f"{rows.shape[0]}/{count}."
                )
            self._store_kline_cache(key, rows)
            # Never block the Telegram/WebSocket event loop with disk writes.
            await asyncio.to_thread(self._write_kline_disk_cache, key, self._kline_cache[key][1])
            return self._kline_cache[key][1]

        # Cold start: convert each response page immediately and discard JSON strings.
        now_ms = int(time.time() * 1000)
        end_ms = now_ms
        chunks: list[np.ndarray] = []
        collected_count = 0
        attempts = 0
        exchange_exhausted = False
        while collected_count < count and attempts < 24:
            attempts += 1
            remaining = count - collected_count
            page_limit = min(1000, max(1, remaining + 1))
            payload = await self._get("/fapi/v1/klines", {
                "symbol": symbol, "interval": api_interval,
                "endTime": end_ms, "limit": page_limit,
            })
            if not isinstance(payload, list):
                break
            if not payload:
                exchange_exhausted = True
                break
            oldest: int | None = None
            for row in payload:
                if isinstance(row, (list, tuple)) and row:
                    try:
                        open_ms = int(row[0])
                    except (TypeError, ValueError):
                        continue
                    oldest = open_ms if oldest is None else min(oldest, open_ms)
            packed = self._pack_kline_rows(payload, span_ms, now_ms)
            if packed.size:
                chunks.append(packed)
                collected_count += int(packed.shape[0])
            if oldest is None or len(payload) < page_limit:
                exchange_exhausted = True
                break
            end_ms = oldest - 1

        rows = self._merge_packed_klines(chunks, count)
        # A short result is acceptable only when Binance has no older candles
        # (new listing); a transient partial fetch must still fail.
        need = floor if exchange_exhausted else count
        if rows.shape[0] < need:
            error = RuntimeError(
                f"Riwayat closed candle Binance {symbol} {api_interval}: {rows.shape[0]}/{count}; "
                "History OHLCV H4/D1 belum mencukupi warm-up indikator."
            )
            error.insufficient_history = True
            raise error

        self._store_kline_cache(key, rows)
        await asyncio.to_thread(self._write_kline_disk_cache, key, self._kline_cache[key][1])
        # Return the cached ndarray itself; consumer promises not to mutate it.
        return self._kline_cache[key][1]

    def kline_cache_stats(self) -> dict[str, Any]:
        approx_bytes = sum(int(rows.nbytes) for _at, rows in self._kline_cache.values())
        disk_bytes = 0
        disk_entries = 0
        try:
            for path in self._kline_disk_cache_dir.glob("*.npy"):
                try:
                    disk_bytes += path.stat().st_size
                    disk_entries += 1
                except OSError:
                    continue
        except OSError:
            pass
        return {
            "entries": len(self._kline_cache),
            "candles": self._kline_cache_candles,
            "approx_mb": round(approx_bytes / (1024 * 1024), 3),
            "max_entries": self._kline_cache_max_entries,
            "max_candles": self._kline_cache_max_candles,
            "disk_entries": disk_entries,
            "disk_mb": round(disk_bytes / (1024 * 1024), 2),
            "disk_max_mb": round(self._kline_disk_cache_max_bytes / (1024 * 1024), 0),
            "disk_hits": self._kline_disk_cache_hits,
            "disk_misses": self._kline_disk_cache_misses,
            "disk_writes": self._kline_disk_cache_writes,
            "owner": "main.py",
            "storage": "numpy_structured_array + bounded_ephemeral_npy_cache",
        }

    def trim_kline_cache(self, fraction: float = 0.5, pair: str | None = None) -> int:
        """Evict least-recently-used kline entries; fraction=1 clears matching entries."""
        fraction = max(0.0, min(1.0, float(fraction)))
        keys = [key for key in self._kline_cache if pair is None or key[0] == normalize_symbol(pair)]
        target = len(keys) if fraction >= 1.0 else int(len(keys) * fraction)
        removed = 0
        for key in keys[:target]:
            old = self._kline_cache.pop(key, None)
            if old is not None:
                self._kline_cache_candles = max(0, self._kline_cache_candles - int(old[1].shape[0]))
                removed += 1
        return removed

    def retain_kline_cache_for(self, pairs: set[str] | list[str] | tuple[str, ...]) -> int:
        """Keep only bounded compact OHLCV arrays for active H4/D1 analysis."""
        keep = {normalize_symbol(value) for value in pairs if value}
        removed = 0
        for key in list(self._kline_cache.keys()):
            if key[0] in keep:
                continue
            old = self._kline_cache.pop(key, None)
            if old is not None:
                self._kline_cache_candles = max(0, self._kline_cache_candles - int(old[1].shape[0]))
                removed += 1
        return removed

    async def get_exchange_info(self, force: bool = False) -> dict[str, SymbolMeta]:
        now = time.monotonic()
        if (
            not force
            and self._exchange_info_cache is not None
            and now - self._exchange_info_cached_at <= self._exchange_info_cache_ttl_seconds
        ):
            return self._exchange_info_cache

        payload = await self._get("/fapi/v1/exchangeInfo")

        result: dict[str, SymbolMeta] = {}

        for raw in payload.get("symbols", []):
            symbol = str(raw.get("symbol") or "").upper()
            status = str(raw.get("status") or "")
            contract_type = str(raw.get("contractType") or "")
            quote_asset = str(raw.get("quoteAsset") or "")

            # Bot ini fokus pada USDⓈ-M USDT perpetual.
            if status != "TRADING":
                continue

            if contract_type != "PERPETUAL":
                continue

            if quote_asset != "USDT":
                continue

            tick_size = Decimal("0")
            min_price = Decimal("0")
            max_price = Decimal("0")
            min_qty = Decimal("0")
            max_qty = Decimal("0")
            market_max_qty = Decimal("0")
            step_size = Decimal("0")
            min_notional = Decimal("0")
            max_notional = Decimal("0")

            for filt in raw.get("filters", []):
                kind = str(filt.get("filterType") or "")
                if kind == "PRICE_FILTER":
                    tick_size = Decimal(str(filt.get("tickSize") or "0"))
                    min_price = Decimal(str(filt.get("minPrice") or "0"))
                    max_price = Decimal(str(filt.get("maxPrice") or "0"))
                elif kind in {"LOT_SIZE", "MARKET_LOT_SIZE"}:
                    candidate_step = Decimal(str(filt.get("stepSize") or "0"))
                    candidate_min = Decimal(str(filt.get("minQty") or "0"))
                    candidate_max = Decimal(str(filt.get("maxQty") or "0"))
                    if kind == "MARKET_LOT_SIZE":
                        market_max_qty = candidate_max
                    if kind == "LOT_SIZE" or step_size <= 0:
                        step_size = candidate_step
                        min_qty = candidate_min
                        max_qty = candidate_max
                elif kind in {"MIN_NOTIONAL", "NOTIONAL"}:
                    min_notional = Decimal(str(
                        filt.get("minNotional")
                        or filt.get("notional")
                        or "0"
                    ))
                    max_notional = Decimal(str(filt.get("maxNotional") or "0"))

            result[symbol] = SymbolMeta(
                symbol=symbol,
                status=status,
                contract_type=contract_type,
                quote_asset=quote_asset,
                tick_size=tick_size,
                min_price=min_price,
                max_price=max_price,
                min_qty=min_qty,
                max_qty=max_qty,
                step_size=step_size,
                min_notional=min_notional,
                max_notional=max_notional,
                market_max_qty=market_max_qty,
                quantity_precision=int(raw.get("quantityPrecision") or 0),
                price_precision=int(raw.get("pricePrecision") or 0),
            )

        self._exchange_info_cache = result
        self._exchange_info_cached_at = time.monotonic()
        return result

    async def get_symbol_filters(self, symbol: str) -> dict[str, Any]:
        """Return current Binance symbol filters used by REAL quantity validation."""
        symbols = await self.get_exchange_info(force=False)
        meta = symbols.get(normalize_symbol(symbol))
        if meta is None:
            raise ValueError(f"{symbol} tidak ditemukan di Binance exchangeInfo.")
        return {
            "step_size": meta.step_size,
            "min_qty": meta.min_qty,
            "max_qty": meta.max_qty,
            "market_max_qty": meta.market_max_qty,
            "min_notional": meta.min_notional,
            "max_notional": meta.max_notional,
            "min_price": meta.min_price,
            "max_price": meta.max_price,
            "tick_size": meta.tick_size,
            "quantity_precision": meta.quantity_precision,
            "price_precision": meta.price_precision,
        }

    async def get_price(self, symbol: str) -> Decimal:
        payload = await self._get(
            "/fapi/v2/ticker/price",
            params={"symbol": symbol},
        )

        return parse_decimal(str(payload["price"]))

    async def get_server_time(self) -> int:
        """One-weight public probe used only to refresh Binance IP-weight headers."""
        payload = await self._get("/fapi/v1/time")
        if not isinstance(payload, dict) or payload.get("serverTime") is None:
            raise RuntimeError("Binance server time response tidak valid.")
        return int(payload["serverTime"])

    async def get_24h_tickers(self, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if (
            not force
            and self._ticker_24h_cache is not None
            and now - self._ticker_24h_cached_at <= self._ticker_24h_cache_ttl_seconds
        ):
            return self._ticker_24h_cache
        payload = await self._get("/fapi/v1/ticker/24hr")
        if not isinstance(payload, list):
            raise RuntimeError("Binance 24h ticker response bukan list.")
        self._ticker_24h_cache = [dict(row) for row in payload if isinstance(row, dict)]
        self._ticker_24h_cached_at = time.monotonic()
        return self._ticker_24h_cache


# ============================================================
# BINANCE REAL EXECUTION
# ============================================================
# REAL_EXECUTION_ENABLED is an environment-level kill switch. The bot starts
# with real_mode=False every session and requires the explicit /real on command.

class BinanceAPIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: int | None = None,
        endpoint: str = "",
        retry_after_seconds: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.endpoint = endpoint
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)

    def __str__(self) -> str:
        parts = []
        if self.status_code is not None:
            parts.append(f"HTTP {self.status_code}")
        if self.code is not None:
            parts.append(f"code {self.code}")
        if self.endpoint:
            parts.append(self.endpoint)
        prefix = " | ".join(parts)
        if prefix:
            return f"{prefix}: {super().__str__()}"
        return super().__str__()


class BinanceRateLimitError(BinanceAPIError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: int | None,
        endpoint: str,
        server_cooldown_seconds: float,
        bot_cooldown_seconds: float,
        retry_after_known: bool = False,
    ) -> None:
        self.server_cooldown_seconds = server_cooldown_seconds
        self.bot_cooldown_seconds = bot_cooldown_seconds
        self.retry_after_known = bool(retry_after_known)
        super().__init__(
            message,
            status_code=status_code,
            code=code,
            endpoint=endpoint,
            retry_after_seconds=(
                server_cooldown_seconds
                if self.retry_after_known
                else None
            ),
        )


class MarketEntryRejected(Exception):
    """Definitive refusal: no MARKET order exists for this setup and none will be sent."""

    def __init__(self, reason: str, detail: str = "", *, result: str = "CANCELED", notify: bool = True) -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail or reason
        self.result = result
        self.notify = notify


class BinanceRealClient:
    """Signed USD-M Futures client used only when /real is ON."""

    def __init__(self) -> None:
        self.base_url = BINANCE_REAL_REST_BASE
        self.api_key = BINANCE_API_KEY
        self.api_secret = BINANCE_API_SECRET
        self.recv_window = BINANCE_RECV_WINDOW
        self._time_offset_ms = 0
        self._time_sync_at_monotonic = 0.0
        self._time_sync_rtt_ms: float | None = None
        self._time_sync_lock = asyncio.Lock()
        self._time_sync_interval_seconds = 600.0
        self._cooldown_until = 0.0
        self._server_cooldown_until = 0.0
        self._early_cooldown_until = 0.0
        self._request_lock = asyncio.Lock()
        self._dual_side_position: bool | None = None
        # Snapshot terakhir dari Futures balance. Semua consumer lokal (autostop
        # dan /trade) membaca cache ini agar tidak melakukan request berulang.
        self.last_balance: dict[str, Any] | None = None
        self.last_balance_at: float | None = None
        # Position snapshot per symbol; dipakai sebagai filter awal sebelum final
        # safety-check fresh pada saat real entry.
        self.last_positions: dict[str, list[dict[str, Any]]] = {}
        self.last_positions_at: dict[str, float] = {}

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_secret)

    @property
    def cooldown_remaining(self) -> float:
        return max(0.0, self._cooldown_until - time.monotonic())

    @property
    def server_cooldown_remaining(self) -> float:
        return max(0.0, self._server_cooldown_until - time.monotonic())

    @property
    def early_cooldown_remaining(self) -> float:
        return max(0.0, self._early_cooldown_until - time.monotonic())

    def apply_cooldown(self, server_seconds: float, bot_seconds: float) -> None:
        now = time.monotonic()
        self._cooldown_until = max(self._cooldown_until, now + bot_seconds)
        self._early_cooldown_until = max(self._early_cooldown_until, now + server_seconds)
        self._server_cooldown_until = max(
            self._server_cooldown_until,
            now + server_seconds + BINANCE_RATE_LIMIT_PRIORITY_SAFETY_SECONDS,
        )

    def _signed_query(self, params: dict[str, Any]) -> dict[str, Any]:
        """Build a signed payload with a timestamp as close as possible to send time."""
        result = dict(params)
        # Always refresh timestamp here. _request calls this inside request_once,
        # after all asyncio locks and Binance pacing delays have completed.
        result["timestamp"] = int(time.time() * 1000) + self._time_offset_ms
        result.setdefault("recvWindow", self.recv_window)

        query = urlencode(result)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        result["signature"] = signature
        return result

    @staticmethod
    def _parse_retry_after(response: requests.Response) -> float | None:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return max(0.0, value)

    @staticmethod
    def _extract_binance_error(response: requests.Response) -> tuple[int | None, str]:
        try:
            body = response.json()
        except ValueError:
            body = {}
        code = body.get("code") if isinstance(body, dict) else None
        msg = body.get("msg") if isinstance(body, dict) else None
        return (
            int(code) if isinstance(code, (int, float, str)) and str(code).lstrip("-").isdigit() else None,
            str(msg or response.text[:700] or "Unknown Binance API error"),
        )

    async def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        signed: bool = True,
        retry_timestamp_error: bool = True,
        _timing: dict[str, float] | None = None,
        _timeout_seconds: float | None = None,
    ) -> Any:
        if not REAL_EXECUTION_ENABLED:
            raise BinanceAPIError(
                "REAL_EXECUTION_ENABLED=0; private Binance API dinonaktifkan oleh environment.",
                endpoint=path,
            )
        if signed and not self.configured:
            raise BinanceAPIError(
                "BINANCE_API_KEY / BINANCE_API_SECRET belum tersedia di environment.",
                endpoint=path,
            )

        if signed and retry_timestamp_error:
            await self._ensure_time_sync()

        remaining = max(
            BINANCE_COOLDOWN.remaining(),
            (self.early_cooldown_remaining if REAL_EARLY.get() else self.server_cooldown_remaining)
            if REAL_PRIORITY.get() else self.cooldown_remaining,
        )
        if remaining > 0:
            blocked = BinanceRateLimitError(
                f"REST Binance sedang ditahan oleh rate-limit cooldown ({remaining:.0f}s tersisa).",
                status_code=429,
                code=None,
                endpoint=path,
                server_cooldown_seconds=remaining,
                bot_cooldown_seconds=remaining,
                retry_after_known=False,
            )
            blocked.internal = True
            raise blocked

        base_params = dict(params or {})
        headers = {"Accept": "application/json"}
        if signed:
            headers["X-MBX-APIKEY"] = self.api_key

        def request_once() -> requests.Response:
            # Do not create the signed timestamp before acquiring the request
            # locks/pacing slot: a busy scanner can otherwise make it stale
            # while the request waits locally.
            payload = self._signed_query(base_params) if signed else base_params
            kwargs: dict[str, Any] = {
                "headers": headers,
                "timeout": max(3.0, float(_timeout_seconds)) if _timeout_seconds is not None else HTTP_REQUEST_SECONDS,
            }
            if method.upper() in {"GET", "DELETE"}:
                kwargs["params"] = payload
            else:
                kwargs["data"] = payload
                kwargs["headers"] = {
                    **headers,
                    "Content-Type": "application/x-www-form-urlencoded",
                }
            if _timing is not None:
                _timing["started_wall_ms"] = time.time() * 1000.0
                _timing["started_monotonic"] = time.monotonic()
            try:
                response = requests.request(
                    method.upper(),
                    f"{self.base_url}{path}",
                    proxies=PROXY_MANAGER.request_proxies(),
                    **kwargs,
                )
            finally:
                if _timing is not None:
                    _timing["finished_monotonic"] = time.monotonic()
            return response

        fc_lane = FORCED_CLOSE_PRIORITY.get()
        async with (_FC_NULL_LOCK if fc_lane else self._request_lock):
            async with (FC_SEMAPHORE if fc_lane else BINANCE_HTTP_LOCK):
                cooldown = BINANCE_COOLDOWN.remaining()
                if cooldown > 0:
                    raise _local_rate_limit_error(path)
                spacing = 0.0 if fc_lane else BINANCE_COOLDOWN.wait_for_request_slot(BINANCE_PUBLIC_REQUEST_SPACING_SECONDS)
                if spacing > 0:
                    await asyncio.sleep(spacing)
                if BINANCE_COOLDOWN.remaining() > 0:
                    raise _local_rate_limit_error(path)
                try:
                    response = await asyncio.to_thread(request_once)
                except requests.RequestException as exc:
                    PROXY_MANAGER.observe_transport_error(str(exc))
                    raise BinanceAPIError(
                        f"Transport error Binance: {exc}", endpoint=path,
                    ) from exc
                except (OSError, TimeoutError) as exc:
                    raise BinanceAPIError(
                        f"Transport error Binance: {exc}", endpoint=path,
                    ) from exc
                BINANCE_COOLDOWN.record_request()

                code, msg = self._extract_binance_error(response)
                API_STATS.record(
                    path, response.status_code,
                    response.headers.get("X-MBX-USED-WEIGHT-1M"),
                    estimate_request_weight(path, base_params),
                )
                is_rate_limited = (
                    response.status_code in {418, 429}
                    or code in {-1003, -1015}
                    or "too many requests" in str(msg).lower()
                    or "way too many requests" in str(msg).lower()
                )
                if is_rate_limited:
                    server_seconds, retry_known = rate_limit_wait(response, self._time_offset_ms)
                    bot_seconds = max(1.0, server_seconds + rate_limit_safety(response.status_code))
                    self.apply_cooldown(server_seconds, bot_seconds)
                    BINANCE_COOLDOWN.extend(bot_seconds, f"HTTP {response.status_code} {path}: {msg}")
                    proxy_status = response.status_code if response.status_code in {418, 429, 451} else (429 if code in {-1003, -1015} else response.status_code)
                    PROXY_MANAGER.observe_http(proxy_status, server_seconds)
                    raise BinanceRateLimitError(
                        msg,
                        status_code=response.status_code or 429,
                        code=code,
                        endpoint=path,
                        server_cooldown_seconds=server_seconds,
                        bot_cooldown_seconds=bot_seconds,
                        retry_after_known=retry_known,
                    )

        PROXY_MANAGER.observe_http(response.status_code)
        if response.status_code >= 400:
            code, msg = self._extract_binance_error(response)
            if code == -1021 and retry_timestamp_error:
                log.warning(
                    "[BINANCE TIME] received -1021 on %s; resynchronizing server clock and retrying once.",
                    path,
                )
                try:
                    offset_ms, rtt_ms = await self.sync_server_time(force=True, samples=3)
                    log.info(
                        "[BINANCE TIME] resynchronized after -1021 | offset=%+dms | best_rtt=%.1fms | retry=%s",
                        offset_ms, rtt_ms, path,
                    )
                    return await self._request(
                        method,
                        path,
                        base_params,
                        signed=signed,
                        retry_timestamp_error=False,
                        _timeout_seconds=_timeout_seconds,
                    )
                except BinanceRateLimitError:
                    raise
                except Exception as sync_exc:
                    raise BinanceAPIError(
                        f"{msg}; sinkronisasi waktu Binance gagal: {type(sync_exc).__name__}: {sync_exc}",
                        status_code=response.status_code,
                        code=code,
                        endpoint=path,
                    ) from sync_exc

            raise BinanceAPIError(
                msg,
                status_code=response.status_code,
                code=code,
                endpoint=path,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise BinanceAPIError(
                "Respons Binance bukan JSON valid.",
                status_code=response.status_code,
                endpoint=path,
            ) from exc

    async def sync_server_time(
        self, *, force: bool = False, samples: int = 3,
    ) -> tuple[int, float]:
        """Estimate Binance clock offset using request-midpoint timing.

        Each sample records its timestamps inside the worker thread immediately
        around the actual HTTP call, so local queue/pacing delays are excluded.
        The lowest-RTT sample is selected to minimize proxy/network asymmetry.
        """
        sample_count = max(1, min(5, int(samples)))
        async with self._time_sync_lock:
            age = time.monotonic() - self._time_sync_at_monotonic
            if (
                not force
                and self._time_sync_at_monotonic > 0
                and age < self._time_sync_interval_seconds
            ):
                return self._time_offset_ms, float(self._time_sync_rtt_ms or 0.0)

            best: tuple[float, int, float] | None = None
            for _ in range(sample_count):
                timing: dict[str, float] = {}
                body = await self._request(
                    "GET", "/fapi/v1/time", {}, signed=False,
                    retry_timestamp_error=False, _timing=timing, _timeout_seconds=10.0,
                )
                try:
                    server_ms = int(body["serverTime"])
                    started_wall_ms = float(timing["started_wall_ms"])
                    started_mono = float(timing["started_monotonic"])
                    finished_mono = float(timing["finished_monotonic"])
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise BinanceAPIError(
                        "Sampel sinkronisasi waktu Binance tidak lengkap.",
                        endpoint="/fapi/v1/time",
                    ) from exc

                rtt_ms = max(0.0, (finished_mono - started_mono) * 1000.0)
                local_midpoint_ms = started_wall_ms + (rtt_ms / 2.0)
                offset_ms = int(round(server_ms - local_midpoint_ms))
                if best is None or rtt_ms < best[0]:
                    best = (rtt_ms, offset_ms, float(server_ms))

            if best is None:
                raise BinanceAPIError(
                    "Binance tidak memberikan sampel waktu yang valid.",
                    endpoint="/fapi/v1/time",
                )

            self._time_sync_rtt_ms = best[0]
            self._time_offset_ms = best[1]
            self._time_sync_at_monotonic = time.monotonic()
            log.info(
                "[BINANCE TIME] synchronized | offset=%+dms | best_rtt=%.1fms | samples=%d",
                self._time_offset_ms, self._time_sync_rtt_ms, sample_count,
            )
            return self._time_offset_ms, self._time_sync_rtt_ms

    async def _ensure_time_sync(self) -> None:
        """Refresh the Binance clock offset periodically before signed requests."""
        age = time.monotonic() - self._time_sync_at_monotonic
        if self._time_sync_at_monotonic <= 0 or age >= self._time_sync_interval_seconds:
            await self.sync_server_time(force=False, samples=1)

    async def _public_server_time(self) -> int:
        # Backward-compatible helper; the robust synchronizer owns offset updates.
        body = await self._request(
            "GET", "/fapi/v1/time", {}, signed=False,
            retry_timestamp_error=False,
        )
        return int(body["serverTime"])

    async def _user_stream_request(self, method: str, listen_key: str | None = None) -> dict[str, Any]:
        """Create/renew USD-M listenKey; API-key header only, no HMAC signature."""
        if not REAL_EXECUTION_ENABLED:
            raise BinanceAPIError("REAL_EXECUTION_ENABLED=0; user stream REAL dinonaktifkan.", endpoint="/fapi/v1/listenKey")
        if not self.configured:
            raise BinanceAPIError("BINANCE_API_KEY / BINANCE_API_SECRET belum tersedia.", endpoint="/fapi/v1/listenKey")
        path = "/fapi/v1/listenKey"
        params = {"listenKey": listen_key} if method.upper() == "PUT" and listen_key else {}
        async with self._request_lock:
            async with BINANCE_HTTP_LOCK:
                cooldown = BINANCE_COOLDOWN.remaining()
                if cooldown > 0:
                    raise _local_rate_limit_error(path)
                spacing = BINANCE_COOLDOWN.wait_for_request_slot(BINANCE_PUBLIC_REQUEST_SPACING_SECONDS)
                if spacing > 0:
                    await asyncio.sleep(spacing)
                if BINANCE_COOLDOWN.remaining() > 0:
                    raise _local_rate_limit_error(path)

                def request_once() -> requests.Response:
                    return requests.request(
                        method.upper(), f"{self.base_url}{path}",
                        headers={"X-MBX-APIKEY": self.api_key, "Accept": "application/json"},
                        params=params or None,
                        proxies=PROXY_MANAGER.request_proxies(),
                        timeout=HTTP_REQUEST_SECONDS,
                    )

                try:
                    response = await asyncio.to_thread(request_once)
                except requests.RequestException as exc:
                    PROXY_MANAGER.observe_transport_error(str(exc))
                    raise BinanceAPIError(f"User stream transport error: {exc}", endpoint=path) from exc
                BINANCE_COOLDOWN.record_request()

                code, message = self._extract_binance_error(response)
                API_STATS.record(
                    path, response.status_code,
                    response.headers.get("X-MBX-USED-WEIGHT-1M"),
                    estimate_request_weight(path, params),
                )
                is_rate_limited = (
                    response.status_code in {418, 429}
                    or code in {-1003, -1015}
                    or "too many requests" in str(message).lower()
                    or "way too many requests" in str(message).lower()
                )
                if is_rate_limited:
                    server_seconds, retry_known = rate_limit_wait(response, self._time_offset_ms)
                    bot_seconds = max(1.0, server_seconds + rate_limit_safety(response.status_code))
                    self.apply_cooldown(server_seconds, bot_seconds)
                    BINANCE_COOLDOWN.extend(bot_seconds, f"HTTP {response.status_code} {path}: {message}")
                    proxy_status = response.status_code if response.status_code in {418, 429, 451} else (429 if code in {-1003, -1015} else response.status_code)
                    PROXY_MANAGER.observe_http(proxy_status, server_seconds)
                    raise BinanceRateLimitError(
                        message, status_code=response.status_code or 429, code=code, endpoint=path,
                        server_cooldown_seconds=server_seconds, bot_cooldown_seconds=bot_seconds,
                        retry_after_known=retry_known,
                    )
        PROXY_MANAGER.observe_http(response.status_code)
        if response.status_code >= 400:
            code, message = self._extract_binance_error(response)
            raise BinanceAPIError(message, status_code=response.status_code, code=code, endpoint=path)
        try:
            payload = response.json()
        except ValueError as exc:
            raise BinanceAPIError("User stream response bukan JSON valid.", endpoint=path) from exc
        if not isinstance(payload, dict):
            raise BinanceAPIError("User stream response tidak valid.", endpoint=path)
        return payload

    async def create_user_stream(self) -> str:
        payload = await self._user_stream_request("POST")
        listen_key = str(payload.get("listenKey") or "").strip()
        if not listen_key:
            raise BinanceAPIError("Binance tidak mengembalikan listenKey.", endpoint="/fapi/v1/listenKey")
        return listen_key

    async def keepalive_user_stream(self, listen_key: str) -> str:
        payload = await self._user_stream_request("PUT", listen_key)
        return str(payload.get("listenKey") or listen_key)

    async def get_futures_balance(self) -> list[dict[str, Any]]:
        """Read USD-M Futures balance and refresh the local USDT cache."""
        payload = await self._request("GET", "/fapi/v3/balance")
        if not isinstance(payload, list):
            raise BinanceAPIError(
                "Respons /fapi/v3/balance tidak berbentuk list.",
                endpoint="/fapi/v3/balance",
            )
        rows = [item for item in payload if isinstance(item, dict)]
        usdt = next(
            (row for row in rows if str(row.get("asset") or "").upper() == "USDT"),
            None,
        )
        if usdt is not None:
            self.last_balance = dict(usdt)
            self.last_balance_at = time.monotonic()
        return rows

    def cached_usdt_balance(self) -> dict[str, Any] | None:
        """Return the latest Binance USDT balance without making a REST request."""
        return dict(self.last_balance) if self.last_balance is not None else None

    def cached_position(self, symbol: str, desired_side: str | None = None) -> dict[str, Any] | None:
        """Return a fresh cached non-zero position for symbol/direction, if known."""
        key = symbol.upper()
        cached_at = self.last_positions_at.get(key)
        if cached_at is None or time.monotonic() - cached_at > POSITION_CACHE_MAX_AGE_SECONDS:
            return None
        rows = self.last_positions.get(key, [])
        if not rows:
            return None
        dual = bool(self._dual_side_position)
        target_side = (
            ("LONG" if desired_side == "BUY" else "SHORT")
            if dual and desired_side in {"BUY", "SELL"}
            else None
        )
        for item in rows:
            if target_side is not None and str(item.get("positionSide") or "BOTH") != target_side:
                continue
            amount = item.get("_position_amount_decimal")
            if not isinstance(amount, Decimal):
                try:
                    amount = parse_signed_decimal(str(amount or item.get("positionAmt") or "0"))
                except (InvalidOperation, ValueError):
                    continue
            if amount == 0:
                continue
            if not dual and desired_side in {"BUY", "SELL"}:
                if desired_side == "BUY" and amount <= 0:
                    continue
                if desired_side == "SELL" and amount >= 0:
                    continue
            return dict(item)
        return None

    async def get_account_info(self) -> dict[str, Any]:
        payload = await self._request("GET", "/fapi/v2/account")
        if not isinstance(payload, dict):
            raise BinanceAPIError(
                "Respons /fapi/v2/account tidak berbentuk object.",
                endpoint="/fapi/v2/account",
            )
        positions = payload.get("positions") or []
        cached_by_symbol: dict[str, list[dict[str, Any]]] = {}
        for item in positions:
            if not isinstance(item, dict):
                continue
            symbol = str(item.get("symbol") or "").upper()
            if not symbol:
                continue
            try:
                amount = parse_signed_decimal(str(item.get("positionAmt") or "0"))
            except ValueError:
                continue
            if amount == 0:
                continue
            copied = dict(item)
            copied["_abs_position_amt"] = abs(amount)
            copied["_position_amount_decimal"] = amount
            cached_by_symbol.setdefault(symbol, []).append(copied)
        now_mono = time.monotonic()
        self.last_positions = cached_by_symbol
        self.last_positions_at = {symbol: now_mono for symbol in cached_by_symbol}
        sides = {
            str(item.get("positionSide") or "")
            for item in positions
            if isinstance(item, dict)
        }
        if {"LONG", "SHORT"} & sides:
            self._dual_side_position = True
        elif "BOTH" in sides:
            self._dual_side_position = False
        return payload

    async def get_account_config(self) -> dict[str, Any]:
        payload = await self._request("GET", "/fapi/v1/accountConfig")
        if isinstance(payload, dict) and "dualSidePosition" in payload:
            self._dual_side_position = bool(payload["dualSidePosition"])
        return payload

    async def ensure_position_mode(self) -> bool:
        if self._dual_side_position is None:
            await self.get_account_config()
        return bool(self._dual_side_position)

    async def set_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        payload = await self._request(
            "POST",
            "/fapi/v1/leverage",
            {"symbol": symbol, "leverage": leverage},
        )
        if not isinstance(payload, dict):
            raise BinanceAPIError(
                "Respons leverage Binance tidak valid.",
                endpoint="/fapi/v1/leverage",
            )
        return payload

    async def get_order(self, symbol: str, *, order_id: int | None = None, client_order_id: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"symbol": symbol}
        if order_id is not None:
            params["orderId"] = order_id
        elif client_order_id:
            params["origClientOrderId"] = client_order_id
        else:
            raise ValueError("order_id atau client_order_id harus tersedia.")
        payload = await self._request("GET", "/fapi/v1/order", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons order Binance tidak valid.", endpoint="/fapi/v1/order")
        return payload

    async def get_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params = {"symbol": symbol} if symbol else None
        payload = await self._request(
            "GET",
            "/fapi/v1/openOrders",
            params,
        )
        if not isinstance(payload, list):
            raise BinanceAPIError("Respons openOrders Binance tidak valid.", endpoint="/fapi/v1/openOrders")
        return [item for item in payload if isinstance(item, dict)]

    async def cancel_order(self, symbol: str, *, order_id: int | None = None, client_order_id: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"symbol": symbol}
        if order_id is not None:
            params["orderId"] = order_id
        elif client_order_id:
            params["origClientOrderId"] = client_order_id
        else:
            raise ValueError("order_id atau client_order_id harus tersedia.")
        payload = await self._request("DELETE", "/fapi/v1/order", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons cancel order Binance tidak valid.", endpoint="/fapi/v1/order")
        return payload

    async def place_algo_order(
        self, *, symbol: str, side: str, order_type: str, trigger_price: Decimal,
        position_side: str, client_algo_id: str, working_type: str = "CONTRACT_PRICE",
    ) -> dict[str, Any]:
        """Submit a close-position Futures conditional order (SL/TP)."""
        working_type = str(working_type or "").upper()
        if working_type not in {"MARK_PRICE", "CONTRACT_PRICE"}:
            raise ValueError(f"working_type tidak valid: {working_type!r}")
        params: dict[str, Any] = {
            "algoType": "CONDITIONAL", "symbol": symbol, "side": side,
            "type": order_type, "triggerPrice": decimal_to_str(trigger_price),
            "workingType": working_type, "closePosition": "true",
            "clientAlgoId": client_algo_id,
        }
        if position_side and position_side != "BOTH":
            params["positionSide"] = position_side
        payload = await self._request("POST", "/fapi/v1/algoOrder", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons Algo Order Binance tidak valid.", endpoint="/fapi/v1/algoOrder")
        return payload

    async def get_algo_order(
        self, *, symbol: str, algo_id: int | None = None,
        client_algo_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"symbol": symbol}
        if algo_id is not None:
            params["algoId"] = algo_id
        elif client_algo_id:
            params["clientAlgoId"] = client_algo_id
        else:
            raise ValueError("algo_id atau client_algo_id harus tersedia.")
        payload = await self._request("GET", "/fapi/v1/algoOrder", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons query Algo Order Binance tidak valid.", endpoint="/fapi/v1/algoOrder")
        return payload

    async def get_open_algo_orders(self, symbol: str) -> list[dict[str, Any]]:
        """List live USD-M conditional Algo Orders for one symbol (weight 1)."""
        pair = normalize_symbol(symbol)
        if not pair:
            raise ValueError("Symbol wajib diisi untuk openAlgoOrders.")
        # The USD-M endpoint takes only the symbol filter (plus the signed
        # request metadata injected by _request); algoType is not a documented
        # request parameter for GET /openAlgoOrders.
        payload = await self._request(
            "GET", "/fapi/v1/openAlgoOrders",
            {"symbol": pair},
        )
        if not isinstance(payload, list):
            raise BinanceAPIError(
                "Respons openAlgoOrders Binance tidak berbentuk list.",
                endpoint="/fapi/v1/openAlgoOrders",
            )
        return [item for item in payload if isinstance(item, dict)]

    async def cancel_algo_order(
        self, *, symbol: str, algo_id: int | None = None,
        client_algo_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"symbol": symbol}
        if algo_id is not None:
            params["algoId"] = algo_id
        elif client_algo_id:
            params["clientAlgoId"] = client_algo_id
        else:
            raise ValueError("algo_id atau client_algo_id harus tersedia.")
        payload = await self._request("DELETE", "/fapi/v1/algoOrder", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons cancel Algo Order Binance tidak valid.", endpoint="/fapi/v1/algoOrder")
        return payload

    async def place_limit_entry(
        self, *, symbol: str, side: str, quantity: Decimal, price: Decimal,
        position_side: str, client_order_id: str,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "symbol": symbol, "side": side, "type": "LIMIT", "timeInForce": "GTC",
            "quantity": format_qty(quantity), "price": decimal_to_str(price),
            "newClientOrderId": client_order_id, "newOrderRespType": "RESULT",
        }
        if position_side:
            params["positionSide"] = position_side
        payload = await self._request("POST", "/fapi/v1/order", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons limit entry Binance tidak valid.", endpoint="/fapi/v1/order")
        return payload

    async def place_market_entry(
        self,
        *,
        symbol: str,
        side: str,
        quantity: Decimal,
        position_side: str,
        client_order_id: str,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": format_qty(quantity),
            "newClientOrderId": client_order_id,
            "newOrderRespType": "RESULT",
        }
        if position_side:
            params["positionSide"] = position_side
        payload = await self._request("POST", "/fapi/v1/order", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons market entry Binance tidak valid.", endpoint="/fapi/v1/order")
        return payload

    async def get_positions(self, symbol: str) -> list[dict[str, Any]]:
        payload = await self._request(
            "GET",
            "/fapi/v2/positionRisk",
            {"symbol": symbol},
            _timeout_seconds=BINANCE_POSITION_SYNC_TIMEOUT_SECONDS,
        )
        if not isinstance(payload, list):
            raise BinanceAPIError(
                "Respons positionRisk Binance tidak valid.",
                endpoint="/fapi/v2/positionRisk",
            )

        result: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            if str(item.get("symbol") or "") != symbol:
                continue
            try:
                amount = parse_signed_decimal(str(item.get("positionAmt") or "0"))
            except ValueError:
                continue
            if amount == 0:
                continue
            copied = dict(item)
            copied["_abs_position_amt"] = abs(amount)
            copied["_position_amount_decimal"] = amount
            result.append(copied)
        self.last_positions[symbol.upper()] = [dict(item) for item in result]
        self.last_positions_at[symbol.upper()] = time.monotonic()
        return result

    async def get_position(self, symbol: str, desired_side: str) -> dict[str, Any] | None:
        dual = await self.ensure_position_mode()
        target_side = (
            "LONG" if desired_side == "BUY" else "SHORT"
        ) if dual else "BOTH"

        positions = await self.get_positions(symbol)
        for item in positions:
            if str(item.get("positionSide") or "BOTH") != target_side:
                continue

            amount = item.get("_position_amount_decimal")
            if not isinstance(amount, Decimal):
                try:
                    amount = parse_signed_decimal(str(amount or "0"))
                except ValueError:
                    continue

            if amount == 0:
                continue

            # In ONE-WAY mode BOTH represents the signed actual position:
            # positive = LONG, negative = SHORT.
            if not dual:
                if desired_side == "BUY" and amount <= 0:
                    continue
                if desired_side == "SELL" and amount >= 0:
                    continue

            return item

        return None

    async def place_market_close(
        self,
        *,
        symbol: str,
        position: dict[str, Any],
        entry_direction: str,
        new_client_order_id: str | None = None,
    ) -> dict[str, Any]:
        dual = await self.ensure_position_mode()
        position_side = str(position.get("positionSide") or "BOTH")
        quantity = parse_decimal(str(position["_abs_position_amt"]))
        side = "SELL" if entry_direction == "BUY" else "BUY"

        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": format_qty(quantity),
            "newOrderRespType": "RESULT",
        }
        if new_client_order_id:
            if len(new_client_order_id) > 36:
                raise ValueError("newClientOrderId melebihi batas 36 karakter.")
            params["newClientOrderId"] = new_client_order_id
        if dual:
            params["positionSide"] = position_side
        else:
            params["positionSide"] = "BOTH"
            params["reduceOnly"] = "true"

        payload = await self._request("POST", "/fapi/v1/order", params)
        if not isinstance(payload, dict):
            raise BinanceAPIError("Respons market close Binance tidak valid.", endpoint="/fapi/v1/order")
        return payload


# ============================================================
# BINANCE WEBSOCKET MARKET DATA
# ============================================================

class BinanceWebSocket:
    """
    Satu koneksi market WebSocket untuk seluruh symbol aktif.

    Streams:
        <symbol>@aggTrade       untuk harga / entry trade aktif
        <symbol>@kline_15m     untuk sinyal/pending trace M15
        <symbol>@kline_5m      untuk proteksi posisi aktif
        <symbol>@kline_1h      untuk forced exit EMA H1
        !markPrice@arr@1s      satu stream global

    Symbol dikirim lowercase sesuai format Binance.
    """

    def __init__(
        self,
        on_price,
        on_kline=None,
        proxy_manager_getter: Any | None = None,
    ) -> None:
        self.on_price = on_price
        self.on_kline = on_kline
        self._proxy_manager_getter = proxy_manager_getter or (lambda: PROXY_MANAGER)

        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._ws = None
        self._expected_route_disconnect = False

        self._desired_symbols: set[str] = set()  # union; retained for status/backward compatibility
        self._desired_trade_symbols: set[str] = set()
        self._desired_kline_symbols: set[str] = set()
        self._desired_protection_symbols: set[str] = set()  # FILLED positions: M5 SL/TP
        self._desired_h1_symbols: set[str] = set()  # FILLED positions: H1 EMA inverse-cross exit
        self._subscribed_symbols: set[str] = set()  # aggTrade
        self._subscribed_kline_symbols: set[str] = set()  # M15 scanner/pending trace
        self._subscribed_protection_symbols: set[str] = set()  # active-position M5 protection candles
        self._subscribed_h1_symbols: set[str] = set()  # active-position H1 EMA exit candles

        self._command_lock = asyncio.Lock()

        # Runtime market-event ordering guard. Binance may reconnect and
        # deliver an event after a connection transition; stale events must
        # never be allowed to move a setup backwards/forwards in time.
        self._last_market_event_key: dict[str, tuple[int, int]] = {}

        self.connected = False
        self.last_message_at: datetime | None = None
        self.reconnect_count = 0
        self._outage_notice_active = False

    @property
    def status(self) -> str:
        if self.connected:
            if self.last_message_at is None or not self._desired_symbols:
                return "CONNECTED"
            age = (
                now_utc() - self.last_message_at
            ).total_seconds()

            if age > PRICE_STALE_SECONDS:
                return "STALE"

            return "LIVE"

        if self._task is not None and not self._task.done():
            if self.reconnect_count > 0:
                return "RECONNECTING"
            return "CONNECTING"

        return "OFFLINE"

    def symbols(self) -> list[str]:
        return sorted(self._desired_symbols)

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return

        self._stop.clear()

        self._task = asyncio.create_task(
            self._run(),
            name="binance-market-ws",
        )

    async def stop(self) -> None:
        self._stop.set()

        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                log.exception("Gagal menutup Binance WebSocket.")

        task = self._task

        if task is not None:
            try:
                await asyncio.wait_for(
                    task,
                    timeout=5,
                )
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass
            except Exception:
                log.exception(
                    "WebSocket task berhenti dengan error."
                )

        self._task = None
        self._ws = None
        self.connected = False
        self._subscribed_symbols.clear()
        self._subscribed_kline_symbols.clear()
        self._subscribed_protection_symbols.clear()
        self._subscribed_h1_symbols.clear()
        self._desired_symbols.clear()
        self._desired_trade_symbols.clear()
        self._desired_kline_symbols.clear()
        self._desired_protection_symbols.clear()
        self._desired_h1_symbols.clear()
        self._last_market_event_key.clear()

    async def set_symbols(
        self,
        symbols: set[str] | list[str] | tuple[str, ...],
        *,
        scanner_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
        protection_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
        h1_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Reconcile aggTrade, M15 pending, M5 protection and H1 EMA-exit streams."""
        trade = {normalize_symbol(value) for value in symbols if str(value).strip()}
        scanner = {normalize_symbol(value) for value in (scanner_symbols or ()) if str(value).strip()}
        protection = {normalize_symbol(value) for value in (protection_symbols or ()) if str(value).strip()}
        h1 = {normalize_symbol(value) for value in (h1_symbols or ()) if str(value).strip()}
        old_trade = set(self._desired_trade_symbols)
        old_scanner = set(self._desired_kline_symbols)
        old_protection = set(self._desired_protection_symbols)
        old_h1 = set(self._desired_h1_symbols)
        self._desired_trade_symbols = trade
        self._desired_kline_symbols = scanner
        self._desired_protection_symbols = protection
        self._desired_h1_symbols = h1
        self._desired_symbols = trade | scanner | protection | h1
        if not self.connected or self._ws is None:
            return

        batch_size = 100  # Binance control-message rate remains below the exchange limit.
        plans = (
            (self._subscribed_symbols, trade, "aggTrade"),
            (self._subscribed_kline_symbols, scanner, SIGNAL_STREAM),
            (self._subscribed_protection_symbols, protection, "kline_5m"),
            (self._subscribed_h1_symbols, h1, "kline_1h"),
        )
        for subscribed, desired, stream_type in plans:
            remove = sorted(subscribed - desired)
            add = sorted(desired - subscribed)
            for start in range(0, len(remove), batch_size):
                await self._send_unsubscribe(remove[start:start + batch_size], stream_type)
                await asyncio.sleep(0.25)
            for start in range(0, len(add), batch_size):
                await self._send_subscribe(add[start:start + batch_size], stream_type)
                await asyncio.sleep(0.25)

        if old_trade != trade or old_scanner != scanner or old_protection != protection or old_h1 != h1:
            log.info(
                "[WS] subscriptions reconciled | aggTrade=%s M15=%s M5-position=%s H1-exit=%s total=%s",
                len(trade), len(scanner), len(protection), len(h1), len(self._desired_symbols),
            )

    async def add_symbol(self, symbol: str) -> None:
        symbol = normalize_symbol(symbol)
        if not symbol or symbol in self._desired_trade_symbols:
            return
        self._desired_trade_symbols.add(symbol)
        self._desired_symbols.add(symbol)
        if self.connected and self._ws is not None:
            sent = await self._send_subscribe([symbol])
            if not sent:
                log.warning(
                    "Subscribe aggTrade %s ditunda; akan diselaraskan saat reconnect.", symbol
                )

    async def remove_symbol(self, symbol: str) -> None:
        symbol = normalize_symbol(symbol)
        self._desired_trade_symbols.discard(symbol)
        self._desired_kline_symbols.discard(symbol)
        self._desired_protection_symbols.discard(symbol)
        self._desired_h1_symbols.discard(symbol)
        self._desired_symbols = (self._desired_trade_symbols | self._desired_kline_symbols
                                 | self._desired_protection_symbols | self._desired_h1_symbols)
        if self.connected and self._ws is not None:
            if symbol in self._subscribed_symbols:
                await self._send_unsubscribe([symbol])
            if symbol in self._subscribed_kline_symbols:
                await self._send_unsubscribe([symbol], SIGNAL_STREAM)
            if symbol in self._subscribed_protection_symbols:
                await self._send_unsubscribe([symbol], "kline_5m")
            if symbol in self._subscribed_h1_symbols:
                await self._send_unsubscribe([symbol], "kline_1h")

    async def _send_request(
        self,
        method: str,
        symbols: list[str],
        stream_type: str = "aggTrade",
    ) -> bool:
        """
        Kirim SUBSCRIBE/UNSUBSCRIBE.

        Return True kalau payload benar-benar terkirim, False kalau
        koneksi ternyata sudah tertutup (server menutup 1000/OK,
        close handshake timeout, dsb). Kasus "koneksi sudah tertutup"
        BUKAN exception yang perlu di-propagate: loop _run() akan
        reconnect sendiri lalu _resubscribe_all() mengirim ulang semua
        simbol di _desired_symbols.
        """
        if self._ws is None or not self.connected:
            return False

        if not symbols:
            return False

        # Scanner symbols use kline_15m; only actual active trade symbols use
        # aggTrade. Global mark price remains a single stream for price guards.
        params = [f"{symbol.lower()}@{stream_type}" for symbol in symbols]

        payload = {
            "method": method,
            "params": params,
            "id": int(time.time() * 1000) % 2_000_000_000,
        }

        async with self._command_lock:
            # Ambil ulang referensi setelah lock: selama menunggu lock,
            # _run() bisa saja sudah menutup koneksi dan mengosongkan _ws.
            ws = self._ws

            if ws is None or not self.connected or bool(getattr(ws, "closed", False)):
                return False

            try:
                await ws.send(
                    json.dumps(payload)
                )
            except (
                ConnectionClosed,
                ConnectionError,
                OSError,
            ) as exc:
                # Tandai koneksi mati supaya tidak ada send lain yang
                # menabrak socket yang sama sebelum _run() sempat
                # membersihkan state-nya.
                self.connected = False

                if method == "UNSUBSCRIBE" and isinstance(exc, ConnectionClosed):
                    log.info(
                        "[WS] UNSUBSCRIBE %s dilewati karena socket Binance sudah closed; desired subscription state dipertahankan dan reconnect akan menyelaraskan ulang.",
                        ",".join(symbols),
                    )
                else:
                    log.warning(
                        "Gagal kirim %s ke Binance WebSocket (koneksi sudah tertutup): %s",
                        method,
                        exc,
                    )

                return False

        return True

    async def _send_subscribe(
        self,
        symbols: list[str],
        stream_type: str = "aggTrade",
    ) -> bool:
        sent = await self._send_request("SUBSCRIBE", symbols, stream_type)
        if sent:
            target = (
                self._subscribed_kline_symbols if stream_type == SIGNAL_STREAM else
                self._subscribed_protection_symbols if stream_type == "kline_5m" else
                self._subscribed_h1_symbols if stream_type == "kline_1h" else
                self._subscribed_symbols
            )
            target.update(normalize_symbol(symbol) for symbol in symbols)
        return sent

    async def _send_unsubscribe(
        self,
        symbols: list[str],
        stream_type: str = "aggTrade",
    ) -> bool:
        sent = await self._send_request("UNSUBSCRIBE", symbols, stream_type)
        if sent:
            target = (
                self._subscribed_kline_symbols if stream_type == SIGNAL_STREAM else
                self._subscribed_protection_symbols if stream_type == "kline_5m" else
                self._subscribed_h1_symbols if stream_type == "kline_1h" else
                self._subscribed_symbols
            )
            target.difference_update(normalize_symbol(symbol) for symbol in symbols)
        return sent

    async def _send_global_markprice_stream(self) -> None:
        """Subscribe once to Binance's all-symbol mark-price array stream."""
        if self._ws is None or not self.connected:
            return
        payload = {
            "method": "SUBSCRIBE",
            "params": ["!markPrice@arr@1s"],
            "id": int(time.time() * 1000) % 2_000_000_000,
        }
        async with self._command_lock:
            ws = self._ws
            if ws is None or not self.connected:
                return
            await ws.send(json.dumps(payload))

    async def _resubscribe_all(self) -> None:
        self._subscribed_symbols.clear()
        self._subscribed_kline_symbols.clear()
        self._subscribed_protection_symbols.clear()
        self._subscribed_h1_symbols.clear()
        trade_symbols = sorted(self._desired_trade_symbols)
        scanner_symbols = sorted(self._desired_kline_symbols)
        protection_symbols = sorted(self._desired_protection_symbols)
        h1_symbols = sorted(self._desired_h1_symbols)
        # One global mark-price stream plus small batches of active trades and
        # scanner kline streams. This remains comfortably below 1,024 streams
        # for the configured 522-symbol universe + normal active-trade count.
        await self._send_global_markprice_stream()
        batch_size = 100
        for symbols, stream_type in (
            (trade_symbols, "aggTrade"),
            (scanner_symbols, SIGNAL_STREAM),
            (protection_symbols, "kline_5m"),
            (h1_symbols, "kline_1h"),
        ):
            for start in range(0, len(symbols), batch_size):
                if self._stop.is_set():
                    break
                await self._send_subscribe(symbols[start:start + batch_size], stream_type)
                await asyncio.sleep(0.25)

    async def _handle_market_event(self, data: dict[str, Any]) -> None:
        event_type = str(data.get("e") or "")
        if event_type == "kline":
            symbol = normalize_symbol(str(data.get("s") or ""))
            kline = data.get("k")
            if symbol and isinstance(kline, dict) and self.on_kline is not None:
                try:
                    result = self.on_kline(symbol, kline)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    log.debug("[WS/KLINE] gagal memproses %s %s", symbol, kline.get("i"), exc_info=True)
            return
        if event_type not in {"aggTrade", "markPriceUpdate"}:
            return
        symbol = normalize_symbol(str(data.get("s") or ""))
        price_raw = str(data.get("p") or "")
        event_time_ms = int(data.get("E") or data.get("T") or int(time.time() * 1000))
        try:
            aggregate_trade_id = int(data.get("a")) if event_type == "aggTrade" else -1
        except (TypeError, ValueError):
            aggregate_trade_id = -1
        if not symbol or not price_raw:
            return
        event_key = (event_time_ms, aggregate_trade_id)
        last_key = self._last_market_event_key.get(symbol)
        if last_key is not None and event_key <= last_key:
            return
        self._last_market_event_key[symbol] = event_key
        try:
            price = parse_decimal(price_raw)
        except ValueError:
            log.warning("Harga WebSocket tidak valid: %s", price_raw)
            return
        await self.on_price(symbol, price, event_time_ms, aggregate_trade_id)

    async def _run(self) -> None:
        backoff = WS_RECONNECT_MIN

        while not self._stop.is_set():
            proxy_manager = self._proxy_manager_getter()
            proxy_generation = int(proxy_manager.generation)
            try:
                if getattr(proxy_manager, "paper_only", False):
                    await proxy_manager.wait_until_ready()
                log.info(
                    "Menghubungkan Binance WebSocket: %s | lane=%s | route=%s",
                    BINANCE_WS_BASE,
                    "SHARED-VPS-DIRECT",
                    proxy_manager.describe(),
                )

                async with ws_connect(
                    BINANCE_WS_BASE,
                    **proxy_manager.ws_kwargs(),
                    # Binance sends server ping frames; websockets automatically replies.
                    # Disable client keepalive to avoid client/server ping races that can
                    # produce a misleading 1011 keepalive timeout during command sends.
                    ping_interval=None,
                    ping_timeout=None,
                    close_timeout=3,
                    max_queue=2048,
                ) as ws:
                    self._ws = ws
                    self._expected_route_disconnect = False
                    if (
                        self._proxy_manager_getter() is not proxy_manager
                        or int(proxy_manager.generation) != proxy_generation
                    ):
                        self._expected_route_disconnect = True
                        raise ConnectionError("Egress berubah saat market WebSocket sedang connect; reconnect pada route terbaru.")
                    self.connected = True
                    self.last_message_at = now_utc()
                    self.reconnect_count += 1
                    if self._outage_notice_active:
                        log.warning("BINANCE MARKET WS RECOVERED: koneksi tersambung kembali setelah gangguan.")
                        self._outage_notice_active = False

                    log.info(
                        "Binance WebSocket connected. reconnect=%s",
                        self.reconnect_count,
                    )

                    await self._resubscribe_all()

                    backoff = WS_RECONNECT_MIN

                    while not self._stop.is_set():
                        if (
                            self._proxy_manager_getter() is not proxy_manager
                            or int(proxy_manager.generation) != proxy_generation
                        ):
                            self._expected_route_disconnect = True
                            raise ConnectionError("Proxy route berubah; market WebSocket reconnect pada lane terbaru.")
                        try:
                            raw = await asyncio.wait_for(
                                ws.recv(),
                                timeout=PRICE_STALE_SECONDS + 30,
                            )
                        except asyncio.TimeoutError:
                            # Pair sepi bisa tanpa trade >45s; cek koneksi via ping.
                            try:
                                pong_waiter = await ws.ping()
                                await asyncio.wait_for(pong_waiter, timeout=10)
                            except Exception as exc:
                                raise ConnectionError(
                                    "Ping WebSocket tidak dibalas."
                                ) from exc
                            self.last_message_at = now_utc()
                            continue

                        if raw is None:
                            raise ConnectionError(
                                "WebSocket menerima close."
                            )

                        self.last_message_at = now_utc()

                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            log.warning(
                                "WebSocket payload bukan JSON."
                            )
                            continue

                        # SUBSCRIBE response:
                        # {"result": null, "id": ...}
                        #
                        # /market/stream memakai combined-stream subscription dan
                        # membungkus event sebagai {"stream":"...","data":{...}}.
                        # Parser tetap menerima raw payload untuk kompatibilitas.
                        # Combined !markPrice@arr@1s frames contain a list;
                        # individual aggTrade frames contain one dictionary.
                        data = payload.get("data", payload) if isinstance(payload, dict) else payload
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict):
                                    await self._handle_market_event(item)
                        elif isinstance(data, dict):
                            await self._handle_market_event(data)

            except asyncio.CancelledError:
                break

            except (
                ConnectionClosed,
                asyncio.TimeoutError,
                ConnectionError,
                OSError,
            ) as exc:
                # ConnectionClosed (termasuk ConnectionClosedOK 1000)
                # adalah putus koneksi normal, mis. server Binance
                # menutup koneksi berkala. Cukup reconnect, bukan ERROR.
                if self._stop.is_set():
                    break
                if self._expected_route_disconnect:
                    self._expected_route_disconnect = False
                    log.info("[WS MARKET] koneksi lama ditutup normal karena route berganti; reconnect melalui egress baru")
                elif not self._outage_notice_active:
                    self._outage_notice_active = True
                    if getattr(proxy_manager, "paper_only", False):
                        proxy_manager.observe_transport_error(f"WS market: {exc}")
                    log.warning("Binance WebSocket terputus; reconnect otomatis berjalan: %s", exc)

            except Exception as exc:
                if self._stop.is_set():
                    break
                proxy_manager.observe_transport_error(f"WS market: {exc}")

                log.exception(
                    "Error Binance WebSocket: %s",
                    exc,
                )

            finally:
                self.connected = False
                self._ws = None
                self._subscribed_symbols.clear()
                self._subscribed_kline_symbols.clear()
                self._subscribed_protection_symbols.clear()

            if self._stop.is_set():
                break

            await asyncio.sleep(backoff)

            backoff = min(
                backoff * 2,
                WS_RECONNECT_MAX,
            )


# ============================================================
# GITHUB STORE
# ============================================================

class BinanceUserDataWebSocket:
    """Private USD-M user stream for authoritative order/fill notifications.

    REST is used only to create/renew the listenKey. Once connected, order
    updates continue over WebSocket during an HTTP 418/429 cooldown.
    """
    def __init__(self, real_client: BinanceRealClient, on_event) -> None:
        self.real = real_client
        self.on_event = on_event
        self.listen_key: str | None = None
        self.connected = False
        self.last_message_at: datetime | None = None
        self.last_keepalive_monotonic = 0.0
        self.reconnect_count = 0
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._ws = None
        self._expected_route_disconnect = False
        self._outage_notice_active = False
        self._start_lock = asyncio.Lock()
        self._permission_retry_event = asyncio.Event()
        self._permission_blocked_generation: int | None = None
        self._permission_notice_generations: set[int] = set()
        self._manual_retry_required = False
        # listenKey is a short-lived bearer credential. Store only on the local
        # runtime filesystem (never GitHub) so a process restart during an IP ban
        # can reconnect while the existing key remains valid.
        self._state_path = BASE_DIR / "data" / "private_user_stream_state.json"
        # Fresh-engine policy: never restore a private listenKey from a prior /try.

    def _load_local_state(self) -> None:
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            key = str(payload.get("listen_key") or "").strip()
            expires_at = float(payload.get("expires_at") or 0)
            if key and expires_at > time.time() + 30:
                self.listen_key = key
                # The persisted expiry is one hour after the last successful
                # start/ping. Recover elapsed lifetime accurately so a /try
                # reload does not accidentally let the key expire before the
                # next 45-minute keepalive.
                remaining_lifetime = max(0.0, min(3600.0, expires_at - time.time()))
                elapsed_since_keepalive = max(0.0, 3600.0 - remaining_lifetime)
                self.last_keepalive_monotonic = time.monotonic() - elapsed_since_keepalive
        except Exception:
            pass

    def _save_local_state(self) -> None:
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            temp = self._state_path.with_suffix(".tmp")
            temp.write_text(json.dumps({
                "listen_key": self.listen_key or "",
                "expires_at": time.time() + 3600 if self.listen_key else 0,
                "updated_at": iso_utc(),
            }), encoding="utf-8")
            os.replace(temp, self._state_path)
        except Exception:
            log.debug("Tidak dapat menyimpan user-stream listenKey lokal", exc_info=True)

    @property
    def status(self) -> str:
        if self.connected:
            return "LIVE"
        if self._task is not None and not self._task.done():
            return "RECONNECTING" if self.reconnect_count else "CONNECTING"
        return "OFFLINE"

    def require_manual_retry(self) -> None:
        """Hold private listenKey creation/reconnect until the user confirms /real on."""
        self._manual_retry_required = True
        self._permission_retry_event.clear()

    async def start(self) -> None:
        async with self._start_lock:
            if self._task is not None and not self._task.done():
                # /real on is an explicit approval after the user updates the IP whitelist.
                self._permission_retry_event.set()
                return
            self._stop.clear()
            self._manual_retry_required = False
            self._permission_retry_event.clear()
            # Keep listenKey creation inside _run(): HTTP 401/-2015 is handled
            # there with a per-route pause instead of failing /real on and looping.
            self._task = asyncio.create_task(self._run(), name="binance-private-user-stream")

    async def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                log.debug("Private WebSocket close: %s", traceback.format_exc(limit=1))
        task = self._task
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=5)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass
            except Exception:
                log.exception("Private user stream shutdown error")
        self._task = None
        self._ws = None
        self.connected = False

    async def _user_stream_ws_api(self, method: str) -> str:
        """Use the USD-M WebSocket API to start/ping a listenKey when REST is banned.

        This is a low-frequency fallback (weight 1) and is not treated as a
        guaranteed way around an IP ban. If Binance blocks it too, the existing
        private stream is left running and REST reconciliation takes over later.
        """
        if not self.real.configured:
            raise BinanceAPIError("API key REAL belum tersedia untuk user-stream WS API.")
        request_id = uuid4().hex
        payload = {
            "id": request_id,
            "method": method,
            "params": {"apiKey": self.real.api_key},
        }
        async with ws_connect(
            BINANCE_WS_API_BASE, **PROXY_MANAGER.ws_kwargs(),
            ping_interval=None, ping_timeout=None, close_timeout=3, max_queue=16,
        ) as ws:
            await ws.send(json.dumps(payload))
            raw = await asyncio.wait_for(ws.recv(), timeout=12.0)
        response = json.loads(raw)
        if str(response.get("id") or "") != request_id:
            raise RuntimeError("Respons userDataStream WS API memiliki request ID berbeda.")
        if int(response.get("status") or 0) != 200:
            error = response.get("error") or response
            error_code = error.get("code") if isinstance(error, dict) else None
            error_message = error.get("msg") if isinstance(error, dict) else None
            parsed_code = (
                int(error_code)
                if isinstance(error_code, (int, float, str))
                and str(error_code).lstrip("-").isdigit()
                else None
            )
            if parsed_code is not None:
                raise BinanceAPIError(
                    str(error_message or error),
                    status_code=int(response.get("status") or 400),
                    code=parsed_code,
                    endpoint=f"WS_API/{method}",
                )
            raise RuntimeError(f"userDataStream WS API {method} ditolak: {error}")
        result = response.get("result") or {}
        key = str(result.get("listenKey") or self.listen_key or "").strip()
        if not key:
            raise RuntimeError(f"userDataStream WS API {method} tidak mengembalikan listenKey.")
        return key

    def _invalidate_listen_key(self, reason: str) -> None:
        """Forget an exchange-rejected listenKey so the next loop creates a fresh one."""
        old_key_present = bool(self.listen_key)
        self.listen_key = None
        self.last_keepalive_monotonic = 0.0
        self._save_local_state()
        log.warning(
            "[USER WS] listenKey tidak valid/expired; key lokal dibuang dan akan dibuat ulang | reason=%s | had_key=%s",
            str(reason)[:220], old_key_present,
        )

    async def _renew_key_if_due(self) -> bool:
        """Renew the active key; False means the current socket must reconnect with a new key."""
        if not self.listen_key:
            return False
        if time.monotonic() - self.last_keepalive_monotonic < BINANCE_USER_STREAM_KEEPALIVE_SECONDS:
            return True
        if BINANCE_COOLDOWN.remaining() > 0:
            # Prefer WebSocket API keepalive during an HTTP REST ban. It is
            # attempted only on the 45-minute keepalive cadence, not per tick.
            # A transient failure is backed off by five minutes; an invalid key
            # is discarded immediately so it cannot be reused on reconnect.
            try:
                self.listen_key = await self._user_stream_ws_api("userDataStream.ping")
                self.last_keepalive_monotonic = time.monotonic()
                self._save_local_state()
                log.info("[USER WS] listenKey renewed through WebSocket API during REST cooldown")
            except BinanceAPIError as exc:
                if exc.code == -1125:
                    self._invalidate_listen_key(str(exc))
                    return False
                self.last_keepalive_monotonic = time.monotonic() - BINANCE_USER_STREAM_KEEPALIVE_SECONDS + 300.0
                log.info("[USER WS] keepalive tertunda selama REST cooldown; retry dalam 5 menit | %s", exc)
            except Exception as exc:
                self.last_keepalive_monotonic = time.monotonic() - BINANCE_USER_STREAM_KEEPALIVE_SECONDS + 300.0
                log.info("[USER WS] keepalive tertunda selama REST cooldown; retry dalam 5 menit | %s", exc)
            return True

        try:
            renewed_key = await self.real.keepalive_user_stream(self.listen_key)
        except BinanceAPIError as exc:
            if exc.code == -1125:
                self._invalidate_listen_key(str(exc))
                return False
            raise
        self.listen_key = renewed_key or self.listen_key
        self.last_keepalive_monotonic = time.monotonic()
        self._save_local_state()
        log.info("[USER WS] listenKey renewed")
        return True

    # The private stream carries only ORDER_TRADE_UPDATE / ACCOUNT_UPDATE /
    # ALGO_UPDATE events. Market ticks are handled exclusively by the public
    # BinanceWebSocket class; keeping a duplicate market handler here would
    # reference callbacks/state that this private-stream class does not own.

    async def _wait_for_permission_retry(self, exc: BinanceAPIError) -> None:
        """Hold listenKey retries until the user explicitly repeats /real on."""
        generation = int(PROXY_MANAGER.generation)
        self._permission_blocked_generation = generation
        self._manual_retry_required = True
        if generation not in self._permission_notice_generations:
            self._permission_notice_generations.add(generation)
            log.error(
                "[USER WS] listenKey ditolak HTTP %s / code %s pada route generation %s; "
                "retry dihentikan sampai IP whitelist diperbaiki dan /real on diulang. (%s)",
                exc.status_code or 401, exc.code, generation, str(exc)[:220],
            )
        while not self._stop.is_set():
            if self._permission_retry_event.is_set():
                self._permission_retry_event.clear()
                self._manual_retry_required = False
                log.info("[USER WS] retry listenKey diminta secara manual melalui /real on")
                break
            try:
                await asyncio.wait_for(self._permission_retry_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                continue
        self._permission_blocked_generation = None

    async def _run(self) -> None:
        backoff = WS_RECONNECT_MIN
        while not self._stop.is_set():
            if self._manual_retry_required:
                while not self._stop.is_set() and self._manual_retry_required:
                    if self._permission_retry_event.is_set():
                        self._permission_retry_event.clear()
                        self._manual_retry_required = False
                        break
                    try:
                        await asyncio.wait_for(self._permission_retry_event.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        continue
            if self._stop.is_set():
                break
            try:
                if not self.listen_key:
                    if BINANCE_COOLDOWN.remaining() > 0:
                        # If no persisted listenKey survived /try or restart,
                        # attempt the native WS API start endpoint once per
                        # cooldown retry interval. This may also be rate-limited;
                        # failure is non-fatal and REST reconciliation remains.
                        try:
                            self.listen_key = await self._user_stream_ws_api("userDataStream.start")
                            self.last_keepalive_monotonic = time.monotonic()
                            self._save_local_state()
                        except Exception as exc:
                            log.info("[USER WS] userDataStream.start belum tersedia saat REST cooldown; retry terjadwal | %s", exc)
                            await asyncio.sleep(max(300.0, min(900.0, BINANCE_COOLDOWN.remaining() or 300.0)))
                            continue
                    else:
                        self.listen_key = await self.real.create_user_stream()
                        self.last_keepalive_monotonic = time.monotonic()
                        self._save_local_state()

                query = urlencode({"listenKey": self.listen_key, "events": "ORDER_TRADE_UPDATE/ACCOUNT_UPDATE"})
                url = f"{BINANCE_PRIVATE_WS_BASE}?{query}"
                log.info("[USER WS] connecting private order stream")
                async with ws_connect(
                    url, **PROXY_MANAGER.ws_kwargs(),
                    ping_interval=None, ping_timeout=None, close_timeout=3, max_queue=2048,
                ) as ws:
                    self._ws = ws
                    self._expected_route_disconnect = False
                    self.connected = True
                    self.last_message_at = now_utc()
                    self.reconnect_count += 1
                    if self._outage_notice_active:
                        log.warning("[USER WS] RECOVERED: koneksi private tersambung kembali setelah gangguan.")
                        self._outage_notice_active = False
                    backoff = WS_RECONNECT_MIN
                    log.info("[USER WS] connected; reconnect=%s", self.reconnect_count)

                    while not self._stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
                        except asyncio.TimeoutError:
                            if not await self._renew_key_if_due():
                                # Binance rejected/expired this key. Exit the
                                # current socket; the outer loop will POST a
                                # fresh listenKey before reconnecting.
                                break
                            continue
                        if raw is None:
                            raise ConnectionError("Private user stream closed by Binance")
                        self.last_message_at = now_utc()
                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
                            payload = payload["data"]
                        if not isinstance(payload, dict):
                            continue
                        event_name = str(payload.get("e") or "")
                        if event_name == "listenKeyExpired":
                            log.warning("[USER WS] listenKey expired; create a new one after cooldown")
                            self.listen_key = None
                            self._save_local_state()
                            break
                        if event_name in {"ORDER_TRADE_UPDATE", "ACCOUNT_UPDATE", "ALGO_UPDATE", "MARGIN_CALL"}:
                            try:
                                await self.on_event(payload)
                            except Exception:
                                log.exception("[USER WS] order/account event handler failed")
                        if not await self._renew_key_if_due():
                            # Do not reconnect with a listenKey already rejected
                            # by the keepalive endpoint.
                            break

            except asyncio.CancelledError:
                break
            except BinanceRateLimitError as exc:
                log.info("[USER WS] listenKey operation ditahan rate governor | remaining=%.0fs | %s", BINANCE_COOLDOWN.remaining(), exc)
            except BinanceAPIError as exc:
                if exc.code == -2015:
                    await self._wait_for_permission_retry(exc)
                    backoff = WS_RECONNECT_MIN
                    continue
                if not self._stop.is_set():
                    if self._expected_route_disconnect:
                        self._expected_route_disconnect = False
                        log.info("[USER WS] sesi lama berakhir saat route berganti; reconnect memakai egress baru: %s", exc)
                    else:
                        log.warning("[USER WS] API stream ditolak; retry bertahap: %s", exc)
            except (ConnectionClosed, asyncio.TimeoutError, ConnectionError, OSError) as exc:
                if not self._stop.is_set():
                    if self._expected_route_disconnect:
                        self._expected_route_disconnect = False
                        log.info("[USER WS] koneksi lama ditutup normal karena route berganti; reconnect melalui egress baru")
                    elif not self._outage_notice_active:
                        self._outage_notice_active = True
                        PROXY_MANAGER.observe_transport_error(f"WS user: {exc}")
                        log.warning("[USER WS] terputus; reconnect otomatis berjalan: %s", exc)
            except Exception as exc:
                if not self._stop.is_set():
                    if self._expected_route_disconnect:
                        self._expected_route_disconnect = False
                        log.info("[USER WS] sesi lama berakhir saat route berganti; reconnect melalui egress baru: %s", exc)
                    else:
                        PROXY_MANAGER.observe_transport_error(f"WS user: {exc}")
                        log.exception("[USER WS] unexpected error: %s", exc)
            finally:
                self.connected = False
                self._ws = None

            if self._stop.is_set():
                break
            wait = BINANCE_COOLDOWN.remaining()
            await asyncio.sleep(max(wait, backoff))
            backoff = min(backoff * 2, WS_RECONNECT_MAX)


class GitHubStore:
    """Serialized, rate-aware GitHub Contents API client.

    All mutating requests are serialized and paced. Transient 5xx/network errors,
    GitHub rate limits, and repository-rule timeout responses receive bounded
    retries. Durable queuing is owned by TradingEngine, so this client never
    silently treats a failed remote write as success.
    """

    def __init__(self) -> None:
        self.token = GITHUB_TOKEN
        self.repo_name = REPO_NAME
        self.branch = GITHUB_BRANCH
        self._write_lock = asyncio.Lock()
        self._last_mutation_at = 0.0
        self._minimum_mutation_spacing = 1.0
        self._request_attempts = 5

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2026-03-10",
        }

    def _url(self, path: str) -> str:
        encoded = "/".join(quote(part, safe="") for part in path.strip("/").split("/"))
        return f"{GITHUB_API}/repos/{self.repo_name}/contents/{encoded}"

    @staticmethod
    def _retry_delay(response: requests.Response | None, attempt: int, *, rate_limit: bool = False) -> float:
        headers = response.headers if response is not None else {}
        retry_after = headers.get("Retry-After")
        if retry_after:
            try:
                return max(1.0, min(900.0, float(retry_after)))
            except (TypeError, ValueError):
                pass
        remaining = str(headers.get("X-RateLimit-Remaining") or "").strip()
        if remaining == "0":
            try:
                reset_at = float(headers.get("X-RateLimit-Reset") or 0)
                if reset_at > 0:
                    return max(1.0, min(3600.0, reset_at - time.time()))
            except (TypeError, ValueError):
                pass
        if rate_limit:
            # GitHub recommends at least one minute for secondary rate limits
            # when Retry-After / primary reset headers are absent.
            return min(900.0, 60.0 * (2 ** max(0, attempt - 1)))
        return min(60.0, 1.5 * (2 ** max(0, attempt - 1)))

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(1, self._request_attempts + 1):
            response: requests.Response | None = None
            try:
                response = requests.request(method, url, **kwargs)
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self._request_attempts:
                    break
                delay = self._retry_delay(None, attempt)
                log.info("[GITHUB] %s transport error (%d/%d); retry %.1fs: %s", method, attempt, self._request_attempts, delay, exc)
                time.sleep(delay)
                continue

            status = int(response.status_code)
            if status == 409:
                # Contents API conflicts require a fresh SHA, handled by caller.
                return response

            body_lower = str(response.text or "").lower()
            retryable_5xx = status in {500, 502, 503, 504}
            rate_limited = status == 429 or (
                status == 403 and (
                    response.headers.get("Retry-After") is not None
                    or str(response.headers.get("X-RateLimit-Remaining") or "") == "0"
                    or "rate limit" in body_lower
                    or "secondary rate limit" in body_lower
                    or "abuse detection" in body_lower
                )
            )
            rules_timeout = status == 403 and (
                "rule did not run because of a timeout" in body_lower
                or ("rule" in body_lower and "timeout" in body_lower)
            )
            if (retryable_5xx or rate_limited or rules_timeout) and attempt < self._request_attempts:
                delay = self._retry_delay(response, attempt, rate_limit=rate_limited)
                if rules_timeout and not rate_limited:
                    delay = min(60.0, 5.0 * (2 ** (attempt - 1)))
                log.info(
                    "[GITHUB] %s HTTP %s (%d/%d); retry in %.1fs",
                    method, status, attempt, self._request_attempts, delay,
                )
                time.sleep(delay)
                continue
            return response

        detail = str(last_error) if last_error else "request retry limit reached"
        raise RuntimeError(f"GitHub {method} transport gagal setelah retry: {detail}")

    async def _pace_mutation(self) -> None:
        delay = self._minimum_mutation_spacing - (time.monotonic() - self._last_mutation_at)
        if delay > 0:
            await asyncio.sleep(delay)
        self._last_mutation_at = time.monotonic()

    async def get_file(self, path: str) -> tuple[bytes | None, str | None]:
        def request() -> tuple[bytes | None, str | None]:
            response = self._request_with_retry(
                "GET", self._url(path), headers=self._headers(),
                params={"ref": self.branch}, timeout=GITHUB_REQUEST_SECONDS,
            )
            if response.status_code == 404:
                return None, None
            if response.status_code >= 400:
                raise RuntimeError(f"GitHub GET {path}: HTTP {response.status_code}: {response.text[:700]}")
            body = response.json()
            if body.get("type") != "file":
                raise RuntimeError(f"GitHub path bukan file: {path}")
            content = str(body.get("content") or "").replace("\n", "")
            sha = str(body.get("sha") or "")
            if not content and int(body.get("size") or 0) > 0:
                raw_headers = dict(self._headers())
                raw_headers["Accept"] = "application/vnd.github.raw+json"
                raw_response = self._request_with_retry(
                    "GET", self._url(path), headers=raw_headers,
                    params={"ref": self.branch}, timeout=GITHUB_REQUEST_SECONDS,
                )
                if raw_response.status_code >= 400:
                    raise RuntimeError(f"GitHub GET raw {path}: HTTP {raw_response.status_code}: {raw_response.text[:700]}")
                return raw_response.content, sha
            try:
                decoded = base64.b64decode(content)
            except Exception as exc:
                raise RuntimeError(f"GitHub file {path} gagal di-decode.") from exc
            return decoded, sha
        return await asyncio.to_thread(request)

    async def list_dir(self, path: str) -> list[str]:
        def request() -> list[str]:
            response = self._request_with_retry(
                "GET", self._url(path), headers=self._headers(),
                params={"ref": self.branch}, timeout=GITHUB_REQUEST_SECONDS,
            )
            if response.status_code == 404:
                return []
            if response.status_code >= 400:
                raise RuntimeError(f"GitHub LIST {path}: HTTP {response.status_code}: {response.text[:500]}")
            body = response.json()
            if not isinstance(body, list):
                return []
            return [str(item.get("name")) for item in body if item.get("type") == "file"]
        return await asyncio.to_thread(request)

    async def delete_file(self, path: str, commit_message: str) -> bool:
        async with self._write_lock:
            for _attempt in range(5):
                _current, sha = await self.get_file(path)
                if not sha:
                    return False
                payload = {"message": commit_message, "sha": sha, "branch": self.branch}
                await self._pace_mutation()
                def request() -> requests.Response:
                    return self._request_with_retry(
                        "DELETE", self._url(path), headers=self._headers(), json=payload,
                        timeout=GITHUB_REQUEST_SECONDS,
                    )
                response = await asyncio.to_thread(request)
                if response.status_code == 404:
                    return False
                if response.status_code == 409:
                    await asyncio.sleep(min(0.5 * (2 ** _attempt), 4.0))
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(f"GitHub DELETE {path}: HTTP {response.status_code}: {response.text[:700]}")
                return True
            raise RuntimeError(f"GitHub gagal menghapus {path}: SHA conflict berulang.")

    async def replace_file(self, path: str, content: bytes, commit_message: str) -> str:
        """Create/update one Contents API file, serially and with fresh-SHA retries."""
        async with self._write_lock:
            for attempt in range(5):
                _current, sha = await self.get_file(path)
                payload = {
                    "message": commit_message,
                    "content": base64.b64encode(content).decode("ascii"),
                    "branch": self.branch,
                }
                if sha:
                    payload["sha"] = sha
                await self._pace_mutation()
                def request() -> requests.Response:
                    return self._request_with_retry(
                        "PUT", self._url(path), headers=self._headers(), json=payload,
                        timeout=GITHUB_REQUEST_SECONDS,
                    )
                response = await asyncio.to_thread(request)
                if response.status_code == 409:
                    delay = min(0.75 * (2 ** attempt), 8.0)
                    log.info("[GITHUB] SHA conflict %s; refetching latest SHA in %.2fs", path, delay)
                    await asyncio.sleep(delay)
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(f"GitHub PUT {path}: HTTP {response.status_code}: {response.text[:900]}")
                body = response.json()
                return str((body.get("commit") or {}).get("sha") or "")
            raise RuntimeError(f"GitHub PUT {path}: SHA conflict tetap terjadi setelah 5 percobaan.")

    async def append_text_file(self, path: str, addition: str, commit_message: str) -> str:
        """Atomic read/append/write for callers that still use a remote-only journal."""
        async with self._write_lock:
            for attempt in range(5):
                current, sha = await self.get_file(path)
                if current is None:
                    content = "# Trading Journal\n\n" + addition.lstrip("\n")
                else:
                    old_text = current.decode("utf-8", errors="replace")
                    if old_text and not old_text.endswith("\n"):
                        old_text += "\n"
                    content = old_text + addition
                payload = {
                    "message": commit_message,
                    "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                    "branch": self.branch,
                }
                if sha:
                    payload["sha"] = sha
                await self._pace_mutation()
                def request() -> requests.Response:
                    return self._request_with_retry(
                        "PUT", self._url(path), headers=self._headers(), json=payload,
                        timeout=GITHUB_REQUEST_SECONDS,
                    )
                response = await asyncio.to_thread(request)
                if response.status_code == 409:
                    await asyncio.sleep(min(0.75 * (2 ** attempt), 8.0))
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(f"GitHub PUT {path}: HTTP {response.status_code}: {response.text[:900]}")
                body = response.json()
                return str((body.get("commit") or {}).get("sha") or "")
            raise RuntimeError(f"GitHub append {path}: SHA conflict tetap terjadi setelah 5 percobaan.")



# ---------------------------------------------------------------------------
# Volumatic Trend trading engine
# ---------------------------------------------------------------------------
class TradingEngine:
    def __init__(self, context: dict[str, Any]) -> None:
        self.context = dict(context)
        # Initialize the local data root before any path derived from it.
        # Signal-dedupe DB is configured later in __init__, so this must exist first.
        self._local_data_dir = BASE_DIR / "data"
        self._local_data_dir.mkdir(parents=True, exist_ok=True)
        # Durable GitHub write-ahead outbox. It is stored beside the local
        # fallback data so failed remote writes survive /try and process restarts.
        self._github_outbox_dir = self._local_data_dir / ".github_outbox"
        self._github_outbox_dir.mkdir(parents=True, exist_ok=True)
        self._github_outbox_lock = asyncio.Lock()
        self._github_outbox_drain_lock = asyncio.Lock()
        self._github_sync_wakeup = asyncio.Event()
        self._github_sync_task: asyncio.Task | None = None
        self._github_sync_last_error: str | None = None
        self._github_sync_last_success_at: datetime | None = None
        self._github_sync_last_success_path: str | None = None
        self._github_sync_last_attempt_at: datetime | None = None
        self._github_sync_notice_at = 0.0
        self._github_sync_failed_writes = 0
        self.chat_id = int(context.get("chat_id") or ALLOWED_USER_ID)
        self.user_id = int(context.get("user_id") or ALLOWED_USER_ID)
        self.send_message = context["send_message"]
        self.edit_message_text = context.get("edit_message_text")
        self._stats_live_task: asyncio.Task | None = None
        self._stats_live_message_id: int | None = None
        self._stats_live_chat_id = self.chat_id
        self._stats_last_update_monotonic = 0.0
        self._started_monotonic: float | None = None
        self.session_id = generate_session_id()
        self.session_data_dir = f"data/sessions/{self.session_id}"
        self.session_history_trades_path = f"{self.session_data_dir}/trades.json"
        self.session_history_events_path = f"{self.session_data_dir}/events.jsonl"
        self.session_history_markdown_path = f"{self.session_data_dir}/trade_history.md"
        self.session_notes_path = f"{self.session_data_dir}/notes.json"
        self.session_deferred_commands_path = f"{self.session_data_dir}/deferred_commands.json"

        self.rest = BinanceREST(proxy_manager_getter=self._market_data_proxy_manager)
        self.real = BinanceRealClient()  # signed/private traffic is permanently bound to REAL manager
        self.github = GitHubStore()
        self.ws = BinanceWebSocket(
            self._on_price, self._on_kline,
            proxy_manager_getter=self._market_data_proxy_manager,
        )
        self.user_ws = BinanceUserDataWebSocket(self.real, self._on_user_data_event)

        self.real_mode = False  # New REAL entries always require explicit /real on.
        self.margin_usdt = DEFAULT_MARGIN_USDT
        self.leverage = DEFAULT_LEVERAGE
        self.min_margin_enabled = False
        self.max_active_trades = MAX_ACTIVE_TRADES
        self.timeframe = SIGNAL_TF
        self._len_override: int | None = None
        self._paper_closing: set[str] = set()
        self._paper_close_tasks: set[asyncio.Task] = set()
        self.stop_balance: Decimal | None = None
        self.stop_above = False
        self.trend_length = volumatic.DEFAULT_TREND_LENGTH
        self.ema_filter_length: int | tuple[int, int] | None = (9, 21)
        self.h1_enabled = True
        self.h1_exit_enabled = True
        self.mirror_enabled = True
        self.stop_balance = None
        self._h1_toggle_generation = 0
        self.supertrend_atr_length = volumatic.SUPERTREND_ATR_LENGTH
        self.supertrend_factor = volumatic.SUPERTREND_FACTOR
        self.rr_target = Decimal("3")
        self.rr_min = Decimal("3")
        self.rr_max = Decimal("4")
        self.scan_enabled = False
        # Session-only delayed scanner activation. It is deliberately not
        # persisted: every fresh /try starts with scanner OFF and no schedule.
        self.scan_schedule_slots: tuple[str, ...] = ()
        self.scan_schedule_waiting = False
        self.scan_schedule_armed_at: datetime | None = None
        self.scan_schedule_activated_at: str | None = None
        self._scan_schedule_last_fired_minute: str | None = None

        # Account safety: trailing equity drawdown guard. It pauses NEW scanning
        # only; it never silently closes existing positions or cancels live orders.
        self.autostop_percent: Decimal | None = None
        if CONFIG_AUTOSTOP:
            try:
                configured_guard = Decimal(CONFIG_AUTOSTOP.replace(",", "."))
                if configured_guard.is_finite() and Decimal("0") < configured_guard < Decimal("100"):
                    self.autostop_percent = configured_guard
                else:
                    log.warning("AUTOSTOP_PERCENT harus >0 dan <100; konfigurasi env diabaikan.")
            except (InvalidOperation, ValueError):
                log.warning("AUTOSTOP_PERCENT tidak valid; konfigurasi env diabaikan.")
        self._equity_peak: Decimal | None = None
        self._mtm_peak: Decimal | None = None
        self._mtm_max_dd = Decimal("0")
        self._mtm_source: str | None = None
        self._mtm_last_check = 0.0
        self._mtm_last_persist = 0.0
        self._mtm_dirty = False
        self._equity_last: Decimal | None = None
        self._autostop_triggered = False
        self._autostop_last_check = 0.0
        self._autostop_last_persist = 0.0
        self._autostop_dirty = False
        self._autostop_missing_price_notice_at = 0.0
        self._autostop_last_state_notice_at = 0.0
        self._autostop_notice_state: str | None = None
        self._autostop_data_hold = bool(self.autostop_percent is not None)
        self._real_equity_baseline: Decimal | None = None
        self._realized_since_baseline = Decimal("0")
        self._autostop_source: str | None = None

        self.symbols: dict[str, SymbolMeta] = {}
        self.banned_symbols: set[str] = set()
        self._scanner_symbols: set[str] = set()
        self.prices: dict[str, PriceSnapshot] = {}
        self.active_trades: dict[str, Trade] = {}
        # Live exchange projection. Seeded once from the account-wide snapshot
        # already requested by /real on, then maintained by ACCOUNT_UPDATE and
        # ORDER_TRADE_UPDATE. /trade reads this cache only; it never REST-polls.
        self.exchange_positions: dict[tuple[str, str], dict[str, Any]] = {}
        self.exchange_open_orders: dict[str, dict[str, Any]] = {}
        self._exchange_algo_sync_at: dict[str, float] = {}
        self._exchange_algo_orders_by_symbol: dict[str, list[dict[str, Any]]] = {}
        self.exchange_snapshot_at: datetime | None = None
        self._last_user_ws_reconnect_count = 0
        self.legacy_active_snapshot_count = 0
        self.history_records: list[dict[str, Any]] = []
        self.history_events: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []
        self.last_processed_candles: dict[str, int] = {}
        self.last_position_candles: dict[str, int] = {}
        # Retained empty caches for compatibility with the launcher/state code;
        # confirmed M15 strategy signals are not evaluated intrabar by WebSocket.
        self._live_signal_candles: dict[str, dict[str, Any]] = {}
        self._live_signal_last_eval: dict[str, float] = {}
        self._live_signal_seen: dict[str, set[str]] = {}
        self._signal_retries: dict[str, dict[str, Any]] = {}
        self._bubble_trace_states: dict[str, dict[str, Any]] = {}
        self._h1_checked: dict[str, int] = {}
        self._m15_distance_states: dict[str, dict[str, Any]] = {}
        self._m5_last_closed_end_ms: dict[str, int] = {}
        self._m5_last_closed_open_ms: dict[str, int] = {}
        self._m5_gap_warning_at: dict[str, float] = {}
        self._position_sync_warning_at: dict[str, float] = {}
        self._position_sync_warning_suppressed: dict[str, int] = {}
        self.deferred_commands: list[dict[str, Any]] = []
        self._deferred_commands_lock = asyncio.Lock()
        self._last_api_recovery_notice = 0.0
        self._last_cooldown_github_update = 0.0
        self._binance_notice_last_sent = 0.0
        self._binance_notice_status: int | None = None
        self._binance_notice_until_epoch = 0.0
        self._scan_resume_cursor = 0
        self._scan_resume_boundary_ms = 0
        self._scan_resume_timeframe = self.timeframe
        self._last_exchange_info_retry = 0.0
        self._was_in_binance_cooldown = self._binance_cooldown_remaining() > 0
        self._scan_interrupted_by_cooldown = False
        # Scanner must wait until the maintenance loop has completed the first
        # post-cooldown reconciliation pass. It prevents scanner REST bursts from
        # racing position/order recovery at the exact moment the ban expires.
        self._rest_recovery_active = self._was_in_binance_cooldown
        self._scan_protection_paused = False
        self._last_user_stream_start_attempt = 0.0

        self._running = False
        self._scan_task: asyncio.Task | None = None
        self._maintenance_task: asyncio.Task | None = None
        self._scan_trigger_now = False
        self._last_scan_boundary_ms = 0
        self._scan_cycle_lock = asyncio.Lock()
        self._trade_lock = asyncio.Lock()
        self._fc_task: asyncio.Task | None = None
        self._fc_ws = None
        self._fc_expected_route_disconnect = False
        self.fc_enabled = True
        self.loss_cut_enabled = LOSS_CUT_ENABLED
        self.loss_cut_pct = LOSS_CUT_PCT
        self._fc_reset_state()
        # Next-M15-open execution: one entry at a time so every margin check
        # sees the balance left by the previous fill; tasks are kept referenced.
        self._entry_exec_lock = asyncio.Lock()
        self._entry_tasks: set[asyncio.Task] = set()
        self._entry_attempts: dict[str, int] = {}
        self._entry_retry_after: dict[str, float] = {}
        self._protection_locks: dict[str, asyncio.Lock] = {}
        self._ema_exit_init_tasks: dict[str, asyncio.Task] = {}
        self._ema_exit_init_semaphore = asyncio.Semaphore(1)
        self._ema_exit_close_locks: dict[str, asyncio.Lock] = {}
        self._ema_exit_close_last_check: dict[str, float] = {}
        self._ema_exit_last_retry: dict[str, float] = {}
        self._leverage_cache: dict[str, tuple[int, Decimal | None, float]] = {}
        self._signal_dedupe_lock = asyncio.Lock()
        self._signal_dedupe_loaded = False
        self._signal_dedupe_db_path = self._local_data_dir / SIGNAL_DEDUPE_DB_NAME
        self._history_lock = asyncio.Lock()
        self._journal_lock = asyncio.Lock()
        self._settings_lock = asyncio.Lock()
        self._telegram_error_handler = TelegramErrorHandler(self)
        self._telegram_error_handler_added = False
        self._history_dirty = False
        self._last_market_event_key: dict[str, tuple[int, int]] = {}
        self._last_api_notice = 0.0
        self._api_recovery_until = 0.0
        self._last_universe_refresh = 0.0
        # HTTP 401 / Binance -2015 is not a transient position-sync problem.
        # Remember denied egress routes for this process so maintenance does not
        # hammer every active position with the same invalid-IP/permission check.
        self._real_ip_permission_blocked_routes: set[str] = set()
        # Public-only egress preflight per active route. It checks Binance /time
        # and exit-IP reachability without touching authenticated/private endpoints.
        # API-key/IP permission is tested only after the user explicitly sends /real on.
        self._real_egress_preflight_lock = asyncio.Lock()
        self._real_egress_preflight_status: dict[str, str] = {}
        self._real_egress_preflight_task: asyncio.Task | None = None
        # After an egress switch, hold authenticated REAL maintenance until the
        # user has had time to whitelist the announced exit IP and explicitly retries /real on.
        self._real_route_waiting_user = False

    # ----------------------- Telegram and persistence --------------------
    async def reply(self, message: str) -> None:
        try:
            await asyncio.to_thread(self.send_message, self.chat_id, str(message))
        except Exception:
            log.warning("Gagal mengirim Telegram.", exc_info=True)

    async def _send_log_error_to_telegram(self, record: logging.LogRecord) -> None:
        if not self._running:
            return
        try:
            await self.reply(f"⚠️ {record.levelname} • {record.name}\n{record.getMessage()[:3000]}")
        except Exception:
            pass

    def _local_path(self, relative: str) -> Path:
        rel = Path(str(relative).replace("\\", "/"))
        parts = rel.parts[1:] if rel.parts and rel.parts[0] == "data" else rel.parts
        path = self._local_data_dir.joinpath(*parts) if parts else self._local_data_dir / "state.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _github_outbox_record_path(self, remote_path: str) -> Path:
        key = hashlib.sha256(str(remote_path).encode("utf-8")).hexdigest()
        return self._github_outbox_dir / f"{key}.json"

    @staticmethod
    def _atomic_local_write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temp.open("wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def _read_github_outbox_record(self, path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not payload.get("remote_path") or "content_b64" not in payload:
                return None
            return payload
        except (OSError, ValueError, TypeError):
            return None

    def _github_outbox_records(self) -> list[tuple[Path, dict[str, Any]]]:
        output: list[tuple[Path, dict[str, Any]]] = []
        for path in self._github_outbox_dir.glob("*.json"):
            record = self._read_github_outbox_record(path)
            if record is not None:
                output.append((path, record))
        output.sort(key=lambda item: float(item[1].get("queued_epoch") or 0.0))
        return output

    async def _queue_github_write(self, remote_path: str, content: bytes, message: str) -> None:
        """Durably enqueue the newest complete snapshot for one GitHub path.

        Writes to the same path are coalesced: the latest snapshot replaces an
        older pending snapshot, while append-only journals are converted to a
        complete local snapshot before arriving here.
        """
        path = self._github_outbox_record_path(remote_path)
        content_b64 = base64.b64encode(content).decode("ascii")
        content_hash = hashlib.sha256(content).hexdigest()
        async with self._github_outbox_lock:
            old = self._read_github_outbox_record(path)
            if old and old.get("content_sha256") == content_hash:
                self._github_sync_wakeup.set()
                return
            record = {
                "record_id": uuid4().hex,
                "remote_path": str(remote_path),
                "content_b64": content_b64,
                "content_sha256": content_hash,
                "message": str(message or "volumatic: persist state"),
                "queued_at": iso_utc(),
                "queued_epoch": time.time(),
                "attempts": 0,
                "next_retry_epoch": 0.0,
                "blocked": False,
                "last_error": None,
            }
            encoded = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._atomic_local_write(path, encoded)
            self._history_dirty = True
        self._github_sync_wakeup.set()

    def _github_outbox_summary(self) -> dict[str, Any]:
        records = self._github_outbox_records()
        now_epoch = time.time()
        pending_bytes = 0
        blocked = 0
        due = 0
        oldest_epoch = None
        next_retry = None
        for path, record in records:
            try:
                pending_bytes += path.stat().st_size
            except OSError:
                pass
            queued = float(record.get("queued_epoch") or 0.0)
            oldest_epoch = queued if oldest_epoch is None else min(oldest_epoch, queued)
            if bool(record.get("blocked")):
                blocked += 1
                continue
            retry_at = float(record.get("next_retry_epoch") or 0.0)
            if retry_at <= now_epoch:
                due += 1
            else:
                next_retry = retry_at if next_retry is None else min(next_retry, retry_at)
        return {
            "pending": len(records), "pending_bytes": pending_bytes,
            "blocked": blocked, "due": due, "oldest_epoch": oldest_epoch,
            "next_retry_epoch": next_retry,
        }

    def _is_permanent_github_error(self, error: str) -> bool:
        message = str(error or "").lower()
        if any(token in message for token in ("http 401", "http 404", "http 422", "bad credentials", "resource not accessible")):
            return True
        if "http 403" in message and not any(token in message for token in (
            "timeout", "rate limit", "secondary rate limit", "retry-after", "rule did not run",
        )):
            return True
        return False

    async def _flush_github_outbox_once(self, *, limit: int = 1, force: bool = False) -> int:
        """Upload due outbox items serially. Successful items are removed only
        when the on-disk record is still the exact revision that was uploaded.
        """
        uploaded = 0
        async with self._github_outbox_drain_lock:
            records = self._github_outbox_records()
            for record_path, record in records:
                if uploaded >= max(1, int(limit)):
                    break
                if bool(record.get("blocked")) and not force:
                    continue
                retry_epoch = float(record.get("next_retry_epoch") or 0.0)
                if not force and retry_epoch > time.time():
                    continue
                remote_path = str(record.get("remote_path") or "")
                record_id = str(record.get("record_id") or "")
                self._github_sync_last_attempt_at = now_utc()
                try:
                    content = base64.b64decode(str(record.get("content_b64") or ""), validate=True)
                    if not remote_path or not content and record.get("content_sha256") != hashlib.sha256(b"").hexdigest():
                        raise ValueError("Outbox item path/content invalid.")
                    await self.github.replace_file(
                        remote_path, content,
                        str(record.get("message") or "volumatic: sync local outbox"),
                    )
                except Exception as exc:
                    error_text = f"{type(exc).__name__}: {exc}"[:1200]
                    attempts = int(record.get("attempts") or 0) + 1
                    permanent = self._is_permanent_github_error(error_text)
                    # Backoff is durable across restarts. It grows to 15 minutes
                    # and never spins on a persistent GitHub outage.
                    delay = min(900.0, 15.0 * (2 ** min(max(0, attempts - 1), 6)))
                    async with self._github_outbox_lock:
                        latest = self._read_github_outbox_record(record_path)
                        if latest and str(latest.get("record_id") or "") == record_id:
                            latest["attempts"] = attempts
                            latest["last_error"] = error_text
                            latest["blocked"] = bool(permanent)
                            latest["next_retry_epoch"] = 0.0 if permanent else time.time() + delay
                            latest["last_attempt_at"] = iso_utc()
                            self._atomic_local_write(
                                record_path,
                                json.dumps(latest, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                            )
                    self._github_sync_last_error = error_text
                    self._github_sync_failed_writes += 1
                    now_mono = time.monotonic()
                    if now_mono - self._github_sync_notice_at >= 300.0:
                        self._github_sync_notice_at = now_mono
                        log.warning(
                            "[GITHUB OUTBOX] upload ditunda | path=%s | attempt=%s | retry=%s | blocked=%s | %s",
                            remote_path, attempts, ("manual /sync" if permanent else f"{delay:.0f}s"), permanent, error_text,
                        )
                    # Stop after first failure. Repeated requests during a GitHub
                    # outage/rate limit only worsen secondary throttling.
                    break
                else:
                    removed = False
                    async with self._github_outbox_lock:
                        latest = self._read_github_outbox_record(record_path)
                        if latest and str(latest.get("record_id") or "") == record_id:
                            try:
                                record_path.unlink(missing_ok=True)
                                removed = True
                            except OSError:
                                log.exception("[GITHUB OUTBOX] gagal menghapus item yang sudah tersinkron: %s", record_path)
                    self._github_sync_last_success_at = now_utc()
                    self._github_sync_last_success_path = remote_path
                    self._github_sync_last_error = None
                    if removed:
                        uploaded += 1
                        log.info("[GITHUB OUTBOX] synced | path=%s | remaining=%s", remote_path, self._github_outbox_summary()["pending"])
                    else:
                        # A newer snapshot arrived while this revision was in
                        # flight. Keep it queued and let the next pass upload it.
                        log.info("[GITHUB OUTBOX] newer revision retained | path=%s", remote_path)
                        break
        summary = self._github_outbox_summary()
        self._history_dirty = summary["pending"] > 0
        return uploaded

    async def _github_sync_loop(self) -> None:
        """Background GitHub persistence worker; no trading REST is involved."""
        while self._running:
            self._github_sync_wakeup.clear()
            try:
                await self._flush_github_outbox_once(limit=1)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("[GITHUB OUTBOX] worker error; queued data retained")
            if not self._running:
                break
            summary = self._github_outbox_summary()
            if summary["pending"] == 0:
                timeout = 60.0
            elif summary["due"] > 0:
                timeout = 1.0  # Contents API mutations are paced to >=1s each.
            elif summary["next_retry_epoch"] is not None:
                timeout = max(1.0, min(300.0, float(summary["next_retry_epoch"]) - time.time()))
            else:
                timeout = 300.0  # only permanently blocked items remain
            if self._github_sync_wakeup.is_set():
                continue
            try:
                await asyncio.wait_for(self._github_sync_wakeup.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

    async def _handle_github_sync(self, text: str) -> None:
        parts = str(text or "").split()
        action = parts[1].lower() if len(parts) > 1 else "retry"
        summary = self._github_outbox_summary()
        if action in {"status", "info"}:
            oldest = "-"
            if summary["oldest_epoch"]:
                oldest = datetime.fromtimestamp(float(summary["oldest_epoch"]), tz=timezone.utc).astimezone(TZ).strftime("%d-%m %H:%M:%S WIB")
            last_ok = format_wib(self._github_sync_last_success_at) if self._github_sync_last_success_at else "-"
            await self.reply(
                "╔══ GITHUB PERSISTENCE ══╗\n"
                f"STATE       : {'SYNCED' if summary['pending'] == 0 else 'PENDING'}\n"
                f"OUTBOX      : {summary['pending']} file · {summary['pending_bytes']:,} bytes\n"
                f"READY       : {summary['due']} · BLOCKED: {summary['blocked']}\n"
                f"OLDEST      : {oldest}\n"
                f"LAST SUCCESS: {last_ok}\n"
                f"LAST PATH   : {self._github_sync_last_success_path or '-'}\n"
                f"LAST ERROR  : {(self._github_sync_last_error or '-')[:500]}\n"
                "────────────────────────\n"
                "Gunakan /sync untuk mencoba ulang antrean."
            )
            return
        if action not in {"retry", "now", "force"}:
            await self.reply("Gunakan /sync, /sync status, atau /sync retry.")
            return
        blocked_released = 0
        async with self._github_outbox_lock:
            for record_path, record in self._github_outbox_records():
                if bool(record.get("blocked")):
                    blocked_released += 1
                record["blocked"] = False
                record["next_retry_epoch"] = 0.0
                record["last_manual_retry_at"] = iso_utc()
                self._atomic_local_write(
                    record_path,
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                )
        self._github_sync_wakeup.set()
        summary = self._github_outbox_summary()
        await self.reply(
            "⟳ GITHUB SYNC RETRY QUEUED\n"
            f"Pending files: {summary['pending']}\n"
            f"Blocked released: {blocked_released} (akan dicoba ulang)\n"
            "Upload berjalan serial di background. Gunakan /sync status untuk memantau."
        )

    async def _remote_or_local(self, remote_path: str) -> bytes | None:
        # If a snapshot is still in the durable outbox, it is newer than GitHub
        # by definition. Prefer it even for append-only/session files without an
        # updated_at field, otherwise a restart could resurrect an older remote copy.
        queued_path = self._github_outbox_record_path(remote_path)
        queued = self._read_github_outbox_record(queued_path)
        if queued and str(queued.get("remote_path") or "") == str(remote_path):
            try:
                return base64.b64decode(str(queued.get("content_b64") or ""), validate=True)
            except Exception:
                log.exception("[GITHUB OUTBOX] queued content invalid; fallback to local file: %s", remote_path)
        local = self._local_path(remote_path)
        local_data: bytes | None = None
        try:
            local_data = local.read_bytes() if local.exists() else None
        except OSError:
            local_data = None

        remote_data: bytes | None = None
        try:
            remote_data, _ = await self.github.get_file(remote_path)
        except Exception as exc:
            log.warning("GitHub GET %s gagal; fallback lokal dipakai bila tersedia: %s", remote_path, exc)

        # Critical JSON snapshots are written locally before GitHub. If a GitHub
        # PUT failed, blindly preferring a still-readable older remote version
        # would resurrect stale active trades/settings/commands on restart.
        if local_data and remote_data and remote_path in {SETUPS_PATH, RUNTIME_SETTINGS_PATH, REAL_GUARD_PATH, DEFERRED_COMMANDS_PATH, BINANCE_COOLDOWN_PATH, BANNED_SYMBOLS_PATH}:
            def updated_at(blob: bytes) -> float:
                try:
                    obj = json.loads(blob.decode("utf-8"))
                    stamp = parse_iso(obj.get("updated_at")) if isinstance(obj, dict) else None
                    return stamp.timestamp() if stamp else 0.0
                except Exception:
                    return 0.0
            local_stamp = updated_at(local_data)
            remote_stamp = updated_at(remote_data)
            if local_stamp >= remote_stamp:
                return local_data
            return remote_data
        if remote_data is not None:
            return remote_data
        return local_data

    async def _persist_bytes(self, remote_path: str, content: bytes, message: str) -> None:
        """Write a durable outbox record, then refresh the normal local snapshot.

        The outbox is written first so a process crash between the two local
        writes cannot leave a newer session journal without a retry record.
        Trading callbacks never wait on GitHub; the background worker serializes
        uploads and retries transient failures without losing snapshots.
        """
        await self._queue_github_write(remote_path, content, message)
        local = self._local_path(remote_path)
        try:
            self._atomic_local_write(local, content)
        except OSError:
            log.exception("Local fallback snapshot write gagal (outbox tetap tersimpan): %s", local)
            raise

    async def _load_banned_symbols(self) -> None:
        """Load permanent symbol bans independently from fresh-session settings."""
        self.banned_symbols.clear()
        raw = await self._remote_or_local(BANNED_SYMBOLS_PATH)
        if not raw:
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
            rows = payload.get("symbols", []) if isinstance(payload, dict) else []
            if isinstance(rows, list):
                self.banned_symbols = {
                    normalize_symbol(str(item)) for item in rows
                    if normalize_symbol(str(item))
                }
            log.info("[BAN] permanent symbol list loaded | count=%s", len(self.banned_symbols))
        except Exception as exc:
            log.warning("[BAN] permanent symbol list invalid; empty list used: %s", exc)
            self.banned_symbols.clear()

    async def _save_banned_symbols(self) -> None:
        """Persist the permanent blocklist locally and to the configured GitHub repo."""
        payload = {
            "symbols": sorted(self.banned_symbols),
            "updated_at": iso_utc(),
        }
        await self._persist_bytes(
            BANNED_SYMBOLS_PATH,
            json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
            "volumatic: permanent banned symbols",
        )

    async def _load_runtime_settings(self) -> None:
        raw = await self._remote_or_local(RUNTIME_SETTINGS_PATH)
        if not raw:
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
            self.timeframe = SIGNAL_TF
            # Strategy v2.4.0 analysis parameters are permanent code constants.
            # Ignore legacy tuning values so an old runtime_settings.json can
            # never silently change the M15/H4/H1/EMA/ST/RR baseline.
            self._len_override = None
            self.trend_length = volumatic.DEFAULT_TREND_LENGTH
            self.ema_filter_length = (9, 21)
            self.fc_enabled = bool(payload.get("forced_close_enabled", True))
            self.loss_cut_enabled = bool(payload.get("loss_cut_enabled", LOSS_CUT_ENABLED))
            saved_cut = Decimal(str(payload.get("loss_cut_pct", LOSS_CUT_PCT)))
            self.loss_cut_pct = saved_cut if 0 < saved_cut < 100 else LOSS_CUT_PCT
            self.h1_enabled = True
            self.h1_exit_enabled = bool(payload.get("h1_exit_enabled_v2", True))
            self.mirror_enabled = bool(payload.get("mirror_enabled", True))
            try:
                _mp = payload.get("mtm_peak"); _md = payload.get("mtm_max_dd")
                self._mtm_peak = Decimal(str(_mp)) if _mp not in (None, "") else None
                self._mtm_max_dd = Decimal(str(_md)) if _md not in (None, "") else Decimal("0")
                self._mtm_source = payload.get("mtm_source") or None
            except (InvalidOperation, ValueError, TypeError):
                self._mtm_peak, self._mtm_max_dd, self._mtm_source = None, Decimal("0"), None
            self.supertrend_atr_length = volumatic.SUPERTREND_ATR_LENGTH
            self.supertrend_factor = volumatic.SUPERTREND_FACTOR
            self.rr_target = Decimal("3")
            self.rr_min = Decimal("3")
            self.rr_max = Decimal("4")
            # Scanner arming is intentionally SESSION-ONLY. A fresh /try (or
            # Render restart) must never resume a previous scan automatically.
            # The only way to arm scanning is an explicit Telegram `/scan on`.
            self.scan_enabled = False
            self._scan_trigger_now = False
            self.max_active_trades = max(1, min(1000, int(payload.get("max_active_trades") or MAX_ACTIVE_TRADES)))
            self.margin_usdt = parse_decimal(payload.get("margin_usdt") or DEFAULT_MARGIN_USDT)
            self.leverage = max(1, min(125, int(payload.get("leverage") or DEFAULT_LEVERAGE)))
            self.min_margin_enabled = bool(payload.get("min_margin_enabled", False))
            if "autostop_percent" in payload:
                raw_autostop = payload.get("autostop_percent")
                if raw_autostop in (None, "", "0", 0):
                    self.autostop_percent = None
                else:
                    try:
                        guard_value = Decimal(str(raw_autostop))
                        if guard_value.is_finite() and Decimal("0") < guard_value < Decimal("100"):
                            self.autostop_percent = guard_value
                        else:
                            self.autostop_percent = None
                            log.warning("Nilai autostop_percent di runtime settings tidak valid; guard OFF.")
                    except (InvalidOperation, ValueError, TypeError):
                        self.autostop_percent = None
                        log.warning("Nilai autostop_percent di runtime settings tidak valid; guard OFF.")
            raw_peak = payload.get("autostop_peak_equity")
            raw_last = payload.get("autostop_last_equity")
            try:
                peak = Decimal(str(raw_peak)) if raw_peak not in (None, "") else None
                self._equity_peak = peak if peak is not None and peak.is_finite() and peak > 0 else None
            except (InvalidOperation, ValueError, TypeError):
                self._equity_peak = None
            try:
                last = Decimal(str(raw_last)) if raw_last not in (None, "") else None
                self._equity_last = last if last is not None and last.is_finite() else None
            except (InvalidOperation, ValueError, TypeError):
                self._equity_last = None
            self._autostop_triggered = bool(payload.get("autostop_triggered", False))
            saved_source = str(payload.get("autostop_source") or "").upper()
            self._autostop_source = saved_source if saved_source in {"REAL", "PAPER"} else None
            # Never scan between startup and the first fresh equity/mark snapshot.
            self._autostop_data_hold = bool(self.autostop_percent is not None and not self._autostop_triggered)
            if self._autostop_triggered:
                # A triggered guard must never resume scanning automatically after restart.
                self.scan_enabled = False
            processed = payload.get("last_processed_candles") or {}
            if isinstance(processed, dict):
                self.last_processed_candles = {str(k): int(v) for k, v in processed.items() if str(v).isdigit()}
            position_processed = payload.get("last_position_candles") or {}
            if isinstance(position_processed, dict):
                self.last_position_candles = {str(k): int(v) for k, v in position_processed.items() if str(v).isdigit()}
            raw_retries = payload.get("signal_retries") or {}
            if isinstance(raw_retries, dict):
                restored_retries: dict[str, dict[str, Any]] = {}
                for retry_key, retry_item in list(raw_retries.items())[-500:]:
                    if not isinstance(retry_item, dict) or not isinstance(retry_item.get("signal"), dict):
                        continue
                    try:
                        expiry = int(retry_item.get("expiry_ms") or 0)
                        signal_row = dict(retry_item["signal"])
                        if expiry > int(time.time() * 1000) and signal_row.get("symbol") and signal_row.get("direction"):
                            restored_retries[str(retry_key)] = {
                                "signal": signal_row, "expiry_ms": expiry, "key": str(retry_key),
                                "attempts": max(0, int(retry_item.get("attempts") or 0)),
                                "next_retry_at": retry_item.get("next_retry_at"),
                                "last_error": str(retry_item.get("last_error") or "")[:500],
                            }
                    except (TypeError, ValueError):
                        continue
                self._signal_retries = restored_retries
            self._scan_resume_cursor = max(0, int(payload.get("scan_resume_cursor") or 0))
            self._scan_resume_boundary_ms = max(0, int(payload.get("scan_resume_boundary_ms") or 0))
            saved_scan_tf = str(payload.get("scan_resume_timeframe") or self.timeframe).upper()
            self._scan_resume_timeframe = saved_scan_tf if saved_scan_tf in volumatic.TIMEFRAME_MS else self.timeframe
        except Exception as exc:
            log.warning("Runtime settings tidak valid; gunakan default: %s", exc)

    async def _load_real_guard_checkpoint(self) -> None:
        """Load only the persisted REAL equity ledger; never restore scanner/trades."""
        if self._real_equity_baseline is not None:
            return
        raw = await self._remote_or_local(REAL_GUARD_PATH)
        if not raw:
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
            if "autostop_percent" in payload:
                raw_percent = payload.get("autostop_percent")
                if raw_percent in (None, "", "0", 0):
                    self.autostop_percent = None
                else:
                    try:
                        restored_percent = Decimal(str(raw_percent))
                        self.autostop_percent = restored_percent if restored_percent.is_finite() and Decimal("0") < restored_percent < Decimal("100") else None
                    except (InvalidOperation, ValueError, TypeError):
                        self.autostop_percent = None
            baseline_raw = payload.get("real_equity_baseline")
            realized_raw = payload.get("realized_since_baseline", "0")
            baseline = Decimal(str(baseline_raw)) if baseline_raw not in (None, "") else None
            realized = Decimal(str(realized_raw or "0"))
            if baseline is not None and baseline.is_finite() and baseline > 0 and realized.is_finite():
                self._real_equity_baseline = baseline
                self._realized_since_baseline = realized
                saved_source = str(payload.get("autostop_source") or "").upper()
                if saved_source == "REAL":
                    self._autostop_triggered = bool(payload.get("autostop_triggered", False))
                    for key, attr in (("autostop_peak_equity", "_equity_peak"), ("autostop_last_equity", "_equity_last")):
                        raw_value = payload.get(key)
                        try:
                            value = Decimal(str(raw_value)) if raw_value not in (None, "") else None
                        except (InvalidOperation, ValueError, TypeError):
                            value = None
                        if value is not None and value.is_finite() and value > 0:
                            setattr(self, attr, value)
                    self._autostop_source = "REAL"
                log.info("[AUTOSTOP] REAL checkpoint restored; balance baseline retained (no new balance baseline).")
        except Exception as exc:
            log.warning("[AUTOSTOP] REAL checkpoint invalid; fresh /real on snapshot will establish baseline: %s", exc)

    async def _save_real_guard_checkpoint(self) -> None:
        """Persist only the REAL account-risk ledger, independent of runtime/scanner settings."""
        if self._real_equity_baseline is None or self._real_equity_baseline <= 0:
            return  # Never overwrite a prior REAL checkpoint from a PAPER-only session.
        payload = {
            "strategy": volumatic.STRATEGY_NAME,
            "real_equity_baseline": decimal_to_str(self._real_equity_baseline),
            "realized_since_baseline": decimal_to_str(self._realized_since_baseline),
            "autostop_percent": decimal_to_str(self.autostop_percent),
            "autostop_peak_equity": decimal_to_str(self._equity_peak),
            "autostop_last_equity": decimal_to_str(self._equity_last),
            "autostop_triggered": bool(self._autostop_triggered),
            "autostop_source": self._autostop_source,
            "updated_at": iso_utc(),
        }
        await self._persist_bytes(REAL_GUARD_PATH, json.dumps(payload, indent=2).encode(), "volumatic: real equity guard checkpoint")

    async def _save_runtime_settings(self) -> None:
        async with self._settings_lock:
            payload = {
                "strategy": volumatic.STRATEGY_NAME,
                "timeframe": self.timeframe,
                "trend_length": self.trend_length,
                "len_override": self._len_override,
                "ema_filter_length": list(self.ema_filter_length) if isinstance(self.ema_filter_length, tuple) else self.ema_filter_length,
                "strategy_profile": STRATEGY_PROFILE,
                "forced_close_enabled": bool(self.fc_enabled),
                "loss_cut_enabled": bool(self.loss_cut_enabled),
                "loss_cut_pct": str(self.loss_cut_pct),
                "h1_enabled": bool(self.h1_enabled),
                "h1_exit_enabled_v2": bool(self.h1_exit_enabled),
                "mirror_enabled": bool(self.mirror_enabled),
                "mtm_peak": decimal_to_str(self._mtm_peak),
                "mtm_max_dd": decimal_to_str(self._mtm_max_dd),
                "mtm_source": self._mtm_source,
                "supertrend_atr_length": self.supertrend_atr_length,
                "supertrend_factor": self.supertrend_factor,
                "rr_target": decimal_to_str(self.rr_target),
                "rr_min": decimal_to_str(self.rr_target),
                "rr_max": decimal_to_str(self.rr_target),
                # Deliberately do not persist scan_enabled. Scanner requires an
                # explicit `/scan on` in every fresh engine session.
                "max_active_trades": self.max_active_trades,
                "margin_usdt": decimal_to_str(self.margin_usdt),
                "leverage": self.leverage,
                "min_margin_enabled": self.min_margin_enabled,
                "last_processed_candles": dict(list(self.last_processed_candles.items())[-3000:]),
                "last_position_candles": dict(list(self.last_position_candles.items())[-3000:]),
                "signal_retries": {
                    k: {
                        "signal": v.get("signal"),
                        "expiry_ms": int(v.get("expiry_ms") or 0),
                        "attempts": int(v.get("attempts") or 0),
                        "next_retry_at": v.get("next_retry_at"),
                        "last_error": str(v.get("last_error") or "")[:500],
                    }
                    for k, v in list(self._signal_retries.items())[-500:]
                },
                "scan_resume_cursor": int(self._scan_resume_cursor),
                "scan_resume_boundary_ms": int(self._scan_resume_boundary_ms),
                "scan_resume_timeframe": self._scan_resume_timeframe,
                "updated_at": iso_utc(),
            }
            await self._persist_bytes(RUNTIME_SETTINGS_PATH, json.dumps(payload, indent=2).encode(), "volumatic: runtime settings")

    @staticmethod
    def _deferred_command_allowed(command_text: str) -> bool:
        parts = str(command_text or "").strip().split(maxsplit=1)
        if not parts:
            return False
        command = parts[0].split("@", 1)[0].lower()
        argument = parts[1].strip().lower() if len(parts) > 1 else ""
        if command == "/real":
            return argument == "on"  # /real off is local and must always execute immediately.
        return command in {"/close", "/del", "/balance"}

    async def _save_deferred_commands(self) -> None:
        payload = {
            "strategy": volumatic.STRATEGY_NAME,
            "commands": self.deferred_commands[-500:],
            "updated_at": iso_utc(),
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        # _persist_bytes writes the local fallback first, then attempts GitHub.
        await self._persist_bytes(self.session_deferred_commands_path, content, "volumatic: session deferred command queue")

    async def _load_deferred_commands(self) -> None:
        raw = await self._remote_or_local(DEFERRED_COMMANDS_PATH)
        if not raw:
            self.deferred_commands = []
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
            rows = payload.get("commands", []) if isinstance(payload, dict) else []
            restored: list[dict[str, Any]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                command_text = str(row.get("command") or "").strip()
                if not self._deferred_command_allowed(command_text):
                    continue
                restored.append({
                    "command_id": str(row.get("command_id") or uuid4().hex),
                    "command": command_text,
                    "queued_at": str(row.get("queued_at") or iso_utc()),
                    "attempts": max(0, int(row.get("attempts") or 0)),
                    "next_retry_at": str(row.get("next_retry_at") or ""),
                    "last_error": str(row.get("last_error") or "")[:500],
                })
            self.deferred_commands = restored[-500:]
        except Exception as exc:
            log.warning("Deferred command queue tidak valid; queue lokal dimulai kosong: %s", exc)
            self.deferred_commands = []

    async def _enqueue_deferred_command(self, command_text: str, reason: str) -> None:
        command_text = str(command_text or "").strip()
        if not self._deferred_command_allowed(command_text):
            raise ValueError("Command ini tidak diizinkan masuk antrean Binance.")
        async with self._deferred_commands_lock:
            existing = next((x for x in self.deferred_commands if x.get("command") == command_text), None)
            if existing is None:
                if len(self.deferred_commands) >= 500:
                    raise RuntimeError("Antrean perintah penuh (500). Selesaikan antrean lebih dahulu.")
                self.deferred_commands.append({
                    "command_id": uuid4().hex,
                    "command": command_text,
                    "queued_at": iso_utc(),
                    "attempts": 0,
                    "next_retry_at": "",
                    "last_error": str(reason)[:500],
                })
            else:
                existing["last_error"] = str(reason)[:500]
            await self._save_deferred_commands()

    async def _remove_deferred_command(self, command_id: str) -> None:
        async with self._deferred_commands_lock:
            self.deferred_commands = [x for x in self.deferred_commands if x.get("command_id") != command_id]
            await self._save_deferred_commands()

    async def _cancel_queued_real_on(self) -> None:
        async with self._deferred_commands_lock:
            before = len(self.deferred_commands)
            def is_queued_real_on(item: dict[str, Any]) -> bool:
                parts = str(item.get("command") or "").strip().split(maxsplit=1)
                return bool(parts) and parts[0].split("@", 1)[0].lower() == "/real" and len(parts) > 1 and parts[1].strip().lower() == "on"
            self.deferred_commands = [x for x in self.deferred_commands if not is_queued_real_on(x)]
            if len(self.deferred_commands) != before:
                await self._save_deferred_commands()

    async def _process_deferred_commands(self) -> None:
        if not self.deferred_commands or self._binance_cooldown_remaining() > 0:
            return
        # FIFO, one API-dependent command per maintenance pass. The item is
        # retained until the handler completes; repeated execution is designed
        # to be idempotent (e.g. /close only sees trades still active).
        item = self.deferred_commands[0]
        command_text = str(item.get("command") or "")
        retry_at = parse_iso(item.get("next_retry_at")) if item.get("next_retry_at") else None
        if retry_at is not None and now_utc() < retry_at:
            return

        async def defer_retry(error: Exception) -> None:
            attempts = int(item.get("attempts") or 0) + 1
            item["attempts"] = attempts
            delay = min(300, max(5, 2 ** min(attempts, 8)))
            item["next_retry_at"] = iso_utc(now_utc() + timedelta(seconds=delay))
            item["last_error"] = str(error)[:500]
            await self._save_deferred_commands()
            log.info("[COMMAND QUEUE] deferred retry scheduled | command=%s | retry_in=%ss | reason=%s", command_text, delay, error)

        try:
            await self._dispatch_command(command_text)
        except BinanceRateLimitError as exc:
            await defer_retry(exc)
            return
        except BinanceAPIError as exc:
            # Transport errors / 5xx are transient. Authentication/parameter
            # errors are permanent and should be reported rather than retried forever.
            if exc.status_code is None or exc.status_code >= 500:
                await defer_retry(exc)
                return
            log.error("Deferred command %s ditolak Binance secara permanen: %s", command_text, exc)
            await self.reply(f"❌ Perintah tertunda {command_text} ditolak Binance: {str(exc)[:700]}")
        except (requests.RequestException, ConnectionError, TimeoutError, asyncio.TimeoutError) as exc:
            await defer_retry(exc)
            return
        except Exception as exc:
            log.exception("Deferred command %s gagal permanen", command_text)
            await self.reply(f"❌ Perintah tertunda {command_text} gagal dan dikeluarkan dari antrean: {str(exc)[:700]}")
        await self._remove_deferred_command(str(item.get("command_id") or ""))
        await self.reply(f"✅ Perintah tertunda selesai diproses: {command_text}")

    def _market_data_proxy_manager(self) -> ProxyFailoverManager:
        """PAPER and REAL public market data always leave through the VPS IP."""
        return PROXY_MANAGER

    async def _reconnect_market_ws_for_mode(self, reason: str) -> None:
        """Close only the public market socket so it reconnects on the selected lane."""
        raw_ws = getattr(self.ws, "_ws", None)
        if raw_ws is not None:
            try:
                self.ws._expected_route_disconnect = True
                await raw_ws.close()
                log.info("[PROXY] market WS ditutup untuk mengganti lane: %s", reason)
            except Exception:
                self.ws._expected_route_disconnect = False
                log.debug("[PROXY] gagal mengganti lane market WS", exc_info=True)
        raw_fc_ws = getattr(self, "_fc_ws", None)
        if raw_fc_ws is not None:
            try:
                self._fc_expected_route_disconnect = True
                await raw_fc_ws.close()
                log.info("[PROXY] forced-close WS ditutup untuk mengganti lane: %s", reason)
            except Exception:
                self._fc_expected_route_disconnect = False
                log.debug("[PROXY] gagal mengganti lane forced-close WS", exc_info=True)

    async def _on_egress_changed(self, info: dict[str, Any]) -> None:
        """Apply a pre-tested public route switch and send one consolidated notice."""
        try:
            if info.get("kind") == "switched":
                self._real_route_waiting_user = True
                self.user_ws.require_manual_retry()
                if BINANCE_COOLDOWN.remaining() <= 0:
                    # The new REAL egress is clean: clear only REAL-lane cooldown copies.
                    if self.real_mode:
                        self.rest._rest_cooldown_until = 0.0
                    self.real._cooldown_until = 0.0
                    self.real._server_cooldown_until = 0.0
                    self.real._early_cooldown_until = 0.0
                sockets_to_reconnect = [("user", self.user_ws)]
                if self.real_mode:
                    await self._reconnect_market_ws_for_mode("REAL egress berganti")
                for label, sock in sockets_to_reconnect:
                    raw_ws = getattr(sock, "_ws", None)
                    if raw_ws is not None:
                        try:
                            # This close is deliberate: avoid treating it as a dead
                            # proxy or sending a duplicate warning to Telegram.
                            setattr(sock, "_expected_route_disconnect", True)
                            await raw_ws.close()
                            log.info("[PROXY] WebSocket %s ditutup untuk pindah route", label)
                        except Exception:
                            setattr(sock, "_expected_route_disconnect", False)
                            log.debug("[PROXY] gagal menutup WS %s", label, exc_info=True)

                # If the direct route ever changes, hold REAL scanning until
                # explicit re-arm. PAPER and REAL otherwise share this VPS route.
                scan_was_on = bool(self.scan_enabled or self.scan_schedule_waiting)
                if self.real_mode:
                    self.scan_enabled = False
                    self._scan_trigger_now = False
                    self._scanner_symbols.clear()
                    self.scan_schedule_waiting = False
                    self.scan_schedule_slots = ()
                    self.scan_schedule_armed_at = None
                    self.scan_schedule_activated_at = None
                    self._scan_schedule_last_fired_minute = None
                log.info(
                    "[REAL PROXY] egress berganti | scanner=%s",
                    "ditahan sampai /scan on" if self.real_mode and scan_was_on else
                    ("tetap berjalan melalui IP VPS yang sama" if not self.real_mode else "OFF"),
                )

                # ProxyManager only switches to a route after its repeated public
                # Binance /fapi/v1/time probe has passed. Do NOT run signed/private
                # checks here: the user needs time to whitelist the newly shown IP.
                identity, current_ip, _route = self._real_permission_route_identity()
                if current_ip:
                    self._real_egress_preflight_status[identity] = "PUBLIC_READY"
                else:
                    # A route is not usable for whitelist setup until its actual
                    # public egress IP is known. Quarantine it and let the existing
                    # failover worker test the next route. Do not notify per candidate.
                    self._real_egress_preflight_status[identity] = "IP_UNKNOWN"
                    if PROXY_MANAGER.enabled:
                        PROXY_MANAGER.reject_active_route(
                            "PUBLIC EGRESS IP UNKNOWN: IP-echo services gagal melalui route ini",
                            ttl_seconds=600.0,
                        )
                    log.warning(
                        "[PUBLIC PREFLIGHT] IP tidak terdeteksi; route dikarantina dan failover dilanjutkan | route=%s",
                        info.get("new"),
                    )
                    return
                self._real_ip_permission_blocked_routes.discard(identity)

                risk = (
                    "\nCatatan: proxy AUTO gratis bisa berubah/tidak stabil; setiap route baru akan diuji publik lagi."
                    if info.get("mode") == PROXY_MANAGER.AUTO else ""
                )
                latency = float(info.get("latency_ms") or 0.0)
                public_result = (
                    f"PUBLIC TEST: OK · {PROXY_HEALTH_SAMPLES} tes Binance /fapi/v1/time · {latency:.0f} ms"
                    if current_ip else "PUBLIC TEST: route lolos, tetapi IP keluar belum berhasil dideteksi"
                )
                await self.reply(
                    "╔══ BINANCE / IP BERGANTI ══╗\n"
                    f"IP BARU    : {current_ip or info.get('exit_ip') or 'tidak terdeteksi'}\n"
                    f"ROUTE      : {info.get('new')}\n"
                    f"IP LAMA    : {info.get('old_ip') or '?'}\n"
                    f"{public_result}\n"
                    "API KEY    : BELUM DITES (tidak ada request private)\n"
                    "ACTION     : masukkan IP BARU ke Binance API Management. Setelah selesai, kirim /real on.\n"
                    "STATUS     : route ditahan; REST REAL menunggu whitelist dan /real on.\n"
                    f"SCANNER    : {'OFF — kirim /scan on setelah whitelist/route siap' if self.real_mode else 'PAPER tetap memakai IP VPS yang sama'}"
                    f"{risk}"
                )
            elif info.get("kind") == "exhausted":
                await self.reply(
                    "╔══ BINANCE / EGRESS FAILOVER GAGAL ══╗\n"
                    f"ALASAN    : {str(info.get('reason'))[:300]}\n"
                    f"ROUTE     : {info.get('route')}\n"
                    f"RETRY     : {float(info.get('retry_seconds') or 0):.0f}s lagi\n"
                    "Tidak ada route yang lolos tes Binance public API. REAL tidak diaktifkan."
                )
        except Exception:
            log.exception("[PROXY] gagal memproses perubahan egress")

    def _binance_cooldown_remaining(self) -> float:
        # PAPER and REAL now share the same VPS egress IP. A Binance IP-wide
        # ban/cooldown must therefore pause both modes consistently.
        return max(
            0.0,
            BINANCE_COOLDOWN.remaining(),
            self.rest._rest_cooldown_until - time.monotonic(),
            self.real.cooldown_remaining,
        )

    def _real_permission_route_identity(self) -> tuple[str, str, str]:
        """Return stable identity, current exit IP, and display route."""
        snapshot = PROXY_MANAGER.snapshot()
        egress_id = str(snapshot.get("egress_id") or "UNKNOWN")
        exit_ip = str(snapshot.get("exit_ip") or "").strip()
        # egress_id identifies the actual proxy/direct route and remains stable
        # while its exit-IP lookup is refreshed in the background.
        identity = egress_id
        route = f"{snapshot.get('mode') or '?'} · {snapshot.get('route') or 'DIRECT'}"
        return identity, exit_ip, route

    def _real_ip_permission_blocked_for_current_route(self) -> bool:
        identity, _exit_ip, _route = self._real_permission_route_identity()
        return identity in self._real_ip_permission_blocked_routes

    async def _mark_real_ip_permission_blocked(
        self, exc: BinanceAPIError, *, symbol: str | None = None,
    ) -> None:
        """Pause REAL REST work and expose Binance's actual request IP for diagnosis."""
        identity, exit_ip, route = self._real_permission_route_identity()
        if identity in self._real_ip_permission_blocked_routes:
            return
        self._real_ip_permission_blocked_routes.add(identity)
        self._real_route_waiting_user = True

        # Binance often includes "request ip: x.x.x.x" in the -2015 message.
        # This is the authoritative address Binance evaluated; /IP's ipify
        # result is only a separate outbound-IP sample and may not match a
        # rotating/non-sticky HTTP proxy's next connection.
        error_message = str(exc)
        request_ip_match = re.search(
            r"request\s*ip\s*:\s*([0-9a-fA-F:.]+)", error_message, flags=re.IGNORECASE
        )
        request_ip = request_ip_match.group(1) if request_ip_match else ""
        ip_comparison = "NOT AVAILABLE"
        request_ip_mismatch = False
        if request_ip and exit_ip:
            try:
                request_ip_mismatch = ipaddress.ip_address(request_ip) != ipaddress.ip_address(exit_ip)
                ip_comparison = "MISMATCH · possible proxy egress rotation" if request_ip_mismatch else "MATCH"
            except ValueError:
                ip_comparison = "UNPARSEABLE"
        elif request_ip:
            ip_comparison = "NO /IP BASELINE"

        log.warning(
            "[REAL] Binance rejected private request | egress=%s /IP=%s Binance-request-ip=%s comparison=%s endpoint=%s | %s",
            identity, exit_ip or "unknown", request_ip or "not-provided", ip_comparison,
            exc.endpoint or "REST", error_message[:350],
        )
        await self.reply(
            "╔══ BINANCE / REAL PERMISSION ══╗\n"
            "STATE          : PAUSED · HTTP 401 / code -2015\n"
            f"/IP EXIT IP    : {exit_ip or 'belum terdeteksi'}\n"
            f"BINANCE REQ IP : {request_ip or 'tidak dicantumkan Binance'}\n"
            f"IP COMPARISON  : {ip_comparison}\n"
            f"ROUTE          : {route}\n"
            f"PAIR           : {symbol or '-'}\n"
            f"ENDPOINT       : {exc.endpoint or 'REST'}\n"
            f"BINANCE MSG    : {error_message[:260]}\n"
            "ACTION         : REST REAL dihentikan untuk route ini; tidak ada retry per posisi.\n"
            "Jika BINANCE REQ IP berbeda dari /IP EXIT IP, proxy mengeluarkan IP berbeda pada request private; route tersebut perlu diganti. "
            "Jika sama, penolakan bukan disebabkan perbedaan IP yang teramati dan perlu diperiksa dari sisi izin/key/produk Binance.\n"
            "SL/TP yang sudah terkonfirmasi di Binance tetap berada di exchange. Posisi tanpa proteksi terkonfirmasi perlu diamankan manual."
        )

        # Only quarantine AUTO proxies when Binance itself proves the private
        # request left from a different IP than the /IP sample. Do not rotate
        # routes for a generic -2015 that may instead be a permission/key issue.
        if request_ip_mismatch and PROXY_MANAGER.enabled and PROXY_MANAGER.mode == PROXY_MANAGER.AUTO:
            PROXY_MANAGER.reject_active_route(
                f"Binance private request IP {request_ip} differs from /IP sample {exit_ip}",
                ttl_seconds=PROXY_BLACKLIST_SECONDS,
            )

    def _clear_real_ip_permission_block_for_current_route(self) -> None:
        identity, _exit_ip, _route = self._real_permission_route_identity()
        was_blocked = identity in self._real_ip_permission_blocked_routes
        self._real_ip_permission_blocked_routes.discard(identity)
        if was_blocked:
            # A successful /real on is the explicit retry after whitelist changes.
            # Make active positions eligible for immediate reconciliation again.
            for trade in self.active_trades.values():
                if trade.real_enabled and trade.status in {"PENDING", "FILLED"}:
                    trade.last_real_check_monotonic = 0.0

    def _schedule_real_egress_preflight(self, reason: str) -> None:
        """Queue a public-only Binance route test; never call authenticated endpoints here."""
        if not self._running:
            return
        identity, _exit_ip, _route = self._real_permission_route_identity()
        if self._real_egress_preflight_status.get(identity) in {"PUBLIC_READY", "PUBLIC_TESTING"}:
            return
        try:
            task = asyncio.create_task(
                self._run_real_egress_preflight(reason),
                name="public-egress-preflight",
            )
            self._real_egress_preflight_task = task
        except RuntimeError:
            log.debug("[PUBLIC PREFLIGHT] event loop belum tersedia")

    async def _run_real_egress_preflight(
        self, reason: str, *, force: bool = False, notify_user: bool = True,
    ) -> bool:
        """Check exit IP and repeated public Binance /time responses only.

        This function deliberately never calls /fapi/v2/account, /accountConfig,
        or any other signed/private endpoint. API-key/IP permission is checked
        only after an explicit user command /real on.
        """
        if not self._running:
            return False

        async def notify(message: str) -> None:
            if notify_user:
                await self.reply(message)

        async with self._real_egress_preflight_lock:
            identity, exit_ip, route = self._real_permission_route_identity()
            status = self._real_egress_preflight_status.get(identity)
            if status == "PUBLIC_READY" and not force:
                return bool(exit_ip)
            if status == "PUBLIC_TESTING" and not force:
                return False

            cooldown = max(BINANCE_COOLDOWN.remaining(), self.real.cooldown_remaining)
            if cooldown > 0:
                self._real_egress_preflight_status[identity] = "RATE_LIMITED"
                log.info(
                    "[PUBLIC PREFLIGHT] ditunda; Binance cooldown %.0fs masih aktif | route=%s",
                    cooldown, route,
                )
                return False

            self._real_egress_preflight_status[identity] = "PUBLIC_TESTING"
            route_url = PROXY_MANAGER.active_url or None
            log.info(
                "[PUBLIC PREFLIGHT] mulai | route=%s | alasan=%s",
                route, reason,
            )
            try:
                # Resolve the public egress IP first. This uses an IP-echo service,
                # not a Binance authenticated endpoint and not API-key credentials.
                detected_ip = await asyncio.to_thread(
                    PROXY_MANAGER.refresh_exit_ip, "public preflight"
                )
                current_identity, current_ip, current_route = self._real_permission_route_identity()
                if current_identity != identity:
                    log.info("[PUBLIC PREFLIGHT] route berubah saat deteksi IP; hasil lama diabaikan")
                    return False
                if detected_ip:
                    exit_ip = detected_ip
                if not exit_ip:
                    self._real_egress_preflight_status[identity] = "IP_UNKNOWN"
                    log.warning(
                        "[PUBLIC PREFLIGHT] IP keluar tidak terdeteksi; karantina route dan cari pengganti | route=%s",
                        current_route,
                    )
                    if PROXY_MANAGER.enabled:
                        PROXY_MANAGER.reject_active_route(
                            "PUBLIC EGRESS IP UNKNOWN: tidak ada IP echo yang berhasil",
                            ttl_seconds=600.0,
                        )
                    else:
                        await notify(
                            "⚠️ IP PUBLIK BELUM TERDETEKSI. Route DIRECT tidak dapat diganti otomatis karena failover nonaktif. "
                            "Tidak ada request private/API-key yang dikirim; REAL tetap OFF."
                        )
                    return False

                # Three consecutive public REST probes, each below the configured
                # latency threshold, are required before marking this route ready.
                ok, detail, latency = await asyncio.to_thread(PROXY_MANAGER._probe, route_url)
                current_identity, current_ip, current_route = self._real_permission_route_identity()
                if current_identity != identity:
                    log.info("[PUBLIC PREFLIGHT] route berubah saat probe; hasil lama diabaikan")
                    return False
                if not ok:
                    if "429" in str(detail) or "418" in str(detail) or "451" in str(detail):
                        self._real_egress_preflight_status[identity] = "RATE_LIMITED"
                        log.info("[PUBLIC PREFLIGHT] Binance membatasi public probe; route tidak diputar otomatis: %s", detail)
                        await notify(
                            "⛔ BINANCE / PUBLIC TEST RATE-LIMITED\n"
                            f"IP : {current_ip or exit_ip}\nROUTE : {current_route}\n"
                            f"DETAIL : {detail}\n"
                            "Belum ada tes API key/private. Tunggu cooldown Binance selesai, lalu kirim /real on untuk mengulang tes publik."
                        )
                        return False

                    self._real_egress_preflight_status[identity] = "PUBLIC_REJECTED"
                    log.info(
                        "[PUBLIC PREFLIGHT] route tidak lolos | route=%s | ip=%s | detail=%s",
                        current_route, current_ip or exit_ip, detail,
                    )
                    if PROXY_MANAGER.enabled:
                        PROXY_MANAGER.reject_active_route(
                            f"PUBLIC EGRESS TEST: koneksi/latensi tidak layak ({detail})",
                            ttl_seconds=600.0,
                        )
                    else:
                        await notify(
                            "⚠️ BINANCE / PUBLIC EGRESS GAGAL\n"
                            f"IP : {current_ip or exit_ip}\nROUTE : {current_route}\n"
                            f"DETAIL : {detail}\n"
                            "Tidak ada request private/API-key. REAL tetap OFF."
                        )
                    return False

                self._real_egress_preflight_status[identity] = "PUBLIC_READY"
                self._real_ip_permission_blocked_routes.discard(identity)
                PROXY_MANAGER.mark_active_route_healthy()
                log.info(
                    "[PUBLIC PREFLIGHT] READY | route=%s | exit_ip=%s | latency_max=%.0fms",
                    current_route, current_ip or exit_ip, latency,
                )
                await notify(
                    "╔══ BINANCE / PUBLIC EGRESS TEST ══╗\n"
                    f"WHITELIST IP : {current_ip or exit_ip}\n"
                    f"ROUTE        : {current_route}\n"
                    f"PUBLIC REST  : OK · {PROXY_HEALTH_SAMPLES} tes /fapi/v1/time\n"
                    f"MAX LATENSI  : {latency:.0f} ms (batas {PROXY_HEALTH_MAX_LATENCY_MS:.0f} ms)\n"
                    "API KEY/IP   : BELUM DITES — tidak ada request private.\n"
                    "STATUS       : ROUTE SIAP. Silakan whitelist IP di Binance API Management.\n"
                    "Setelah whitelist tersimpan, kirim /real on untuk pemeriksaan akun dan aktivasi."
                )
                return True
            except Exception as exc:
                current_identity, current_ip, current_route = self._real_permission_route_identity()
                self._real_egress_preflight_status[identity] = "PUBLIC_ERROR"
                log.info("[PUBLIC PREFLIGHT] error pada route %s: %s", current_route, exc)
                if current_identity == identity and PROXY_MANAGER.enabled:
                    PROXY_MANAGER.reject_active_route(
                        f"PUBLIC EGRESS TEST ERROR: {str(exc)[:160]}",
                        ttl_seconds=600.0,
                    )
                else:
                    await notify(
                        "⚠️ BINANCE / PUBLIC EGRESS TEST GAGAL\n"
                        f"IP : {current_ip or '?'}\nROUTE : {current_route}\n"
                        f"DETAIL : {str(exc)[:400]}\n"
                        "Tidak ada request private/API-key dan REAL tetap OFF."
                    )
                return False

    @staticmethod
    def _short_duration(seconds: float) -> str:
        total = max(0, int(seconds))
        hours, rem = divmod(total, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    async def _notify_binance_cooldown(
        self, exc: Exception | None = None, *, source: str = "ENGINE", symbol: str | None = None
    ) -> None:
        """Send a single robot-style state notice per meaningful cooldown transition."""
        if isinstance(exc, BinanceRateLimitError) and getattr(exc, "internal", False):
            return  # locally-held requests are not new exchange events
        remaining = self._binance_cooldown_remaining()
        if remaining <= 0:
            return
        text_value = str(exc or BINANCE_COOLDOWN.reason())
        match = re.search(r"HTTP\s+(418|429)", text_value)
        status = int(getattr(exc, "status_code", 0) or (match.group(1) if match else 429))
        endpoint = str(getattr(exc, "endpoint", "") or "")
        if not endpoint:
            endpoint_match = re.search(r"(/fapi/[^ :]+)", text_value)
            endpoint = endpoint_match.group(1) if endpoint_match else "REST"
        until_epoch = float(BINANCE_COOLDOWN._until_epoch or (time.time() + remaining))
        now_mono = time.monotonic()
        # Notify at first occurrence, status escalation 429->418, or materially
        # extended server ban. Suppress repeated warnings from the same cooldown.
        first = self._binance_notice_last_sent <= 0
        escalated = self._binance_notice_status != status
        extended = until_epoch > self._binance_notice_until_epoch + 120.0
        heartbeat = now_mono - self._binance_notice_last_sent >= 900.0
        if not (first or escalated or extended or heartbeat):
            return
        self._binance_notice_last_sent = now_mono
        self._binance_notice_status = status
        self._binance_notice_until_epoch = max(self._binance_notice_until_epoch, until_epoch)
        local_until = datetime.fromtimestamp(until_epoch, timezone.utc).astimezone(TZ)
        used = "—"
        if API_STATS.used_weight is not None and API_STATS.used_weight_at is not None and time.monotonic() - API_STATS.used_weight_at <= 60:
            used = f"{API_STATS.used_weight}/{BINANCE_IP_WEIGHT_LIMIT}"
        active_real = sum(1 for t in self.active_trades.values() if t.real_enabled and t.status in {"PENDING", "FILLED"})
        gtc_real = sum(1 for t in self.active_trades.values() if t.real_enabled and t.status in {"PENDING", "FILLED"} and (t.preserve_gtc_after_cooldown or t.real_submit_ambiguous))
        mode = "IP BAN" if status == 418 else "RATE THROTTLE"
        lines = [
            "╔══ BINANCE / RATE GOVERNOR ══╗",
            f"STATE     : {mode} · HTTP {status}",
            f"SOURCE    : {source}" + (f" · {symbol}" if symbol else ""),
            f"ENDPOINT  : {endpoint}",
            f"IP WEIGHT : {used}",
            f"COOLDOWN  : {self._short_duration(remaining)} remaining",
            f"RESUME ETA: {local_until.strftime('%d-%m-%Y %H:%M:%S WIB')}",
            "──────────────────────────────",
            "REST      : PAUSED · no request burst",
            f"ORDERS    : {active_real} REAL active · {gtc_real} preserved/uncertain",
            f"USER WS   : {self.user_ws.status} · private",
            f"MARKET WS : {self.ws.status} · {len(self.ws.symbols())} symbols",
            f"CMD QUEUE : {len(self.deferred_commands)} waiting",
            f"SCANNER   : {'PAUSED' if self.scan_enabled else 'OFF'} · cursor {self._scan_resume_cursor}",
            "──────────────────────────────",
            "Existing Binance LIMIT orders are not canceled by cooldown.",
            "WebSocket events continue; REST reconciliation resumes automatically.",
        ]
        await self.reply("\n".join(lines))
        log.info("[BINANCE] rate governor notified | status=%s endpoint=%s source=%s remaining=%.0fs", status, endpoint, source, remaining)

    async def _notify_binance_recovered(self) -> None:
        if not self._was_in_binance_cooldown:
            return
        await self.reply(
            "╔══ BINANCE / LINK RESTORED ══╗\n"
            "STATE     : NORMAL\n"
            "REST      : AVAILABLE\n"
            "NEXT      : reconcile orders → positions → deferred commands → scanner\n"
            f"MARKET WS : {self.ws.status} · {len(self.ws.symbols())} symbols\n"
            f"CMD QUEUE : {len(self.deferred_commands)} waiting\n"
            "Existing LIMIT orders have been preserved during cooldown."
        )
        self._binance_notice_last_sent = 0.0
        self._binance_notice_status = None
        self._binance_notice_until_epoch = 0.0

    async def _restore_cooldown_from_github(self) -> None:
        """Restore a shared IP ban only when GitHub sharing is explicitly enabled.

        A GitHub marker may belong to a different machine/public egress IP.
        Local Windows runs therefore restore only their own data/ marker by default.
        """
        if not BINANCE_COOLDOWN_GITHUB_SYNC:
            log.info("[BINANCE] GitHub cooldown marker diabaikan; memakai state IP lokal saja.")
            return
        raw = await self._remote_or_local(BINANCE_COOLDOWN_PATH)
        if raw:
            try:
                payload = json.loads(raw.decode("utf-8"))
                BINANCE_COOLDOWN.merge_persisted_payload(payload)
                self._last_cooldown_github_update = float(payload.get("updated_epoch") or 0.0)
            except Exception:
                log.warning("Persisted Binance cooldown JSON invalid; keep local marker only.", exc_info=True)
        self._was_in_binance_cooldown = self._binance_cooldown_remaining() > 0

    async def _sync_cooldown_marker_to_github(self) -> None:
        """Publish a changed cooldown marker only for a deliberately shared IP."""
        if not BINANCE_COOLDOWN_GITHUB_SYNC:
            return
        path = BINANCE_COOLDOWN._state_path
        try:
            raw = path.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
            updated = float(payload.get("updated_epoch") or 0.0)
            if updated <= self._last_cooldown_github_update:
                return
            await self._queue_github_write(
                BINANCE_COOLDOWN_PATH, raw, "volumatic: persist Binance IP cooldown"
            )
            self._last_cooldown_github_update = updated
            log.info("[BINANCE] cooldown marker masuk GitHub outbox untuk recovery lintas-restart.")
        except FileNotFoundError:
            return
        except Exception as exc:
            log.warning("[BINANCE] cooldown marker GitHub gagal disinkron; local fallback tetap aktif: %s", exc)

    async def _load_history(self) -> None:
        raw = await self._remote_or_local(HISTORY_TRADES_PATH)
        if raw:
            try:
                records = json.loads(raw.decode("utf-8"))
                self.history_records = [x for x in records if isinstance(x, dict)] if isinstance(records, list) else []
            except Exception:
                log.exception("Trade history JSON tidak valid; fallback kosong.")
                self.history_records = []
        raw_events = await self._remote_or_local(HISTORY_EVENTS_PATH)
        self.history_events = []
        if raw_events:
            for line in raw_events.decode("utf-8", errors="replace").splitlines():
                try:
                    item = json.loads(line)
                    if isinstance(item, dict): self.history_events.append(item)
                except json.JSONDecodeError:
                    log.warning("events.jsonl berisi satu baris invalid; dilewati.")
        self._history_dirty = False

    async def _load_notes(self) -> None:
        raw = await self._remote_or_local(NOTES_PATH)
        if not raw:
            self.notes = []
            return
        try:
            data = json.loads(raw.decode("utf-8"))
            self.notes = [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
        except Exception:
            log.exception("Notes JSON tidak valid.")
            self.notes = []

    async def add_note(self, text: str) -> None:
        value = str(text or "").strip()
        if not value:
            await self.show_notes()
            return
        self.notes.append({"note_id": uuid4().hex[:12].upper(), "text": value[:3000], "created_at": iso_utc(), "created_at_wib": format_wib(now_utc())})
        await self._persist_bytes(self.session_notes_path, json.dumps(self.notes, ensure_ascii=False, indent=2).encode(), "volumatic: add session note")
        await self.reply("✅ Catatan tersimpan.")

    async def show_notes(self) -> None:
        if not self.notes:
            await self.reply("Belum ada catatan. Gunakan /catatan isi catatan.")
            return
        lines = [f"{x.get('note_id')} • {x.get('created_at_wib', '-')}\n{x.get('text', '')}" for x in self.notes[-30:]]
        await self.reply("CATATAN\n\n" + "\n\n".join(lines))

    async def _persist_history(self) -> None:
        async with self._history_lock:
            trades = json.dumps(self.history_records, ensure_ascii=False, indent=2).encode("utf-8")
            events = ("\n".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) for x in self.history_events[-20000:]) + ("\n" if self.history_events else "")).encode("utf-8")
            await self._persist_bytes(self.session_history_trades_path, trades, "volumatic: update session trade history")
            await self._persist_bytes(self.session_history_events_path, events, "volumatic: update session event log")

    async def _record_event(self, event: str, trade: Trade | None = None, **extra: Any) -> None:
        item = {
            "event_id": uuid4().hex,
            "event": event,
            "timestamp": iso_utc(),
            "timestamp_wib": format_wib(now_utc()),
            "strategy": volumatic.STRATEGY_NAME,
            "trade_id": trade.trade_id if trade else extra.pop("trade_id", None),
            "pair": trade.pair if trade else extra.pop("pair", None),
            "direction": trade.direction if trade else extra.pop("direction", None),
            "timeframe": trade.timeframe if trade else extra.pop("timeframe", self.timeframe),
            **extra,
        }
        self.history_events.append(item)
        await self._persist_history()
        log.info("[EVENT] %s %s %s", event, item.get("pair") or "-", item.get("trade_id") or "-")

    async def _save_active_state(self) -> None:
        payload = {
            "strategy": volumatic.STRATEGY_NAME,
            "version": volumatic.STRATEGY_VERSION,
            "updated_at": iso_utc(),
            "active_trades": [t.to_record() for t in self.active_trades.values() if t.status in {"PENDING", "FILLED"}],
        }
        await self._persist_bytes(SETUPS_PATH, json.dumps(payload, ensure_ascii=False, indent=2).encode(), "volumatic: active trade state")

    async def _load_active_state(self) -> None:
        self.legacy_active_snapshot_count = 0
        raw = await self._remote_or_local(SETUPS_PATH)
        if not raw:
            return
        try:
            payload = json.loads(raw.decode("utf-8"))
            rows = payload.get("active_trades", []) if isinstance(payload, dict) else []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                status = str(row.get("status") or "").upper()
                row_strategy = str(row.get("strategy_name") or row.get("strategy") or "").upper()
                if row_strategy != volumatic.STRATEGY_NAME:
                    if status in {"PENDING", "FILLED"}:
                        self.legacy_active_snapshot_count += 1
                    continue
                try:
                    trade = Trade.from_record(row)
                    if trade.direction not in {"LONG", "SHORT"} or trade.timeframe not in volumatic.TIMEFRAME_MS:
                        raise ValueError("Arah/timeframe snapshot tidak valid.")
                    if (
                        trade.status == "PENDING"
                        and trade.strategy_version != volumatic.STRATEGY_VERSION
                        and not trade.real_enabled
                    ):
                        log.info(
                            "[MIGRATION] legacy local pending trace discarded | %s %s v%s",
                            trade.pair, trade.direction, trade.strategy_version,
                        )
                        continue
                except Exception:
                    log.exception("Trade Volumatic gagal dipulihkan.")
                    continue
                if trade.status in {"PENDING", "FILLED"} and trade.pair:
                    self.active_trades[trade.trade_id] = trade
            if self.legacy_active_snapshot_count:
                log.critical(
                    "[MIGRATION] %s trade aktif dari strategi lama tidak diadopsi otomatis. "
                    "Periksa/selesaikan posisi, pending order, dan algo order lama di Binance.",
                    self.legacy_active_snapshot_count,
                )
        except Exception as exc:
            log.warning("Active trade snapshot gagal dibaca: %s", exc)

    async def save_setups(self) -> None:
        await self._save_active_state()
        summary = self._github_outbox_summary()
        await self.reply(
            f"✅ {sum(t.status in {'PENDING','FILLED'} for t in self.active_trades.values())} trade aktif tersimpan lokal dan masuk antrean GitHub.\n"
            f"Outbox pending: {summary['pending']} file. Gunakan /sync status untuk melihat konfirmasi upload."
        )

    async def open_setups(self) -> None:
        if self.active_trades:
            await self.reply("Trade aktif sudah dimuat. Tidak akan menimpa state yang sedang berjalan.")
            return
        await self._load_active_state()
        if self._binance_cooldown_remaining() > 0:
            if self.active_trades:
                await self.ws.start()
            await self._sync_ws_symbols()
            for restored_trade in list(self.active_trades.values()):
                if restored_trade.status == "FILLED" and not restored_trade.real_enabled:
                    self._schedule_ema_exit_initialization(restored_trade)
            await self.reply(
                f"✅ Snapshot lokal dimuat. Trade aktif: {len(self.active_trades)}. "
                f"Binance REST cooldown masih {self._binance_cooldown_remaining():.0f}s; "
                "rekonsiliasi exchange akan berjalan otomatis setelah API pulih."
            )
            return
        await self._reconcile_restored_trades()
        if self.active_trades:
            await self.ws.start()
        await self._sync_ws_symbols()
        for restored_trade in list(self.active_trades.values()):
            if restored_trade.status == "FILLED" and not restored_trade.real_enabled:
                self._schedule_ema_exit_initialization(restored_trade)
        await self.reply(f"✅ Snapshot dimuat dan direkonsiliasi. Trade aktif: {len(self.active_trades)}.")

    # ----------------------------- Startup -------------------------------
    async def start(self) -> None:
        """Start a fresh in-memory engine session without restoring prior data.

        /try is intentionally a clean boot: no runtime settings, history, notes,
        active-trade snapshots, deferred commands, cooldown markers, saved
        listenKeys, scanner cursors, or previous Autostop state are imported.
        Exchange market data is fetched only after an explicit /scan on.
        PAPER and REAL public Binance traffic always use the VPS public IP directly.
        No ProxyScrape discovery, external proxy, or PAPER-specific egress lane is started.
        REAL egress preflight is deferred until the user explicitly sends /real on.
        """
        if self._running:
            return
        self._running = True
        self._started_monotonic = time.monotonic()
        self._real_egress_preflight_status.clear()
        log.info(
            "[BINANCE] outbound route configured | egress_id=%s | proxy=%s (REST + WebSocket)",
            PROXY_MANAGER.egress_id, "ON" if PROXY_MANAGER.active_url else "OFF",
        )
        log.info(
            "[BINANCE EGRESS] PAPER=VPS-DIRECT | REAL=VPS-DIRECT | shared_route=%s | proxies=DISABLED",
            PROXY_MANAGER.describe(),
        )
        PROXY_MANAGER.bind(asyncio.get_running_loop(), self._on_egress_changed)
        # One shared manager serves PAPER and REAL. It is instantiated as
        # DIRECT with no proxy URL, so all Binance public traffic exits via VPS.
        self.real_mode = False
        self.scan_enabled = False
        self._scan_trigger_now = False
        self.scan_schedule_slots = ()
        self.scan_schedule_waiting = False
        self.scan_schedule_armed_at = None
        self.scan_schedule_activated_at = None
        self._scan_schedule_last_fired_minute = None
        self.timeframe = SIGNAL_TF
        self._len_override = None
        self.trend_length = volumatic.DEFAULT_TREND_LENGTH
        self.ema_filter_length = (9, 21)
        self.h1_enabled = True
        self.h1_exit_enabled = True
        self.mirror_enabled = True
        self.stop_balance = None
        self._h1_toggle_generation = 0
        self.supertrend_atr_length = volumatic.SUPERTREND_ATR_LENGTH
        self.supertrend_factor = volumatic.SUPERTREND_FACTOR
        self.rr_target = Decimal("3")
        self.rr_min = Decimal("3")
        self.rr_max = Decimal("4")
        self.margin_usdt = DEFAULT_MARGIN_USDT
        self.leverage = DEFAULT_LEVERAGE
        self.min_margin_enabled = False
        self.max_active_trades = MAX_ACTIVE_TRADES
        self.active_trades.clear()
        self._ema_exit_init_tasks.clear()
        self._ema_exit_last_retry.clear()
        self._ema_exit_close_last_check.clear()
        self.exchange_positions.clear()
        self.exchange_open_orders.clear()
        self._exchange_algo_sync_at.clear()
        self._exchange_algo_orders_by_symbol.clear()
        self.exchange_snapshot_at = None
        self._last_user_ws_reconnect_count = 0
        self.history_records.clear()
        self.history_events.clear()
        self.notes.clear()
        self.deferred_commands.clear()
        self.last_processed_candles.clear()
        self.last_position_candles.clear()
        self._live_signal_candles.clear()
        self._live_signal_last_eval.clear()
        self._live_signal_seen.clear()
        self._bubble_trace_states.clear()
        self._signal_retries.clear()
        self._scan_resume_cursor = 0
        self._scan_resume_boundary_ms = 0
        self._scan_resume_timeframe = SIGNAL_TF
        self._scan_resume_trend_length = self.trend_length
        self._scan_interrupted_by_cooldown = False
        self._scan_protection_paused = False
        self._was_in_binance_cooldown = False
        # Restore a persisted Binance ban only when its saved egress identity matches
        # this process. Legacy markers without egress_id and markers from another
        # proxy/direct IP are ignored; matching-IP bans remain protected on restart.
        try:
            BINANCE_COOLDOWN._restore_persisted_cooldown()
            await self._restore_cooldown_from_github()
            if self._binance_cooldown_remaining() > 0:
                self._rest_recovery_active = True
                log.warning("[START] Binance IP cooldown restored: %.0fs remaining; REST held.", self._binance_cooldown_remaining())
        except Exception:
            log.warning("[START] cooldown restore failed", exc_info=True)
        self._last_scan_boundary_ms = 0
        self.symbols.clear()
        self._scanner_symbols.clear()
        self.prices.clear()
        self.banned_symbols.clear()
        try:
            await self._load_banned_symbols()
        except Exception as exc:
            log.warning("[BAN] permanent symbol list could not be loaded; local fallback/empty list used: %s", exc)

        if not self._telegram_error_handler_added:
            for handler in list(log.handlers):
                if isinstance(handler, TelegramErrorHandler) and handler is not self._telegram_error_handler:
                    log.removeHandler(handler)
            self._telegram_error_handler.attach()
            log.addHandler(self._telegram_error_handler)
            self._telegram_error_handler_added = True

        # Startup does not load exchangeInfo, wallet baseline, open orders, private
        # WS, or GitHub state. A separate read-only account permission preflight is
        # scheduled after this startup announcement; it does not adopt positions.
        self._real_equity_baseline = None
        self._realized_since_baseline = Decimal("0")
        self._autostop_notice_state = None
        self._autostop_last_state_notice_at = 0.0
        if self.autostop_percent is not None:
            self._equity_peak = None
            self._equity_last = None
            self._autostop_triggered = False
            self._autostop_source = None
            self._autostop_data_hold = True
        else:
            self._equity_peak = None
            self._equity_last = None
            self._autostop_triggered = False
            self._autostop_data_hold = False
            self._autostop_source = None

        self._github_sync_wakeup.set()
        self._github_sync_task = asyncio.create_task(self._github_sync_loop(), name="volumatic-github-outbox")
        self._maintenance_task = asyncio.create_task(self._maintenance_loop(), name="volumatic-maintenance")
        self._scan_task = asyncio.create_task(self._scan_loop(), name="volumatic-scanner")
        self._fc_reset_state()
        self._fc_task = asyncio.create_task(self._fc_guard_loop(), name="volumatic-fc-guard")
        await self._save_active_state()  # overwrite stale bot-local active/pending snapshot with an empty ledger
        log.info(
            f"[START] FRESH Volumatic v2.4.0 session | scanner=OFF | M15 LEN{self.trend_length} | BTC+ALT H4 EMA9/21 | H1 EMA9/21 | ST{self.supertrend_atr_length}x{self.supertrend_factor:g} | fixed SL/TP | permanent bans=%s",
            len(self.banned_symbols),
        )
        await self.reply(
            "🟢 VOLUMATIC v2.4.0 / FRESH SESSION\n\n"
            "Runtime state : CLEAN — seluruh record posisi aktif dan pending lokal dikosongkan\n"
            f"Permanent bans: {len(self.banned_symbols)} simbol dimuat\n"
            f"Analisa       : M15 Volumatic LEN{self.trend_length} · BTC+ALT H4 EMA9/21 · H1 EMA9/21\n"
            f"Protection    : M15 Supertrend ATR{self.supertrend_atr_length} Factor{self.supertrend_factor:g} · TP base 3R, liquidity extension 3R–4R\n"
            "Execution     : arah mirror · SL/TP ditukar dan tetap absolut setelah fill\n"
            "Exit          : fixed SL/TP atau inverse H1 EMA9/21 cross · tanpa ST trailing\n"
            f"Max positions : {self.max_active_trades}\n"
            "Scanner       : OFF — menunggu /scan on atau /scan schedule\n"
            "REAL          : OFF — menunggu /real on\n"
            f"GitHub outbox : {self._github_outbox_summary()['pending']} pending file (auto-retry background)\n"
            "Active        : 0\n"
            "Market WS     : OFF — aktif saat scanner dimulai\n"
            "Private WS    : OFF — aktif setelah /real on\n"
            "Startup I/O   : hanya tes IP keluar + Binance public API; tidak memanggil endpoint private atau mengadopsi posisi/order.\n\n"
            "PERHATIAN: yang dikosongkan hanya ledger lokal bot. Posisi, order entry, dan Algo TP/SL yang sudah ada di Binance TIDAK ditutup/dibatalkan oleh startup; bot sesi baru tidak mengadopsinya otomatis. Periksa akun Binance secara terpisah sebelum REAL digunakan.\n"
            "PUBLIC EGRESS TEST: bot menguji IP keluar, kestabilan koneksi, dan Binance public API. Tes API key/IP hanya dilakukan setelah /real on."
        )
        # REAL preflight is intentionally deferred until explicit /real on.
        # PAPER startup uses the VPS public IP directly, same as REAL.

    async def stop(self) -> None:
        """Immediately stop this in-memory engine session without touching exchange or saved data.

        This does NOT cancel Binance orders, close positions, delete listenKeys,
        save snapshots, write runtime settings, or alter journals. Those exchange
        objects (if any) remain on Binance and must be reviewed before a fresh /try.
        """
        if not self._running:
            return
        self._running = False
        PROXY_MANAGER.bind(None, None)
        preflight_task = self._real_egress_preflight_task
        if preflight_task is not None and not preflight_task.done():
            preflight_task.cancel()
        self.scan_enabled = False
        self._scan_trigger_now = False
        self.scan_schedule_slots = ()
        self.scan_schedule_waiting = False
        self.scan_schedule_armed_at = None
        self.scan_schedule_activated_at = None
        self._scan_schedule_last_fired_minute = None
        stopping_real_mode = self.real_mode

        # Signal every loop/socket worker and any legacy EMA-init worker
        # to stop. EMA initialization tasks remain tracked for older restored states so they cannot
        # outlive /end or a Render redeploy and mutate a fresh engine instance.
        ema_workers = list(self._ema_exit_init_tasks.values())
        workers = [self._scan_task, self._maintenance_task, self._github_sync_task, self._fc_task, self.ws._task, self.user_ws._task, self._stats_live_task, *ema_workers]
        for component in (self.ws, self.user_ws):
            try:
                component._stop.set()
            except Exception:
                pass
        for task in workers:
            if task is not None and not task.done():
                task.cancel()

        # Close sockets best-effort with a strict short bound; never send REST
        # DELETE/cancel/close actions to Binance during /end.
        close_jobs = []
        for component in (self.ws, self.user_ws):
            socket = getattr(component, "_ws", None)
            if socket is not None:
                try:
                    close_jobs.append(asyncio.create_task(socket.close()))
                except Exception:
                    pass
        if close_jobs:
            done, pending = await asyncio.wait(close_jobs, timeout=0.20)
            for task in pending:
                task.cancel()
        live_workers = [task for task in workers if task is not None and not task.done()]
        if live_workers:
            done, pending = await asyncio.wait(live_workers, timeout=0.35)
            for task in pending:
                task.cancel()

        stats_message_id = self._stats_live_message_id
        self._stats_live_task = None
        self._stats_live_message_id = None
        self.real_mode = stopping_real_mode
        if stats_message_id is not None and callable(self.edit_message_text):
            try:
                frozen_dashboard = self._build_stats_dashboard(auto_refresh=False)
                await asyncio.to_thread(
                    self.edit_message_text, self._stats_live_chat_id,
                    stats_message_id, frozen_dashboard,
                )
            except Exception as exc:
                log.debug("[STATS] final dashboard freeze skipped during shutdown: %s", exc)
        self.real_mode = False

        self._scan_task = None
        self._maintenance_task = None
        self._github_sync_task = None
        self._fc_task = None
        self._ema_exit_init_tasks.clear()
        self._ema_exit_close_locks.clear()
        self._ema_exit_close_last_check.clear()
        self._ema_exit_last_retry.clear()
        self.ws._task = None
        self.user_ws._task = None
        self.ws._ws = None
        self.user_ws._ws = None
        self.ws.connected = False
        self.user_ws.connected = False
        self.ws._desired_symbols.clear()
        self.ws._subscribed_symbols.clear()

        # Local resource release only; no network request is performed here.
        try:
            self.rest._session.close()
        except Exception:
            pass
        self.active_trades.clear()
        self.prices.clear()
        self._live_signal_candles.clear()
        self._live_signal_last_eval.clear()
        self._live_signal_seen.clear()
        self._bubble_trace_states.clear()
        self._m15_distance_states.clear()
        self._m5_last_closed_end_ms.clear()
        self._m5_last_closed_open_ms.clear()
        self._m5_gap_warning_at.clear()
        self._scanner_symbols.clear()
        self._signal_retries.clear()
        if self._telegram_error_handler_added:
            try:
                log.removeHandler(self._telegram_error_handler)
            except Exception:
                pass
            self._telegram_error_handler_added = False
        self.session_id = ""
        log.info("[STOP] Engine OFF (fresh-stop); no persistence writes and no Binance order/position mutation.")

    # ------------------------- Universe / scanner ------------------------
    async def _universe(self) -> list[str]:
        now = time.monotonic()
        if not self.symbols:
            # First boot still requires an authoritative exchangeInfo snapshot.
            self.symbols = await self.rest.get_exchange_info(force=False)
            self._last_universe_refresh = now
        elif now - self._last_universe_refresh > UNIVERSE_REFRESH_SECONDS:
            # Recovery has two independent asyncio loops (scanner + maintenance).
            # The scanner can reach _universe before maintenance clears the ban
            # flag, so retain the last-good metadata and advance its refresh gate
            # here too. This prevents a stale exchangeInfo request racing the
            # first post-cooldown scan batch.
            if self._was_in_binance_cooldown and self.symbols:
                self._last_universe_refresh = now
                log.info(
                    "[UNIVERSE] post-cooldown recovery uses %s cached symbols; "
                    "hourly exchangeInfo refresh deferred.", len(self.symbols),
                )
            else:
                try:
                    refreshed = await self.rest.get_exchange_info(force=True)
                except BinanceRateLimitError as exc:
                    self._last_universe_refresh = now
                    log.warning(
                        "[UNIVERSE] exchangeInfo refresh deferred by Binance rate governor; "
                        "using %s cached symbols for this session.", len(self.symbols),
                    )
                    await self._notify_binance_cooldown(exc, source="UNIVERSE REFRESH")
                else:
                    self.symbols = refreshed
                    self._last_universe_refresh = now
        result = [
            symbol for symbol, meta in self.symbols.items()
            if meta.status == "TRADING" and meta.contract_type == "PERPETUAL"
            and meta.quote_asset == "USDT" and symbol not in EXCLUDED_SYMBOLS
            and symbol not in self.banned_symbols
        ]
        return sorted(result)

    async def _send_scan_batch_report(
        self, *, timeframe: str, trend_length: int, ema_length: int | tuple[int, int] | None, batch_number: int,
        batch_start: int, batch_end: int, universe_total: int,
        stats: dict[str, Any], elapsed: float, interrupted: bool = False,
        supertrend_atr_length: int, supertrend_factor: float,
        rr_min: Decimal, rr_max: Decimal,
        configuration_changed: bool = False, pass_start: int | None = None,
    ) -> None:
        """Telegram telemetry for every completed or interrupted logical batch."""
        cooldown = self._binance_cooldown_remaining()
        used_slots, pending_only_slots, filled_slots, live_limits = self._active_slot_counts()
        capacity_full = used_slots >= self.max_active_trades
        pending_limit_exists = self._has_pending_entry_limit()
        state = (
            "REST COOLDOWN / PAUSED" if interrupted or cooldown > 0 else
            "PAUSED — TP/SL NOT ACTIVE" if self._has_unprotected_real_position() else
            "CONFIG CHANGED / RESTART" if configuration_changed else
            "SCANNING · MAX POSITIONS REACHED / ENTRY BLOCKED" if capacity_full else
            "SCANNING · PENDING SETUPS WAITING" if pending_limit_exists else
            "BATCH COMPLETE"
        )
        analyzed = int(stats.get("analyzed", stats.get("processed", 0)))
        rejected = int(stats.get("rejected", 0))
        rejection_reasons = stats.get("rejection_reasons") or {}
        requested = int(stats.get("requested", 0))
        pass_start = batch_start if pass_start is None else pass_start
        pass_expected = max(0, batch_end - pass_start + 1)
        blue = int(stats.get("blue", 0))
        red = int(stats.get("red", 0))
        no_signal = int(stats.get("no_signal", 0))
        skipped = sum(int(stats.get(k, 0)) for k in ("already_seen", "warmup", "stale"))
        filled = int(stats.get("filled", 0))
        created = int(stats.get("orders", 0))
        deferred = int(stats.get("deferred", 0))
        unknown = int(stats.get("unknown", 0))
        lines = [
            "╔══ VOL / SCAN BATCH REPORT ══╗",
            f"ENGINE    : M15 Volumatic LEN{self.trend_length} {'mirror' if self.mirror_enabled else 'normal'} + BTC+ALT H4 EMA9/21 + H1 EMA9/21",
            "ENTRY     : confirmed M15 bubble → " + ("mirror side; switched absolute SL/TP" if self.mirror_enabled else "sinyal searah; SL ST, TP RR/liquidity") + "; market-on-touch",
            "EXIT      : fixed SL/TP" + (" atau inverse H1 EMA9/21 cross" if self.h1_exit_enabled else " (H1 exit OFF)") + "; opposite bubble cancels pending only",
            f"BATCH     : {batch_number:02d} / COIN #{batch_start:04d}–#{batch_end:04d}",
            f"UNIVERSE  : {universe_total} symbols",
            f"STATE     : {state}",
            f"POSITIONS : {used_slots}/{self.max_active_trades} active · PENDING SETUPS {pending_only_slots} · LIVE LIMITS {live_limits}",
            "──────────────────────────────",
            f"PASS      : {pass_start:04d}–{min(batch_end, pass_start + requested - 1):04d}  ({requested}/{pass_expected} requested)",
            f"ANALYZED  : {analyzed}  ·  SKIPPED {skipped}",
            f"BUBBLES   : BLUE {blue}  ·  RED {red}  ·  NONE {no_signal}",
            f"REJECTED  : {rejected}",
            f"EXECUTION : NEW {created}  ·  FILLED {filled}  ·  DEFERRED {deferred}  ·  UNKNOWN {unknown}",
            f"ENTRY GUARD: MAX BLOCK {int(stats.get('max_blocked', 0))}",
            f"OTHER     : DUPLICATE {int(stats.get('duplicate', 0))}  ·  ERRORS {int(stats.get('errors', 0))}",
            f"DURATION  : {elapsed:.1f}s",
        ]
        bubble_pairs = stats.get("bubble_pairs") or []
        if bubble_pairs:
            lines.extend(["──────────────────────────────", "BUBBLE PAIRS:"])
            lines.extend(f"› {item}" for item in bubble_pairs[:16])
            if len(bubble_pairs) > 16:
                lines.append(f"› +{len(bubble_pairs) - 16} pair lain")
        if rejection_reasons:
            reason_text = " · ".join(
                f"{name} {count}" for name, count in sorted(
                    rejection_reasons.items(), key=lambda item: (-int(item[1]), str(item[0]))
                )[:6]
            )
            lines.append(f"REASONS   : {reason_text[:220]}")
        details = stats.get("details") or []
        if details:
            lines.extend(["──────────────────────────────", "SIGNAL TRACE:"])
            for detail in details[:16]:
                lines.append(f"› {detail}")
            if len(details) > 16:
                lines.append(f"› +{len(details) - 16} signal lain; detail lengkap tersimpan di event history")
        lines.append("──────────────────────────────")
        if interrupted or cooldown > 0:
            lines.append(f"GOVERNOR  : REST HOLD · {self._short_duration(cooldown)} remaining")
            lines.append(f"RESUME    : coin #{self._scan_resume_cursor + 1:04d} setelah cooldown")
            lines.append("ORDERS    : existing GTC tetap aktif · User Data WS tetap dipantau")
        elif self._has_unprotected_real_position():
            lines.append("PAUSE     : menunggu Binance TP dan SL terkonfirmasi aktif; scanner tidak membuat entry baru")
        else:
            if capacity_full:
                lines.append("ENTRY GUARD: MAX POSITIONS REACHED · sinyal tetap dipindai, entry baru diblokir")
            if pending_limit_exists:
                lines.append("INFO      : pending setup/order tidak memakai slot; slot hanya untuk posisi aktif")
            if configuration_changed:
                lines.append("NEXT      : mengulang siklus dengan parameter terbaru dari coin #0001")
            elif batch_end < universe_total:
                next_start = batch_end + 1
                next_end = min(universe_total, next_start + SCAN_MAX_PAIRS_PER_CYCLE - 1)
                lines.append(f"NEXT      : BATCH {batch_number + 1:02d} · COIN #{next_start:04d}–#{next_end:04d}")
            else:
                lines.append("NEXT      : menunggu close candle timeframe berikutnya")
        await self.reply("\n".join(lines))

    async def _check_scan_schedule_activation(self) -> bool:
        """Execute the /scan on path once a selected WIB slot is reached.

        Schedules coexist with manual scanning: arming one never turns an
        already-running scanner OFF. After the trigger, scanning remains ON
        continuously until /scan off. Schedule state is session-only.
        """
        if not self.scan_schedule_waiting or not self.scan_schedule_slots:
            return False
        now = datetime.now(TZ)
        armed_at = self.scan_schedule_armed_at or now

        # Resolve the first selected slot after the schedule was armed. Comparing
        # full datetimes (rather than only the current HH:MM) prevents a slot
        # from being missed when a long scan cycle keeps this loop busy for over
        # one minute.
        next_slot: datetime | None = None
        for selected_hhmm in self.scan_schedule_slots:
            selected_time = datetime.strptime(selected_hhmm, "%H:%M").time()
            candidate = datetime.combine(armed_at.date(), selected_time, tzinfo=TZ)
            if candidate <= armed_at:
                candidate += timedelta(days=1)
            if next_slot is None or candidate < next_slot:
                next_slot = candidate
        if next_slot is None or now < next_slot:
            return False

        hhmm = next_slot.strftime("%H:%M")
        minute_key = next_slot.strftime("%Y-%m-%d %H:%M")
        if minute_key == self._scan_schedule_last_fired_minute:
            return False
        if self._autostop_triggered:
            return False
        if self.autostop_percent is not None and self._autostop_data_hold:
            return False

        self._scan_schedule_last_fired_minute = minute_key
        self.scan_schedule_waiting = False
        self.scan_schedule_activated_at = now.strftime("%d-%m-%Y %H:%M WIB")
        selected = ", ".join(self.scan_schedule_slots)

        # Execute the exact same command path as a Telegram `/scan on`.
        # This intentionally also works when the scanner is already ON: the
        # command re-arms an immediate scan without cancelling this schedule.
        log.info(
            "[SCAN SCHEDULE] slot reached; executing /scan on | slot=%s | selected=%s",
            hhmm, selected,
        )
        try:
            await self._handle_scan("/scan on")
        except Exception:
            # Keep the schedule recoverable if websocket synchronization or
            # another part of the normal /scan on path raises unexpectedly.
            self.scan_schedule_waiting = True
            self.scan_schedule_armed_at = next_slot
            raise
        if not self.scan_enabled:
            # Safety guards may reject /scan on (for example AUTOSTOP without
            # a fresh baseline). Keep the schedule for its next selected slot,
            # not in a tight retry against the slot that was just attempted.
            self.scan_schedule_waiting = True
            self.scan_schedule_armed_at = next_slot
            return False
        self.scan_schedule_armed_at = None

        await self.reply(
            "🟢 VOLUMATIC / SCHEDULE TRIGGERED\n\n"
            f"SLOT      : {hhmm} WIB\n"
            f"SELECTED  : {selected} WIB\n"
            "ACTION    : perintah /scan on dijalankan\n"
            "SCANNER   : ON — continuous\n"
            "CONTROL   : gunakan /scan off untuk menghentikan."
        )
        log.info("[SCAN SCHEDULE] activated | slot=%s | selected=%s | tf=%s", hhmm, selected, self.timeframe)
        return True

    async def _scan_loop(self) -> None:
        while self._running:
            try:
                # Schedules are independent of the current scanner state.
                # A pending slot must still fire while scans are already ON.
                if self.scan_schedule_waiting:
                    await self._check_scan_schedule_activation()
                if not self.scan_enabled:
                    await asyncio.sleep(SCAN_POLL_SECONDS)
                    continue
                if self.autostop_percent is not None and self._autostop_data_hold:
                    await asyncio.sleep(SCAN_POLL_SECONDS)
                    continue
                cooldown = self._binance_cooldown_remaining()
                if cooldown > 0:
                    self._scan_interrupted_by_cooldown = True
                    self._was_in_binance_cooldown = True
                    self._rest_recovery_active = True
                    await asyncio.sleep(min(10.0, max(2.0, cooldown)))
                    continue
                if self._rest_recovery_active:
                    await asyncio.sleep(SCAN_POLL_SECONDS)
                    continue
                if self._scan_interrupted_by_cooldown:
                    self._scan_interrupted_by_cooldown = False
                    self._scan_trigger_now = True
                    log.info("[SCAN] REST pulih; lanjutkan scanner dari cursor tersimpan.")
                if self._has_unprotected_real_position():
                    self._scan_protection_paused = True
                    await asyncio.sleep(SCAN_POLL_SECONDS)
                    continue
                if self._scan_protection_paused:
                    self._scan_protection_paused = False
                    self._scan_trigger_now = True
                    log.info("[SCAN] Binance TP/SL active; scanner resumed.")
                interval_ms = SIGNAL_MS
                boundary = (int(time.time() * 1000) // interval_ms) * interval_ms
                due = self._scan_trigger_now or boundary > self._last_scan_boundary_ms
                if due:
                    self._scan_trigger_now = False
                    self._last_scan_boundary_ms = boundary
                    await self._run_scan_cycle(boundary)
                await asyncio.sleep(SCAN_POLL_SECONDS)
            except asyncio.CancelledError:
                break
            except BinanceRateLimitError as exc:
                self._scan_interrupted_by_cooldown = True
                self._scan_trigger_now = True
                await self._notify_binance_cooldown(exc, source="SCANNER LOOP")
                log.info("[SCAN] paused by shared Binance rate governor; cursor=%s", self._scan_resume_cursor)
                await asyncio.sleep(5.0)
            except Exception as exc:
                log.exception("[SCAN] loop gagal: %s", exc)
                await asyncio.sleep(5.0)

    async def _run_scan_cycle(self, boundary_ms: int) -> None:
        if self.autostop_percent is not None and self._autostop_data_hold:
            log.info("[SCAN] held by AUTOSTOP data guard; equity snapshot belum fresh.")
            return
        if self._scan_cycle_lock.locked():
            log.info("[SCAN] cycle sebelumnya masih aktif; trigger ditahan.")
            return
        async with self._scan_cycle_lock:
            timeframe = "M15"
            trend_length = self.trend_length
            ema_filter_length = self.ema_filter_length
            h1_enabled = self.h1_enabled
            mirror_at_scan = self.mirror_enabled
            supertrend_atr_length = self.supertrend_atr_length
            supertrend_factor = self.supertrend_factor
            rr_min = self.rr_min
            rr_max = self.rr_max
            interval_ms = volumatic.TIMEFRAME_MS["M15"]
            universe = await self._universe()
            self._scanner_symbols = set(universe) if self.scan_enabled else set()
            if self.scan_enabled:
                await self._sync_ws_symbols()
            started = time.monotonic()
            processed_total = errors_total = 0
            if (
                self._scan_resume_boundary_ms != boundary_ms
                or self._scan_resume_timeframe != timeframe
                or getattr(self, "_scan_resume_trend_length", trend_length) != trend_length
                or self._scan_resume_cursor >= len(universe)
            ):
                self._scan_resume_boundary_ms = boundary_ms
                self._scan_resume_timeframe = timeframe
                self._scan_resume_trend_length = trend_length
                self._scan_resume_cursor = 0
            if not universe:
                await self.reply("╔══ VOL / SCANNER ══╗\nUNIVERSE : 0 symbols\nACTION : tidak ada pair USDT Perpetual yang memenuhi filter.")
                return

            log.info(
                "[SCAN] v2.4.0 M15 mirror cycle | LEN=%s | EMA=%s | ST_ATR=%s | ST_FACTOR=%s | pairs=%s | batch_size=%s | cursor=%s",
                trend_length, ema_filter_label(ema_filter_length), supertrend_atr_length, supertrend_factor,
                len(universe), SCAN_MAX_PAIRS_PER_CYCLE, self._scan_resume_cursor,
            )
            btc_h4_closed = None
            btc_filter_status = "ON (BTC H4 EMA)"

            await self._expire_due_pending()
            offset = self._scan_resume_cursor
            protection_paused = False
            while offset < len(universe):
                if not self._running or not self.scan_enabled:
                    break
                if (
                    self.trend_length != trend_length
                    or self.ema_filter_length != ema_filter_length
                    or self.h1_enabled != h1_enabled
                    or self.rr_min != rr_min
                    or self.rr_max != rr_max
                ):
                    self._scan_resume_cursor = 0
                    self._scan_resume_boundary_ms = 0
                    break
                logical_start = (offset // SCAN_MAX_PAIRS_PER_CYCLE) * SCAN_MAX_PAIRS_PER_CYCLE
                logical_end = min(logical_start + SCAN_MAX_PAIRS_PER_CYCLE, len(universe))
                batch = universe[offset:logical_end]
                batch_number = logical_start // SCAN_MAX_PAIRS_PER_CYCLE + 1
                batch_start, batch_end = logical_start + 1, logical_end
                pass_start = offset + 1
                batch_started = time.monotonic()
                stats: dict[str, Any] = {
                    "requested": 0, "processed": 0, "analyzed": 0,
                    "already_seen": 0, "warmup": 0, "stale": 0,
                    "no_signal": 0, "rejected": 0, "rejection_reasons": {},
                    "blue": 0, "red": 0,
                    "orders": 0, "filled": 0, "deferred": 0, "unknown": 0,
                    "ema_blocked": 0, "h1_ema_blocked": 0, "btc_ema_blocked": 0, "max_blocked": 0, "duplicate": 0,
                    "btc_filter_status": btc_filter_status,
                    "errors": 0, "details": [],
                }
                interrupted = False
                configuration_changed = False
                log.info(
                    "[SCAN] MTF batch start | batch=%02d | coins=%04d-%04d/%04d | pass_from=%04d | M15 LEN=%s | H4 EMA=%s",
                    batch_number, batch_start, batch_end, len(universe), pass_start,
                    trend_length, ema_filter_label(ema_filter_length),
                )
                for local_index, symbol in enumerate(batch):
                    absolute_index = offset + local_index
                    if (
                        self.trend_length != trend_length
                        or self.ema_filter_length != ema_filter_length
                        or self.h1_enabled != h1_enabled
                        or self.supertrend_atr_length != supertrend_atr_length
                        or self.supertrend_factor != supertrend_factor
                        or self.rr_min != rr_min
                        or self.rr_max != rr_max
                    ):
                        configuration_changed = True
                        self._scan_resume_cursor = 0
                        self._scan_resume_boundary_ms = 0
                        break
                    if self._binance_cooldown_remaining() > 0:
                        interrupted = True
                        self._scan_interrupted_by_cooldown = True
                        self._scan_trigger_now = True
                        self._scan_resume_cursor = absolute_index
                        break
                    stats["requested"] += 1
                    try:
                        m15 = await self.rest.get_klines_with_forming(
                            symbol, "15m", self._kline_history_limit(trend_length, supertrend_atr_length), interval_ms
                        )
                        if m15 is not None and len(m15) >= 5:
                            # Include all completed candles only; the last row is still forming.
                            await self._refresh_signal_trace_state(symbol, m15[:-1], trend_length)
                        h4 = await self.rest.get_klines(
                            symbol, "4h", self._h4_ema_history_limit(ema_filter_length),
                            volumatic.TIMEFRAME_MS["H4"],
                        )
                        try:
                            btc_h4_closed = await self.rest.get_klines(
                                BTC_EMA_FILTER_SYMBOL, "4h", self._h4_ema_history_limit(ema_filter_length),
                                volumatic.TIMEFRAME_MS["H4"],
                            )
                        except BinanceRateLimitError:
                            raise
                        except Exception as btc_exc:
                            btc_h4_closed = None
                            log.warning("[BTC EMA] data H4 gagal; entry diblokir fail-closed: %s", btc_exc)
                        if (
                            self.trend_length != trend_length
                            or self.ema_filter_length != ema_filter_length
                            or self.h1_enabled != h1_enabled
                            or self.supertrend_atr_length != supertrend_atr_length
                            or self.supertrend_factor != supertrend_factor
                            or self.rr_min != rr_min
                            or self.rr_max != rr_max
                        ):
                            configuration_changed = True
                            self._scan_resume_cursor = 0
                            self._scan_resume_boundary_ms = 0
                            break
                        min_m15 = max(12, trend_length + 8, supertrend_atr_length + 1)
                        min_h4 = max(3, (max(ema_filter_length) if isinstance(ema_filter_length, tuple) else (ema_filter_length or 1)))
                        if m15 is None or len(m15) < min_m15 or h4 is None or len(h4) < min_h4:
                            stats["warmup"] += 1
                            self._scan_resume_cursor = absolute_index + 1
                            continue
                        entry_open_ms = int(m15["t"][-1])
                        expiry_ms = entry_open_ms + interval_ms
                        key = f"M15:{symbol}"
                        if entry_open_ms <= int(self.last_processed_candles.get(key, 0)):
                            stats["already_seen"] += 1
                            self._scan_resume_cursor = absolute_index + 1
                            continue
                        now_ms = int(time.time() * 1000)
                        if not (entry_open_ms <= now_ms < expiry_ms) or int(m15["t"][-2]) + interval_ms != entry_open_ms:
                            self.last_processed_candles[key] = entry_open_ms
                            stats["stale"] += 1
                            self._scan_resume_cursor = absolute_index + 1
                            continue
                        signal_diagnostics: dict[str, Any] = {}
                        signal = volumatic.detect_backtest_signal(
                            m15, h4, symbol=symbol, trend_length=trend_length,
                            ema_filter_length=ema_filter_length,
                            btc_h4_closed=btc_h4_closed,
                            supertrend_atr_length=supertrend_atr_length,
                            supertrend_factor=supertrend_factor,
                            rr_min=float(rr_min),
                            rr_max=float(rr_max),
                            diagnostics=signal_diagnostics,
                            mirror=mirror_at_scan,
                        )
                        stats["analyzed"] += 1
                        if signal is not None:
                            signal["h1_enabled_at_scan"] = h1_enabled
                        if signal is None:
                            rejection_reason = str(signal_diagnostics.get("reason") or "UNCLASSIFIED_REJECTION")
                            if rejection_reason == "NO_NEW_BUBBLE":
                                stats["no_signal"] += 1
                            else:
                                stats["rejected"] += 1
                                reasons = stats["rejection_reasons"]
                                reasons[rejection_reason] = int(reasons.get(rejection_reason, 0)) + 1
                            self.last_processed_candles[key] = entry_open_ms
                            self._scan_resume_cursor = absolute_index + 1
                            continue
                        # H1 EMA entry gate: fetched only for a real signal that already
                        # passed the H4 gate, to avoid extra REST weight on every coin.
                        if h1_enabled and ema_filter_length is not None and (
                            signal.get("ema_filter_passed") is True
                        ):
                            try:
                                h1 = await self.rest.get_klines(
                                    symbol, "1h", self._h4_ema_history_limit(ema_filter_length),
                                    H1_MS, force_refresh=False,
                                )
                            except BinanceRateLimitError:
                                raise
                            except Exception as h1_exc:
                                h1 = None
                                log.warning("[H1 EMA] %s data H1 gagal; entry diblokir fail-closed: %s", symbol, h1_exc)
                            signal.update(volumatic.h1_ema_filter_state(
                                h1, ema_filter_length, str(signal.get("direction") or ""),
                                int(signal.get("signal_close_time_ms") or 0),
                            ))
                        bubble = str(signal.get("signal") or "?").upper()
                        direction = str(signal.get("direction") or "?").upper()
                        stats["blue" if bubble == "BLUE" else "red"] += 1
                        try:
                            outcome = await self._dispatch_mode_b_signal(signal, expiry_ms, source="SCANNER_M15_CONFIRMED")
                        except Exception as signal_exc:
                            self._signal_retries[key] = {
                                "signal": signal, "expiry_ms": expiry_ms, "key": key,
                                "attempts": 0, "last_error": str(signal_exc)[:500],
                                "source": "SCANNER_M15_CONFIRMED",
                            }
                            stats["errors"] += 1
                            errors_total += 1
                            outcome = "ERROR_RETRY"
                            log.exception("[SIGNAL] %s %s failed: %s", symbol, bubble, signal_exc)
                        if outcome == "ORDER_CREATED": stats["orders"] += 1
                        elif outcome == "ORDER_FILLED": stats["filled"] += 1
                        elif outcome == "ORDER_DEFERRED": stats["deferred"] += 1
                        elif outcome == "ORDER_UNKNOWN": stats["unknown"] += 1
                        elif outcome == "EMA_BLOCKED": stats["ema_blocked"] += 1
                        elif outcome == "H1_EMA_BLOCKED": stats["h1_ema_blocked"] += 1
                        elif outcome == "BTC_EMA_BLOCKED": stats["btc_ema_blocked"] += 1
                        elif outcome == "MAX_BLOCKED": stats["max_blocked"] += 1
                        elif outcome in {"DUPLICATE", "IGNORED_TIMEFRAME", "EXCHANGE_SLOT_EXISTS"}: stats["duplicate"] += 1
                        stats["details"].append(
                            f"#{absolute_index+1:04d} {symbol} {bubble}/{direction} M15LEN{trend_length} "
                            f"H4EMA={signal.get('ema_filter_value')}/{signal.get('ema_filter_slow_value')} BTC={signal.get('btc_ema_filter_reason')} "
                            f"H1EMA={signal.get('h1_ema_filter_value')}/{signal.get('h1_ema_filter_slow_value')}({signal.get('h1_ema_filter_reason', '-')}) "
                            f"ENTRY={signal.get('entry_price')} SL={signal.get('stop_loss')} "
                            f"TP={signal.get('take_profit')} RR={signal.get('take_profit_rr')} "
                            f"SRC={signal.get('take_profit_source')} {outcome}"[:230]
                        )
                        self.last_processed_candles[key] = entry_open_ms
                        if outcome != "ERROR_RETRY":
                            self._signal_retries.pop(key, None)
                        stats["processed"] += 1
                        processed_total += 1
                        self._scan_resume_cursor = absolute_index + 1
                        # Pending setups/orders do not consume position capacity.
                        # The scanner continues through the full universe; the
                        # max-position guard is checked again at actual entry.
                        if self._has_unprotected_real_position():
                            self._scan_protection_paused = True
                            protection_paused = True
                            break
                    except BinanceRateLimitError as exc:
                        stats["errors"] += 1
                        errors_total += 1
                        interrupted = True
                        self._scan_interrupted_by_cooldown = True
                        self._scan_trigger_now = True
                        self._scan_resume_cursor = absolute_index
                        await self._notify_binance_cooldown(exc, source="SCANNER M15/H4 OR ORDER", symbol=symbol)
                        break
                    except Exception as exc:
                        stats["errors"] += 1
                        errors_total += 1
                        self._scan_resume_cursor = absolute_index + 1
                        log.exception("[SCAN] %s M15/H4 failed: %s", symbol, exc)
                    if SCAN_PAIR_DELAY_SECONDS > 0:
                        await asyncio.sleep(SCAN_PAIR_DELAY_SECONDS)

                release_memory()
                await self._send_scan_batch_report(
                    timeframe="M15 (EMA H4)", trend_length=trend_length,
                    ema_length=ema_filter_length, supertrend_atr_length=supertrend_atr_length,
                    supertrend_factor=supertrend_factor, rr_min=rr_min, rr_max=rr_max,
                    batch_number=batch_number, batch_start=batch_start, batch_end=batch_end,
                    universe_total=len(universe), stats=stats,
                    elapsed=time.monotonic()-batch_started, interrupted=interrupted,
                    configuration_changed=configuration_changed, pass_start=pass_start,
                )
                await self._save_runtime_settings()
                await self._save_active_state()
                if configuration_changed:
                    self._scan_trigger_now = bool(self.scan_enabled and not self._autostop_triggered)
                    break
                if interrupted or self._binance_cooldown_remaining() > 0 or self._scan_interrupted_by_cooldown:
                    self._scan_trigger_now = True
                    break
                if protection_paused:
                    log.warning("[SCAN] paused: Binance TP/SL are not both confirmed active yet.")
                    break
                if self._scan_resume_cursor >= logical_end:
                    offset = logical_end
                else:
                    break

            completed = self._scan_resume_cursor >= len(universe)
            if completed:
                self._scan_resume_cursor = 0
                self._scan_resume_boundary_ms = 0
                self._scan_resume_timeframe = "M15"
            await self._save_runtime_settings()
            await self._save_active_state()
            await self._sync_ws_symbols()
            if self._scan_interrupted_by_cooldown or self._binance_cooldown_remaining() > 0:
                self._scan_trigger_now = True
            elapsed = time.monotonic() - started
            log.info(
                "[SCAN] cycle %s | signal_tf=M15 ema_tf=H4 btc_filter=%s | processed=%s/%s | errors=%s | cursor=%s | "
                "max_positions=%s pending_setups=%s protection_pause=%s | duration=%.1fs",
                "complete" if completed else "paused", btc_filter_status, processed_total, len(universe), errors_total,
                self._scan_resume_cursor, len(self._active_slot_projection()), self._has_pending_entry_limit(),
                self._has_unprotected_real_position(), elapsed,
            )

    async def _dispatch_mode_b_signal(
        self, signal: dict[str, Any], expiry_ms: int, *, source: str
    ) -> str:
        """Dispatch one closed M15 bubble; name kept for launcher/runtime compatibility."""
        if not self.scan_enabled:
            return "SCANNER_OFF"
        pair = normalize_symbol(signal.get("symbol") or "")
        timeframe = SIGNAL_TF
        direction = str(signal.get("direction") or "").upper()
        signal_close = int(signal.get("confirmation_close_time_ms") or signal.get("signal_close_time_ms") or 0)
        bubble_open = int(signal.get("bubble_open_time_ms") or signal.get("signal_open_time_ms") or 0)
        token = f"{bubble_open}:{str(signal.get('signal') or direction).upper()}"
        key = f"M15:{pair}"
        seen = self._live_signal_seen.setdefault(key, set())
        if token in seen:
            return "DUPLICATE"
        seen.add(token)
        try:
            outcome = await self._handle_signal(signal, int(expiry_ms))
        except BinanceRateLimitError as exc:
            self._signal_retries[key] = {
                "signal": dict(signal), "expiry_ms": int(expiry_ms), "key": key,
                "attempts": 0, "last_error": str(exc)[:500], "source": str(source),
            }
            self._was_in_binance_cooldown = True
            self._scan_interrupted_by_cooldown = True
            await self._notify_binance_cooldown(exc, source=f"{source} / M15 ORDER", symbol=pair)
            await self._record_event("M15_SIGNAL_DEFERRED_RATE_LIMIT", None,
                                     pair=pair, timeframe=timeframe, direction=direction,
                                     signal=signal.get("signal"), signal_close_ms=signal_close,
                                     bubble_open_ms=bubble_open, expiry_ms=int(expiry_ms), source=source)
            return "ORDER_DEFERRED"
        await self._record_event("M15_CONFIRMED_SIGNAL_DISPATCHED", None,
                                 pair=pair, timeframe=timeframe, direction=direction,
                                 signal=signal.get("signal"), signal_close_ms=signal_close,
                                 bubble_open_ms=bubble_open, entry_price=signal.get("entry_price"),
                                 sl=signal.get("stop_loss"), tp=signal.get("take_profit"),
                                 source=source, outcome=outcome)
        return outcome

    def _active_slot_projection(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Project active position capacity; pending entries/orders never reserve slots.

        A slot is one non-zero position by symbol+direction. Local FILLED trades
        cover the short interval between Binance ORDER_TRADE_UPDATE and the
        account-position event; the exchange position cache also captures manual
        or adopted Binance exposure. NEW/PARTIALLY_FILLED entry orders and local
        price-waiting setups are deliberately excluded from max-position usage.
        """
        slots: dict[tuple[str, str], dict[str, Any]] = {}

        def ensure(symbol: str, direction: str) -> dict[str, Any] | None:
            pair = normalize_symbol(symbol)
            side = str(direction or "").upper()
            if not pair or side not in {"LONG", "SHORT"}:
                return None
            return slots.setdefault((pair, side), {"filled": False, "trades": [], "positions": []})

        # A FILLED local trade represents real or simulated open exposure. PENDING
        # signal watches are not positions and are intentionally ignored here.
        for trade in self.active_trades.values():
            if trade.status != "FILLED":
                continue
            # In REAL mode, capacity reflects Binance exposure only. In PAPER
            # mode, filled simulations remain countable as simulated positions.
            if self.real_mode and not (trade.real_enabled or trade.exchange_adopted):
                continue
            item = ensure(trade.pair, trade.direction)
            if item is None:
                continue
            item["filled"] = True
            item["trades"].append(trade)

        # Binance account/ACCOUNT_UPDATE cache is authoritative for non-zero
        # positions, including manually opened positions with no local Trade row.
        for (symbol, _position_side), position in self.exchange_positions.items():
            if not isinstance(position, dict):
                continue
            raw_amount = position.get("_position_amount_decimal", position.get("positionAmt", "0"))
            try:
                amount = parse_signed_decimal(str(raw_amount or "0"))
            except Exception:
                amount = Decimal("0")
            if amount == 0:
                continue
            direction = self._exchange_position_direction(position, amount)
            item = ensure(symbol, direction or ("LONG" if amount > 0 else "SHORT"))
            if item is not None:
                item["filled"] = True
                item["positions"].append(position)

        return slots

    def _has_pending_entry_limit(self) -> bool:
        """True while any local pending setup or Binance entry order is waiting."""
        if any(trade.status == "PENDING" for trade in self.active_trades.values()):
            return True
        return any(
            isinstance(order, dict)
            and str(order.get("status") or order.get("X") or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}
            for order in self.exchange_open_orders.values()
        )

    def _scanner_state_label(self) -> str:
        """Return scanner state; reaching max blocks entries, not signal analysis."""
        if self._autostop_triggered:
            return "LOCKED AUTOSTOP"
        if not self.scan_enabled:
            return "WAITING SCHEDULE" if self.scan_schedule_waiting else "OFF"
        if self._binance_cooldown_remaining() > 0:
            return "PAUSED — REST COOLDOWN"
        if self.autostop_percent is not None and self._autostop_data_hold:
            return "PAUSED — WAITING EQUITY DATA"
        if self._has_unprotected_real_position():
            return "PAUSED — TP/SL BINANCE BELUM AKTIF"
        used_positions = len(self._active_slot_projection())
        if used_positions >= self.max_active_trades:
            return "ON — MAX POSITIONS REACHED (NEW ENTRIES BLOCKED)"
        return "ON"

    def _has_unprotected_real_position(self) -> bool:
        """Hold new scans while a bot-managed LIVE position lacks confirmed TP+SL."""
        return any(
            trade.real_enabled and not trade.exchange_adopted and trade.status == "FILLED"
            and trade.protection_state not in {"ACTIVE", NO_SLTP}
            for trade in self.active_trades.values()
        )

    def _active_slot_counts(self) -> tuple[int, int, int, int]:
        """Return (active positions, pending setups, active positions, live LIMITs)."""
        slots = self._active_slot_projection()
        pending_setups = sum(1 for trade in self.active_trades.values() if trade.status == "PENDING")
        live_limits = sum(
            1 for order in self.exchange_open_orders.values()
            if isinstance(order, dict)
            and str(order.get("status") or order.get("X") or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}
        )
        active_positions = len(slots)
        return active_positions, pending_setups, active_positions, live_limits

    @staticmethod
    def _exchange_position_keys(rows: Any) -> set[tuple[str, str]]:
        """Return unique non-zero Binance USD-M position keys from an account snapshot."""
        keys: set[tuple[str, str]] = set()
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            symbol = normalize_symbol(str(row.get("symbol") or row.get("s") or ""))
            if not symbol:
                continue
            raw_amount = row.get("positionAmt", row.get("pa", "0"))
            try:
                amount = parse_signed_decimal(str(raw_amount or "0"))
            except Exception:
                continue
            if amount == 0:
                continue
            side = str(row.get("positionSide") or row.get("ps") or "BOTH").upper()
            direction = side if side in {"LONG", "SHORT"} else ("LONG" if amount > 0 else "SHORT")
            keys.add((symbol, direction))
        return keys

    @classmethod
    def _count_exchange_positions(cls, rows: Any) -> int:
        """Count unique non-zero Binance USD-M positions from a fresh account snapshot."""
        return len(cls._exchange_position_keys(rows))

    def _count_active_binance_positions(self, rows: Any) -> int:
        """Combine the fresh account snapshot with fills already confirmed by Binance.

        ORDER_TRADE_UPDATE can arrive just before /account reflects the fill. The
        local FILLED REAL trade is therefore merged into the snapshot so two
        pending setups touching together cannot overrun MAX during that brief gap.
        """
        keys = self._exchange_position_keys(rows)
        for trade in self.active_trades.values():
            if trade.status == "FILLED" and (trade.real_enabled or trade.exchange_adopted):
                pair = normalize_symbol(trade.pair)
                direction = str(trade.direction or "").upper()
                if pair and direction in {"LONG", "SHORT"}:
                    keys.add((pair, direction))
        return len(keys)

    @staticmethod
    def _exchange_order_fields(order: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize Binance REST snapshot or ORDER_TRADE_UPDATE order fields."""
        if not isinstance(order, dict):
            return None
        symbol = normalize_symbol(str(order.get("symbol") or order.get("s") or ""))
        side = str(order.get("side") or order.get("S") or "").upper()
        direction = "LONG" if side == "BUY" else "SHORT" if side == "SELL" else None
        if not symbol or direction is None:
            return None
        try:
            price = Decimal(str(order.get("price") or order.get("p") or "0"))
            original = Decimal(str(order.get("origQty") or order.get("q") or "0"))
            executed = Decimal(str(order.get("executedQty") or order.get("z") or "0"))
        except (InvalidOperation, ValueError, TypeError):
            return None
        order_id = order.get("orderId", order.get("i"))
        client_id = str(order.get("clientOrderId") or order.get("origClientOrderId") or order.get("c") or "")
        status = str(order.get("status") or order.get("X") or "NEW").upper()
        return {
            "symbol": symbol, "direction": direction, "side": side,
            "price": price, "original_qty": original, "executed_qty": executed,
            "remaining_qty": max(Decimal("0"), original - executed),
            "order_id": order_id, "client_id": client_id, "status": status,
        }

    def _remove_exchange_order_cache(self, trade: Trade) -> None:
        """Remove a terminal entry order from the realtime open-order projection."""
        for key, order in list(self.exchange_open_orders.items()):
            if not isinstance(order, dict):
                continue
            order_id = order.get("orderId", order.get("i"))
            client_id = str(order.get("clientOrderId") or order.get("c") or "")
            same_id = (
                (trade.entry_client_order_id and client_id == trade.entry_client_order_id)
                or (trade.entry_order_id is not None and str(order_id) == str(trade.entry_order_id))
            )
            if same_id:
                self.exchange_open_orders.pop(key, None)

    async def _ensure_signal_dedupe_loaded(self) -> None:
        """Import durable consumed M15 signal keys into the local SQLite uniqueness ledger.

        The SQLite UNIQUE primary key is the cross-process mutex: two engine
        workers sharing the Render filesystem cannot both claim one signal,
        even if Binance has already filled the first order and would allow the
        same newClientOrderId to be reused.
        """
        if self._signal_dedupe_loaded:
            return
        async with self._signal_dedupe_lock:
            if self._signal_dedupe_loaded:
                return
            self._signal_dedupe_db_path.parent.mkdir(parents=True, exist_ok=True)
            raw = await self._remote_or_local(SIGNAL_DEDUPE_PATH)
            imported: list[str] = []
            if raw:
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    values = payload.get("keys", []) if isinstance(payload, dict) else []
                    imported = [str(x) for x in values if isinstance(x, str) and x]
                except Exception:
                    log.warning("[SCAN/DEDUP] persisted signal ledger invalid; SQLite/local ledger retained.")
            db = sqlite3.connect(str(self._signal_dedupe_db_path), timeout=30)
            try:
                db.execute("PRAGMA busy_timeout=30000")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS consumed_signals ("
                    "signal_key TEXT PRIMARY KEY, claimed_at TEXT NOT NULL)"
                )
                db.execute("BEGIN IMMEDIATE")
                db.executemany(
                    "INSERT OR IGNORE INTO consumed_signals(signal_key, claimed_at) VALUES (?, ?)",
                    [(key, iso_utc()) for key in imported],
                )
                db.commit()
            finally:
                db.close()
            self._signal_dedupe_loaded = True
            log.info("[SCAN/DEDUP] durable signal ledger loaded | imported=%s", len(imported))

    async def _claim_m15_signal(self, signal_key: str) -> bool:
        """Atomically reserve a pair/candle signal before any Binance order POST."""
        await self._ensure_signal_dedupe_loaded()
        async with self._signal_dedupe_lock:
            db = sqlite3.connect(str(self._signal_dedupe_db_path), timeout=30)
            try:
                db.execute("PRAGMA busy_timeout=30000")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS consumed_signals ("
                    "signal_key TEXT PRIMARY KEY, claimed_at TEXT NOT NULL)"
                )
                db.execute("BEGIN IMMEDIATE")
                cur = db.execute(
                    "INSERT OR IGNORE INTO consumed_signals(signal_key, claimed_at) VALUES (?, ?)",
                    (signal_key, iso_utc()),
                )
                if cur.rowcount != 1:
                    db.rollback()
                    return False
                rows = db.execute(
                    "SELECT signal_key FROM consumed_signals ORDER BY claimed_at DESC LIMIT 10000"
                ).fetchall()
                keys = [row[0] for row in rows]
                payload = {
                    "updated_at": iso_utc(),
                    "keys": keys,
                    "count": len(keys),
                    "policy": "one_entry_per_symbol_per_m15_signal_candle",
                }
                # Persist while holding the SQLite write transaction. Another
                # process cannot claim/overwrite a newer key until this snapshot
                # is safely written to the local fallback and GitHub attempt ends.
                await self._persist_bytes(
                    SIGNAL_DEDUPE_PATH,
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    "volumatic: reserve unique M15 signal candle",
                )
                db.commit()
                return True
            except BaseException:
                try:
                    db.rollback()
                except Exception:
                    pass
                raise
            finally:
                db.close()

    async def _handle_signal(self, signal: dict[str, Any], expiry_ms: int) -> str:
        pair = normalize_symbol(signal["symbol"])
        direction = str(signal["direction"]).upper()
        if direction not in {"LONG", "SHORT"}:
            raise ValueError(f"Arah sinyal tidak valid: {direction}")
        if str(signal.get("signal_mode") or "").upper() != "CONFIRMED_M15_NEXT_OPEN":
            raise ValueError("Signal ditolak: hanya sinyal confirmed M15 next-open yang diterima.")
        async with self._trade_lock:
            signal_close_ms = int(signal.get("signal_close_time_ms") or 0)
            entry_open_ms = int(signal.get("entry_candle_open_time_ms") or 0)
            entry_close_ms = int(signal.get("entry_candle_close_time_ms") or 0)
            if signal_close_ms != entry_open_ms or entry_close_ms != entry_open_ms + 900_000 or int(expiry_ms) != entry_close_ms:
                raise ValueError("Urutan candle tidak konsisten: sinyal M15 harus masuk pada open M15 berikutnya.")
            now_ms = int(time.time() * 1000)
            if not (entry_open_ms <= now_ms < entry_close_ms):
                await self._record_event("M15_SIGNAL_EXPIRED_BEFORE_ORDER", None, pair=pair, direction=direction)
                return "EXPIRED"

            # Backtest ignores any further signal while a trade/order on the pair is active.
            existing = next((t for t in self.active_trades.values()
                             if t.pair == pair and t.status in {"PENDING", "FILLED"}), None)
            if existing is not None:
                await self._record_event("SIGNAL_IGNORED_ACTIVE_TRADE", existing,
                                         signal_direction=direction, signal=signal.get("signal"),
                                         reason="Backtest model ignores signals until the active trade reaches SL/TP.")
                return "DUPLICATE"
            slot_projection = self._active_slot_projection()
            pair_slots = {k: v for k, v in slot_projection.items() if k[0] == pair}
            if pair_slots:
                await self._record_event("SIGNAL_BLOCKED_EXCHANGE_POSITION", None, pair=pair, direction=direction)
                return "EXCHANGE_SLOT_EXISTS"
            pair_open_orders = any(
                isinstance(order, dict)
                and normalize_symbol(str(order.get("symbol") or order.get("s") or "")) == pair
                and str(order.get("status") or order.get("X") or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}
                for order in self.exchange_open_orders.values()
            )
            if pair_open_orders:
                await self._record_event("SIGNAL_BLOCKED_EXISTING_EXCHANGE_ORDER", None, pair=pair, direction=direction)
                return "EXCHANGE_SLOT_EXISTS"
            # Do not reject a valid signal just because all position slots are
            # currently occupied. Pending setups are local price watches and do
            # not reserve capacity. The live position limit is checked again at
            # the actual PAPER fill / immediately before the REAL MARKET entry.

            filter_length = volumatic.normalize_ema_filter_length(signal.get("ema_filter_length", self.ema_filter_length))
            def positive_decimal(raw: Any) -> Decimal | None:
                if raw in (None, ""):
                    return None
                try:
                    value = Decimal(str(raw))
                    return value if value.is_finite() and value > 0 else None
                except (InvalidOperation, ValueError, TypeError):
                    return None
            filter_value = positive_decimal(signal.get("ema_filter_value"))
            filter_slow_value = positive_decimal(signal.get("ema_filter_slow_value"))
            filter_passed = bool(signal.get("ema_filter_passed", False))
            filter_ready = bool(signal.get("ema_filter_ready", filter_length is None))
            needs_slow = isinstance(filter_length, tuple)
            if filter_length is not None and (not filter_ready or filter_value is None or (needs_slow and filter_slow_value is None) or not filter_passed):
                reason = "H4_EMA_NOT_READY" if not filter_ready or filter_value is None or (needs_slow and filter_slow_value is None) else "H4_EMA_DIRECTION_NOT_ALIGNED"
                await self._record_event("SIGNAL_REJECTED_BY_H4_EMA", None, pair=pair, direction=direction,
                                         ema_filter_length=list(filter_length) if isinstance(filter_length, tuple) else filter_length,
                                         ema_filter_value=decimal_to_str(filter_value),
                                         ema_filter_slow_value=decimal_to_str(filter_slow_value), reason=reason)
                await self.reply(
                    f"⛔ SINYAL {direction} DIBLOKIR H4 EMA • {pair}\n"
                    f"Filter: {ema_filter_values_label(filter_length, filter_value, filter_slow_value)}\n"
                    f"Alasan: {reason}. Tidak ada order yang dibuat."
                )
                return "EMA_BLOCKED"

            if filter_length is not None and not signal.get("btc_ema_filter_passed"):
                reason = str(signal.get("btc_ema_filter_reason") or "BTC_H4_DATA_UNAVAILABLE")
                await self._record_event("SIGNAL_REJECTED_BY_BTC_EMA", None, pair=pair, direction=direction,
                                         reason=reason)
                return "BTC_EMA_BLOCKED"

            # H1 EMA entry gate: same /EMA periods and direction rule as H4.
            h1_fast_value = positive_decimal(signal.get("h1_ema_filter_value"))
            h1_slow_value = positive_decimal(signal.get("h1_ema_filter_slow_value"))
            h1_filter_enabled_for_signal = bool(signal.get("h1_enabled_at_scan", self.h1_enabled)) and self.h1_enabled
            if h1_filter_enabled_for_signal and filter_length is not None:
                if not signal.get("h1_ema_checked"):
                    h1_reason = "H1_EMA_NOT_EVALUATED"
                elif not signal.get("h1_ema_filter_ready") or h1_fast_value is None or (needs_slow and h1_slow_value is None):
                    h1_reason = str(signal.get("h1_ema_filter_reason") or "H1_EMA_NOT_READY")
                elif not signal.get("h1_ema_filter_passed"):
                    h1_reason = str(signal.get("h1_ema_filter_reason") or "H1_EMA_DIRECTION_NOT_ALIGNED")
                else:
                    h1_reason = "OK"
                if h1_reason != "OK":
                    await self._record_event(
                        "SIGNAL_REJECTED_BY_H1_EMA", None, pair=pair, direction=direction,
                        ema_filter_length=list(filter_length) if isinstance(filter_length, tuple) else filter_length,
                        h1_ema_filter_value=decimal_to_str(h1_fast_value),
                        h1_ema_filter_slow_value=decimal_to_str(h1_slow_value),
                        h1_ema_open_time_ms=signal.get("h1_ema_open_time_ms"),
                        h1_ema_reference_close=signal.get("h1_ema_reference_close"),
                        reason=h1_reason,
                    )
                    await self.reply(
                        f"⛔ SINYAL {direction} DIBLOKIR H1 EMA • {pair}\n"
                        f"Filter: {ema_filter_values_label(filter_length, h1_fast_value, h1_slow_value)}\n"
                        f"Alasan: {h1_reason}. Tidak ada order yang dibuat."
                    )
                    return "H1_EMA_BLOCKED"

            meta = self.symbols.get(pair)
            if meta is None:
                raise ValueError(f"Metadata Binance untuk {pair} tidak ditemukan.")
            entry_raw = positive_decimal(signal.get("entry_price") or signal.get("limit_price"))
            stop_raw = positive_decimal(signal.get("stop_loss") or signal.get("reference_sl"))
            if entry_raw is None or stop_raw is None:
                raise ValueError("Harga next M15 open atau Supertrend SL tidak valid.")
            entry = quantized_price(entry_raw, meta.tick_size) if direction == "LONG" else quantized_price_ceiling(entry_raw, meta.tick_size)
            stop = quantized_price(stop_raw, meta.tick_size) if direction == "LONG" else quantized_price_ceiling(stop_raw, meta.tick_size)
            risk = (entry - stop) if direction == "LONG" else (stop - entry)
            if risk <= 0:
                await self._record_event("SIGNAL_REJECTED_INVALID_SUPERTREND_SL", None, pair=pair,
                                         direction=direction, entry=decimal_to_str(entry), stop=decimal_to_str(stop))
                return "INVALID_SL"
            # RR settings are snapshotted in the signal/trade. Later command
            # changes apply only to future signals and never rewrite active targets.
            try:
                signal_rr_min = Decimal(str(signal.get("rr_min", self.rr_min)))
                signal_rr_max = Decimal(str(signal.get("rr_max", self.rr_max)))
                normalized_rr_min, normalized_rr_max = volumatic.normalize_rr_range(
                    signal_rr_min, signal_rr_max
                )
                signal_rr_min = Decimal(str(normalized_rr_min))
                signal_rr_max = Decimal(str(normalized_rr_max))
            except (InvalidOperation, TypeError, ValueError) as exc:
                await self._record_event(
                    "SIGNAL_REJECTED_INVALID_RR_CONFIG", None, pair=pair, direction=direction,
                    rr_min=str(signal.get("rr_min")), rr_max=str(signal.get("rr_max")), reason=str(exc),
                )
                return "RR_CONFIG_INVALID"
            is_mirrored = bool(signal.get("mirror"))
            if is_mirrored:
                # Strategy v2.4.0 has already swapped the absolute M15 ST/TP
                # levels. Tick rounding is direction-aware; levels are not
                # recalculated from the actual market fill.
                target_raw = positive_decimal(signal.get("take_profit"))
                if target_raw is None:
                    raise ValueError("Target mirror (SL asal) tidak valid.")
                target = (
                    quantized_price_ceiling(target_raw, meta.tick_size)
                    if direction == "LONG" else quantized_price(target_raw, meta.tick_size)
                )
                if (direction == "LONG" and not target > entry) or (direction == "SHORT" and not target < entry):
                    raise ValueError("Target mirror sudah terlewati atau tidak berada di sisi reward.")
                target_source = str(signal.get("take_profit_source") or "MIRROR_ORIGINAL_M15_SUPERTREND_SL").upper()
                liquidity_pool_price = None
                target_rr = directional_reward_r(direction, entry, target, risk) or Decimal("0")
            else:
                base_target_raw = entry + (
                    signal_rr_min * risk if direction == "LONG" else -signal_rr_min * risk
                )
                base_target = (
                    quantized_price_ceiling(base_target_raw, meta.tick_size)
                    if direction == "LONG" else quantized_price(base_target_raw, meta.tick_size)
                )
                target_source = str(signal.get("take_profit_source") or "RR_MIN_BASE").upper()
                liquidity_pool_raw = positive_decimal(
                    signal.get("liquidity_pool_price") or signal.get("take_profit")
                )
                target = base_target
                liquidity_pool_price = None
                if target_source == "VOLUME_LIQUIDITY" and liquidity_pool_raw is not None:
                    candidate_target = (
                        quantized_price(liquidity_pool_raw, meta.tick_size)
                        if direction == "LONG" else quantized_price_ceiling(liquidity_pool_raw, meta.tick_size)
                    )
                    candidate_rr = directional_reward_r(direction, entry, candidate_target, risk)
                    if (
                        is_valid_liquidity_reward_r(candidate_rr, signal_rr_min, signal_rr_max)
                        and (candidate_target > entry if direction == "LONG" else candidate_target < entry)
                    ):
                        target = candidate_target
                        liquidity_pool_price = candidate_target
                    else:
                        target_source = "RR_MIN_BASE"
                else:
                    target_source = "RR_MIN_BASE"
                target_rr = directional_reward_r(direction, entry, target, risk) or signal_rr_min
            if target <= 0:
                raise ValueError("Target TP tidak valid setelah tick-size rounding.")
            signal_close_price = positive_decimal(signal.get("signal_close_price") or signal.get("close_price")) or entry
            bubble_price = positive_decimal(signal.get("bubble_price")) or signal_close_price
            signal_close = datetime.fromtimestamp(signal_close_ms / 1000, tz=timezone.utc)
            bubble_time_ms = int(signal.get("bubble_visual_time_ms") or signal.get("signal_open_time_ms") or signal_close_ms)
            bubble_time = datetime.fromtimestamp(bubble_time_ms / 1000, tz=timezone.utc)
            trade_created_at = now_utc()
            # Signal-trace lifetime starts when the BLUE/RED bubble forms, not
            # when the scanner later creates its local entry watch.
            entry_order_created_at = trade_created_at
            entry_window_closes_at = datetime.fromtimestamp(entry_close_ms / 1000, tz=timezone.utc)
            expiry_dt = bubble_time + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS)
            if trade_created_at >= expiry_dt:
                await self._record_event(
                    "M15_SIGNAL_TRACE_EXPIRED_BEFORE_WATCH", None, pair=pair, direction=direction,
                    bubble_time_ms=bubble_time_ms, expiry_ms=int(expiry_dt.timestamp() * 1000),
                )
                return "EXPIRED"
            atr_value = positive_decimal(signal.get("signal_atr"))
            trade = Trade(
                trade_id=generate_trade_id(pair), session_id=self.session_id, pair=pair,
                direction=direction, timeframe="M15", trend_length=volumatic.normalize_trend_length(signal.get("trend_length", self.trend_length)),
                signal=str(signal.get("signal") or ("BLUE" if direction == "LONG" else "RED")),
                signal_time=signal_close, bubble_time=bubble_time, bubble_price=bubble_price, signal_atr=atr_value,
                reference_sl=stop, stop_loss=stop, take_profit=target,
                rr_target=(target_rr if is_mirrored else signal_rr_min),
                rr_min=signal_rr_min, rr_max=signal_rr_max,
                take_profit_source=target_source, take_profit_rr=target_rr,
                liquidity_pool_price=liquidity_pool_price,
                mirror_trade=is_mirrored,
                signal_direction=str(signal.get("signal_direction") or ("SHORT" if direction == "LONG" else "LONG")).upper(),
                mirror_stop_source=(str(signal.get("mirror_stop_source") or "") or None),
                supertrend_atr_length=volumatic.normalize_supertrend_atr_length(
                    signal.get("supertrend_atr_length", self.supertrend_atr_length)
                ),
                supertrend_factor=volumatic.normalize_supertrend_factor(
                    signal.get("supertrend_factor", self.supertrend_factor)
                ),
                entry=entry, expires_at=expiry_dt, signal_close_price=signal_close_price,
                created_at=trade_created_at, entry_order_created_at=entry_order_created_at,
                entry_window_closes_at=entry_window_closes_at,
                ema_filter_length=filter_length, ema_filter_value=filter_value,
                ema_filter_slow_value=filter_slow_value,
                ema_filter_passed=(filter_passed if filter_length is not None else None),
                ema_exit_fast_length=9, ema_exit_slow_length=21,
                ema_exit_config_source="V2_4_H1_EMA9_21",
                ema_exit_state="UNINITIALIZED",
                tp_follow_st=False,
                margin_usdt=self.margin_usdt, leverage=self.leverage,
                min_margin_mode=self.min_margin_enabled,
                target_notional=self.margin_usdt * Decimal(self.leverage),
            )
            # A signal candle is consumable only once per symbol, regardless of
            # direction. Binance clientOrderId uniqueness ends when an order is
            # terminal, so it cannot by itself stop a second order 10-15 seconds
            # later after the first LIMIT has already filled.
            signal_dedupe_key = f"{pair}|M15|{entry_open_ms}"
            if not await self._claim_m15_signal(signal_dedupe_key):
                await self._record_event(
                    "M15_SIGNAL_DUPLICATE_CANDLE_BLOCKED", None,
                    pair=pair, direction=direction,
                    signal_key=signal_dedupe_key,
                    signal_close_time_ms=signal_close_ms,
                    entry_candle_open_time_ms=entry_open_ms,
                    reason="Satu simbol hanya boleh membuat satu entry pada candle sinyal M15 yang sama.",
                )
                log.warning("[SCAN/DEDUP] %s duplicate signal candle blocked | key=%s", pair, signal_dedupe_key)
                return "DUPLICATE_SIGNAL_CANDLE"

            if self.real_mode:
                if not REAL_EXECUTION_ENABLED:
                    raise RuntimeError("REAL_EXECUTION_ENABLED=0; eksekusi LIVE dikunci oleh environment.")
                if not self.real.configured:
                    raise RuntimeError("BINANCE_API_KEY / BINANCE_API_SECRET belum lengkap.")
            sizing_filters = {
                "step_size": meta.step_size, "min_qty": meta.min_qty,
                "max_qty": meta.max_qty, "min_notional": meta.min_notional,
                "max_notional": meta.max_notional, "min_price": meta.min_price,
                "max_price": meta.max_price,
            }
            if trade.min_margin_mode:
                quantity, notional, minimum_margin, reason = compute_minimum_order(
                    trade.entry, trade.leverage, sizing_filters
                )
                if quantity is None or notional is None or minimum_margin is None:
                    raise RuntimeError(f"Minimum margin {pair} tidak valid: {reason}")
                trade.quantity, trade.target_notional, trade.actual_notional = quantity, notional, notional
                trade.margin_usdt = minimum_margin
            elif self.real_mode:
                quantity, reason = compute_quantity(trade.entry, trade.margin_usdt, trade.leverage, sizing_filters)
                if quantity is None:
                    raise RuntimeError(
                        f"Ukuran order REAL ditolak: {reason}. Fixed margin harus tetap dalam "
                        f"rentang {REAL_NOTIONAL_MIN_RATIO * 100:.0f}–{REAL_NOTIONAL_MAX_RATIO * 100:.0f}% dari target; "
                        "jika LOT_SIZE Binance tidak memungkinkan, order tidak dipaksakan lebih besar."
                    )
                trade.quantity = quantity
                trade.actual_notional = quantity * trade.entry
            else:
                trade.quantity = (trade.target_notional or (trade.margin_usdt * trade.leverage)) / trade.entry
                trade.actual_notional = trade.quantity * trade.entry
            # REAL: LIMIT dikirim setelah pesan sinyal, atau saat level tersentuh.
            trade.real_enabled = False
            trade.real_intent = bool(self.real_mode)
            trade.real_state = "REAL_WAITING_TRIGGER" if trade.real_intent else "PAPER_PENDING"
            # Hold the trigger until the signal message has been sent.
            trade.entry_inflight = True
            self.active_trades[trade.trade_id] = trade
            try:
                await self._record_event(
                    "M15_ENTRY_PENDING_CREATED", trade,
                    order_type="LIMIT_GTC" if trade.real_intent else "PAPER_TOUCH",
                    signal_mode="CONFIRMED_M15_NEXT_OPEN",
                    entry=decimal_to_str(trade.entry), stop_loss=decimal_to_str(trade.stop_loss),
                    take_profit=decimal_to_str(trade.take_profit),
                    rr_target=f"1:{decimal_to_str(trade.take_profit_rr)}",
                    rr_min=decimal_to_str(trade.rr_min), rr_max=decimal_to_str(trade.rr_max),
                    take_profit_source=trade.take_profit_source,
                    liquidity_pool_price=decimal_to_str(trade.liquidity_pool_price),
                    signal_close_time_ms=signal_close_ms, entry_candle_open_time_ms=entry_open_ms,
                    expires_at=iso_utc(trade.expires_at), expiry_seconds=ENTRY_ORDER_TTL_SECONDS,
                    real=trade.real_intent, quantity=decimal_to_str(trade.quantity),
                    margin_usdt=decimal_to_str(trade.margin_usdt),
                    leverage=trade.leverage, min_margin_mode=trade.min_margin_mode,
                )
                await self._save_active_state()
                await self.ws.add_symbol(pair)
                await self.reply(
                    f"{'🟢' if direction == 'LONG' else '🔴'} VOLUMATIC {direction} • {pair}\n\n"
                    f"Signal TF: M15 • EMA Trend TF: H4 • Volumatic Length: {trade.trend_length}\n"
                    f"Signal: {trade.signal} confirmed M15 bubble\n"
                    f"H4 EMA: {ema_filter_values_label(trade.ema_filter_length, trade.ema_filter_value, trade.ema_filter_slow_value)}\n"
                    f"H1 EMA: {ema_filter_values_label(trade.ema_filter_length, h1_fast_value, h1_slow_value)}\n"
                    f"Entry level (next M15 OPEN): {fmt_price(trade.entry)}\n"
                    f"Eksekusi: {'LIMIT GTC di level entry' if trade.real_intent else 'PAPER saat harga menyentuh level'}\n"
                    + (f"MIRROR: {trade.signal_direction} → {trade.direction}\n" if trade.mirror_trade else f"MODE: NORMAL • {trade.direction}\n") +
                    f"SL fixed: {fmt_price(trade.stop_loss)} • TP fixed: {fmt_price(trade.take_profit)}\n"
                    f"Effective RR from reference entry: 1:{fmt_num(trade.take_profit_rr, 3)}\n"
                    f"Forced exit: {'inverse H1 EMA9/21 cross' if self.h1_exit_enabled else 'H1 EMA exit OFF'} · no ST trailing · no M15 opposite-bubble force close\n"
                    f"Auto-expire: 1 jam sejak bubble M15 terbentuk ({format_wib(trade.expires_at)})\n"
                    f"Margin target: {trade.margin_usdt} USDT • Leverage: {trade.leverage}x\n"
                    + (
                        f"Estimasi margin qty: {fmt_num((trade.actual_notional or Decimal('0')) / Decimal(trade.leverage), 5)} USDT "
                        f"({'guard ±5% REAL' if trade.real_intent else 'PAPER exact'})\n"
                        if not trade.min_margin_mode and trade.actual_notional is not None else ""
                    )
                    + f"Sizing: {'MINIMUM AUTO' if trade.min_margin_mode else 'FIXED TARGET'} • Qty (estimasi): {format_qty(trade.quantity or Decimal('0'))}\n"
                    f"Mode: {'REAL' if trade.real_intent else 'PAPER'}"
                )
            finally:
                trade.entry_inflight = False
            paper_entry_blocked = False
            observed = self._current_price(pair)
            if observed is not None and trade.mirror_trade:
                mirror_stop = trade.stop_loss or trade.reference_sl
                mirror_target = trade.take_profit
                already_invalid = (
                    mirror_stop is None or mirror_target is None
                    or (direction == "LONG" and (observed <= mirror_stop or observed >= mirror_target))
                    or (direction == "SHORT" and (observed >= mirror_stop or observed <= mirror_target))
                )
                if already_invalid:
                    await self._cancel_pending_trade(trade, "MIRROR_LEVEL_CROSSED_BEFORE_ENTRY")
                    await self._record_event(
                        "MIRROR_PENDING_CANCELED_LEVEL_CROSSED", None,
                        pair=pair, direction=direction, live_price=decimal_to_str(observed),
                        entry=decimal_to_str(trade.entry), stop_loss=decimal_to_str(mirror_stop),
                        take_profit=decimal_to_str(mirror_target), source="SIGNAL_CREATION_CHECK",
                    )
                    return "MIRROR_INVALIDATED"
            if observed is not None and trade.mirror_trade and MIRROR_ENTRY_AT_LEVEL:
                if observed == trade.entry:
                    marketable_now = True
                else:
                    marketable_now = False
                    trade.entry_cross_from = "ABOVE" if observed > trade.entry else "BELOW"
            else:
                marketable_now = observed is not None and (observed <= trade.entry if direction == "LONG" else observed >= trade.entry)
            if trade.real_intent and observed is not None:
                if observed >= trade.entry if direction == "LONG" else observed <= trade.entry:
                    marketable_now = True
            if marketable_now:
                if trade.real_intent:
                    self._schedule_market_entry(trade, observed, "SIGNAL_TIME_TOUCH")
                else:
                    paper_entry_blocked = not await self._fill_paper_entry_if_capacity(
                        trade, observed, "PAPER_MARKETABLE_AT_SUBMIT"
                    )
            if paper_entry_blocked:
                return "MAX_BLOCKED"
            return "ORDER_CREATED" if trade.status == "PENDING" else "ORDER_FILLED"

    # --------------- NEXT-M15-OPEN MARKET/PAPER ENTRY ----------------------------
    @staticmethod
    def _safe_decimal(raw: Any) -> Decimal:
        try:
            value = Decimal(str(raw if raw not in (None, "") else "0"))
            return value if value.is_finite() else Decimal("0")
        except (InvalidOperation, ValueError, TypeError):
            return Decimal("0")

    @staticmethod
    def _definitive_reject(exc: Exception) -> bool:
        """A 4xx Binance answer (not rate limit) means the request was refused, not executed."""
        return (
            isinstance(exc, BinanceAPIError) and not isinstance(exc, BinanceRateLimitError)
            and exc.status_code is not None and 400 <= exc.status_code < 500
        )

    def _usdt_margin_snapshot(self, account: dict[str, Any]) -> tuple[Decimal | None, Decimal | None]:
        available = wallet = None
        for row in account.get("assets") or []:
            if isinstance(row, dict) and str(row.get("asset") or "").upper() == "USDT":
                if row.get("availableBalance") not in (None, ""):
                    available = self._safe_decimal(row.get("availableBalance"))
                if row.get("walletBalance") not in (None, ""):
                    wallet = self._safe_decimal(row.get("walletBalance"))
                break
        if available is None and account.get("availableBalance") not in (None, ""):
            available = self._safe_decimal(account.get("availableBalance"))
        if wallet is None and account.get("totalWalletBalance") not in (None, ""):
            wallet = self._safe_decimal(account.get("totalWalletBalance"))
        return available, wallet

    async def _ensure_leverage(self, pair: str, leverage: int) -> Decimal | None:
        cached = self._leverage_cache.get(pair)
        if cached and cached[0] == leverage and time.monotonic() - cached[2] < LEVERAGE_CACHE_SECONDS:
            return cached[1]
        response = await self.real.set_leverage(pair, leverage)
        max_notional = parse_max_notional(response)
        self._leverage_cache[pair] = (leverage, max_notional, time.monotonic())
        return max_notional

    def _schedule_market_entry(self, trade: Trade, price: Decimal, source: str) -> None:
        """Claim the one-shot trigger before any await, then run it off the WS loop.

        entry_inflight is the single-flight guard: later ticks, the signal-time
        check and every other caller see it set and return, so one setup can
        never start a second MARKET execution.
        """
        if (
            not self._running or trade.pair in self._fc_flush_pairs or not self.scan_enabled or self._real_route_waiting_user or trade.status != "PENDING" or not trade.real_intent
            or trade.pending_cancel_reason == "SCANNER_OFF"
            or trade.real_enabled or trade.entry_inflight
        ):
            return
        if time.monotonic() < self._entry_retry_after.get(trade.trade_id, 0.0):
            return
        if self._binance_cooldown_remaining() > 0:
            return
        trade.entry_inflight = True
        trade.entry_triggered_at = now_utc()
        trade.entry_trigger_price = price
        task = asyncio.create_task(
            self._execute_market_entry(trade, price, source), name=f"market-entry-{trade.pair}"
        )
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    async def _execute_market_entry(self, trade: Trade, trigger_price: Decimal, source: str) -> None:
        try:
            async with self._entry_exec_lock:
                await self._run_market_entry(trade, trigger_price, source)
        except asyncio.CancelledError:
            raise
        except MarketEntryRejected as rejection:
            await self._abort_market_entry(trade, rejection)
        except BinanceRateLimitError as exc:
            self._was_in_binance_cooldown = True
            await self._notify_binance_cooldown(exc, source="MARKET ENTRY", symbol=trade.pair)
            log.info("[ENTRY] %s ditahan rate governor; setup tetap pending dan dicoba lagi setelah cooldown.", trade.pair)
        except Exception as exc:
            if trade.real_enabled:
                # An exchange order may already exist: never abort, never re-POST.
                if trade.status == "PENDING":
                    trade.real_submit_ambiguous = True
                    trade.real_state = "REAL_SUBMIT_UNKNOWN"
                    trade.real_error = str(exc)[:500]
                log.exception("[ENTRY] %s penanganan setelah kirim gagal; direkonsiliasi dari Binance: %s", trade.pair, exc)
            else:
                attempts = self._entry_attempts.get(trade.trade_id, 0) + 1
                self._entry_attempts[trade.trade_id] = attempts
                if attempts >= MARKET_ENTRY_MAX_PRESEND_ATTEMPTS:
                    await self._abort_market_entry(
                        trade, MarketEntryRejected("ENTRY_PRESEND_FAILED", f"Preflight gagal {attempts}x: {str(exc)[:300]}")
                    )
                else:
                    self._entry_retry_after[trade.trade_id] = time.monotonic() + 5.0 * attempts
                    log.warning("[ENTRY] %s preflight gagal (%s/%s); coba lagi: %s", trade.pair, attempts, MARKET_ENTRY_MAX_PRESEND_ATTEMPTS, exc)
        finally:
            trade.entry_inflight = False
            if (not self.scan_enabled or trade.pending_cancel_reason == "SCANNER_OFF") and trade.status == "PENDING":
                try:
                    await self._cancel_pending_trade(trade, "SCANNER_OFF")
                except Exception as exc:
                    log.warning("[SCAN OFF] deferred pending cleanup %s belum terkonfirmasi: %s", trade.pair, exc)

    @staticmethod
    def _is_resting_limit(trade: Trade) -> bool:
        return bool(
            trade.status == "PENDING" and trade.real_enabled
            and not trade.entry_order_terminal and not trade.exchange_adopted
        )

    async def _cancel_resting_limit(self, trade: Trade, reason: str) -> None:
        if not self._is_resting_limit(trade) or trade.entry_inflight:
            return
        try:
            await self._cancel_pending_trade(trade, reason)
        except Exception as exc:
            trade.real_state = "REAL_CANCEL_UNKNOWN"  # diulang oleh rekonsiliasi
            log.warning("[LIMIT] cancel %s belum terkonfirmasi: %s", trade.pair, exc)

    async def _abort_market_entry(self, trade: Trade, rejection: MarketEntryRejected) -> None:
        if trade.status != "PENDING":
            return
        trade.real_enabled = False
        trade.real_submit_ambiguous = False
        trade.real_state = "REAL_ENTRY_REJECTED"
        trade.real_error = rejection.detail[:500]
        await self._finalize_trade(trade, rejection.result, None, rejection.reason)
        log.info("[ENTRY] %s %s dibatalkan: %s | %s", trade.pair, trade.direction, rejection.reason, rejection.detail)
        if rejection.notify:
            await self.reply(
                f"⛔ ENTRY {trade.direction} DIBATALKAN • {trade.pair}\n"
                f"Alasan: {rejection.reason}\n{rejection.detail[:300]}\nTidak ada order yang terbuka."
            )

    @staticmethod
    def _revert_unsent_entry(trade: Trade) -> None:
        """The POST provably did not execute: return to the local waiting state."""
        trade.real_enabled = False
        trade.real_state = "REAL_WAITING_TRIGGER"
        trade.entry_order_status = "UNKNOWN"
        trade.entry_order_id = None

    async def _run_market_entry(self, trade: Trade, trigger_price: Decimal, source: str) -> None:
        if trade.status != "PENDING" or trade.real_enabled:
            return
        if trade.pending_cancel_reason == "SCANNER_OFF":
            raise MarketEntryRejected(
                "SCANNER_OFF_BEFORE_ENTRY", "Setup dibuat sebelum scanner OFF; MARKET entry dibatalkan.",
                result="CANCELED", notify=False,
            )
        if not self.scan_enabled:
            raise MarketEntryRejected(
                "SCANNER_OFF_BEFORE_ENTRY", "Scanner sudah OFF; MARKET entry baru tidak dikirim.",
                result="CANCELED", notify=False,
            )
        if trade.pair in self.banned_symbols:
            raise MarketEntryRejected(
                "PERMANENT_SYMBOL_BAN",
                f"{trade.pair} masuk daftar banned permanen; MARKET entry tidak dikirim.",
                result="CANCELED", notify=False,
            )
        direction = trade.direction
        if not self.real_mode:
            raise MarketEntryRejected("REAL_OFF_BEFORE_ENTRY", "REAL sedang OFF; entry baru tidak dikirim ke Binance.")
        if self._real_ip_permission_blocked_for_current_route():
            raise MarketEntryRejected(
                "BINANCE_IP_PERMISSION_BLOCKED",
                "Entry REAL ditahan: egress IP rute ini sebelumnya ditolak Binance (-2015). "
                "Whitelist IP lalu jalankan /real on untuk tes ulang.",
                notify=False,
            )
        if self._autostop_triggered:
            raise MarketEntryRejected("AUTOSTOP_BEFORE_ENTRY", "AUTOSTOP aktif; entry baru diblokir.")
        if now_utc() >= trade.expires_at:
            raise MarketEntryRejected("ENTRY_NEXT_M15_OPEN_WINDOW_EXPIRED", "Window entry pada candle M15 berikutnya sudah berakhir.", result="EXPIRED", notify=False)
        if not REAL_EXECUTION_ENABLED or not self.real.configured:
            raise MarketEntryRejected("REAL_UNAVAILABLE", "API Binance tidak tersedia/tidak dikonfigurasi.")
        if any(
            other is not trade and other.pair == trade.pair and other.status in {"PENDING", "FILLED"}
            and (other.real_enabled or other.exchange_adopted)
            for other in self.active_trades.values()
        ):
            raise MarketEntryRejected("DUPLICATE_ACTIVE_SLOT", f"{trade.pair} sudah punya order/posisi aktif.")
        for order in self.exchange_open_orders.values():
            if not isinstance(order, dict):
                continue
            if normalize_symbol(str(order.get("symbol") or order.get("s") or "")) != trade.pair:
                continue
            if str(order.get("status") or order.get("X") or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}:
                raise MarketEntryRejected("EXCHANGE_OPEN_ORDER_EXISTS", f"{trade.pair} masih punya open order Binance; entry diblokir.")
        stop = trade.reference_sl or trade.stop_loss
        if stop is None:
            raise MarketEntryRejected("NO_SL_REFERENCE", "Referensi SL Supertrend tidak tersedia.")

        # An ambiguous/non-terminal MARKET submission can already exist at Binance
        # even before a position row appears. Hold subsequent entries until it is
        # reconciled, without counting ordinary pending signal watches as slots.
        uncertain_entry = next((
            other for other in self.active_trades.values()
            if other is not trade and other.status == "PENDING" and other.real_intent and other.real_enabled
            and (other.real_submit_ambiguous or other.real_state in {"REAL_SUBMITTING", "REAL_SUBMIT_UNKNOWN"})
        ), None)
        if uncertain_entry is not None:
            raise MarketEntryRejected(
                "WAITING_UNCERTAIN_MARKET_ENTRY",
                f"Menunggu rekonsiliasi MARKET sebelumnya pada {uncertain_entry.pair}; entry baru ditahan demi mencegah posisi melebihi MAX.",
                notify=False,
            )

        # Read the live Binance position snapshot before any leverage/filter setup.
        # If MAX is already full, stop here without sending an entry or unnecessary
        # configuration requests. Pending watches themselves are never counted.
        try:
            account = await self.real.get_account_info()
        except BinanceRateLimitError:
            raise
        except BinanceAPIError as exc:
            if exc.code == -2015:
                await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                raise MarketEntryRejected(
                    "BINANCE_IP_PERMISSION_BLOCKED",
                    "Binance menolak egress IP/API permission (-2015); entry tidak dikirim.",
                    notify=False,
                ) from exc
            if self._definitive_reject(exc):
                raise MarketEntryRejected("PREFLIGHT_REJECTED", str(exc)[:400]) from exc
            raise

        account_positions = account.get("positions") or []
        for row in account_positions:
            if not isinstance(row, dict) or normalize_symbol(str(row.get("symbol") or "")) != trade.pair:
                continue
            if self._safe_decimal(row.get("positionAmt")) != 0:
                raise MarketEntryRejected(
                    "EXCHANGE_POSITION_EXISTS",
                    f"{trade.pair} masih punya posisi Binance; entry baru diblokir untuk mencegah order ganda.",
                )

        live_position_count = self._count_active_binance_positions(account_positions) + sum(
            1 for other in self.active_trades.values()
            if other is not trade and self._is_resting_limit(other)
        )
        if live_position_count >= self.max_active_trades:
            await self._record_event(
                "ENTRY_BLOCKED_MAX_ACTIVE_POSITIONS", trade,
                active_positions=live_position_count,
                max_active_positions=self.max_active_trades,
                trigger_source=source,
            )
            raise MarketEntryRejected(
                "MAX_ACTIVE_POSITIONS_REACHED",
                f"Kapasitas penuh: {live_position_count}/{self.max_active_trades} posisi aktif di Binance. Entry dibatalkan; pending setup tidak memakai slot.",
                notify=False,
            )

        try:
            filters = dict(await self.rest.get_symbol_filters(trade.pair))
            leverage_max_notional = await self._ensure_leverage(trade.pair, trade.leverage)
            dual = await self.real.ensure_position_mode()
        except BinanceRateLimitError:
            raise
        except BinanceAPIError as exc:
            if exc.code == -2015:
                await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                raise MarketEntryRejected(
                    "BINANCE_IP_PERMISSION_BLOCKED",
                    "Binance menolak egress IP/API permission (-2015); entry tidak dikirim.",
                    notify=False,
                ) from exc
            if self._definitive_reject(exc):
                raise MarketEntryRejected("PREFLIGHT_REJECTED", str(exc)[:400]) from exc
            raise

        available, _wallet = self._usdt_margin_snapshot(account)
        if available is None:
            raise MarketEntryRejected("BALANCE_UNAVAILABLE", "availableBalance tidak terbaca; entry tidak dikirim.")
        sizing_available = available
        if sizing_available <= 0:
            raise MarketEntryRejected("INSUFFICIENT_AVAILABLE_BALANCE", f"Available balance {fmt_num(available, 4)} USDT tidak cukup.")

        live = self._current_price(trade.pair) or trigger_price
        target_boundary = trade.take_profit
        if trade.mirror_trade and target_boundary is not None and (
            (direction == "LONG" and live >= target_boundary)
            or (direction == "SHORT" and live <= target_boundary)
        ):
            raise MarketEntryRejected(
                "MIRROR_TARGET_CROSSED_BEFORE_ENTRY",
                f"Harga {fmt_price(live)} sudah melewati TP mirror {fmt_price(target_boundary)}; setup dibatalkan.",
            )
        if (direction == "LONG" and live <= stop) or (direction == "SHORT" and live >= stop):
            raise MarketEntryRejected(
                "PRICE_BEYOND_SL_BEFORE_ENTRY",
                f"Harga {fmt_price(live)} sudah melewati SL {fmt_price(stop)}; setup dibatalkan.",
            )
        meta = self.symbols.get(trade.pair)
        tick = meta.tick_size if meta is not None else Decimal(str(filters.get("tick_size") or "0"))
        limit_price = (quantized_price if direction == "LONG" else quantized_price_ceiling)(trade.entry, tick)
        symbol_max = Decimal(str(filters.get("max_notional") or "0"))
        if leverage_max_notional is not None:
            filters["max_notional"] = min(symbol_max, leverage_max_notional) if symbol_max > 0 else leverage_max_notional
        if trade.min_margin_mode:
            quantity, notional, minimum_margin, reason = compute_minimum_order(
                limit_price, trade.leverage, filters, sizing_available, leverage_max_notional
            )
            if quantity is None or notional is None or minimum_margin is None:
                raise MarketEntryRejected("MIN_MARGIN_REJECTED", f"Minimum margin ditolak: {reason}")
            trade.margin_usdt, trade.target_notional = minimum_margin, notional
        else:
            quantity, reason = compute_quantity(limit_price, trade.margin_usdt, trade.leverage, filters, sizing_available)
            if quantity is None:
                raise MarketEntryRejected(
                    "SIZE_REJECTED",
                    f"Ukuran order ditolak: {reason}. Fixed margin dijaga pada rentang "
                    f"{REAL_NOTIONAL_MIN_RATIO * 100:.0f}–{REAL_NOTIONAL_MAX_RATIO * 100:.0f}% dari target; "
                    "order ditolak bila aturan LOT_SIZE memaksa margin terlalu jauh.",
                )
        # Last synchronous safety gate immediately before committing the
        # MARKET submission. /scan off and /banned update their gates before this
        # execution lock, so a preflight already in progress is stopped here.
        if not self.scan_enabled or trade.pending_cancel_reason == "SCANNER_OFF":
            raise MarketEntryRejected(
                "SCANNER_OFF_BEFORE_ENTRY", "Scanner dimatikan saat preflight; MARKET entry tidak dikirim.",
                result="CANCELED", notify=False,
            )
        if trade.pair in self.banned_symbols:
            raise MarketEntryRejected(
                "PERMANENT_SYMBOL_BAN",
                f"{trade.pair} dibanned saat preflight; MARKET entry tidak dikirim.",
                result="CANCELED", notify=False,
            )
        trade.position_side = ("LONG" if direction == "LONG" else "SHORT") if dual else "BOTH"
        identity = f"{trade.pair}|{direction}|M15|{int(trade.signal_time.timestamp() * 1000)}|MARKET"
        trade.entry_client_order_id = "VT" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:28]
        trade.quantity = quantity
        trade.actual_notional = quantity * limit_price
        # Synchronous commit point: from here on an exchange order may exist, so
        # the trade is REAL, matched by clientOrderId, and never POSTed again.
        trade.real_enabled = True
        trade.real_state = "REAL_SUBMITTING"
        trade.real_submit_ambiguous = False
        trade.real_error = None
        trade.entry_order_terminal = False
        trade.entry_order_status = "SUBMITTING"

        response: dict[str, Any] | None = None
        error: Exception | None = None
        try:
            response = await self.real.place_limit_entry(
                symbol=trade.pair, side=trade.entry_side, quantity=quantity, price=limit_price,
                position_side=trade.position_side, client_order_id=trade.entry_client_order_id,
            )
        except BinanceRateLimitError as exc:
            if getattr(exc, "internal", False) or exc.status_code in {418, 429}:
                self._revert_unsent_entry(trade)  # rejected by rate limit: nothing executed
                raise
            error = exc
        except Exception as exc:
            if isinstance(exc, BinanceAPIError) and exc.code == -2015:
                # A signed MARKET POST rejected with HTTP 401 was not accepted;
                # do not turn a definitive permission refusal into SUBMIT_UNKNOWN
                # by attempting a follow-up lookup on the same denied route.
                self._revert_unsent_entry(trade)
                await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                raise MarketEntryRejected(
                    "BINANCE_IP_PERMISSION_BLOCKED",
                    "Binance menolak egress IP/API permission (-2015); MARKET order tidak diterima.",
                    notify=False,
                ) from exc
            error = exc

        if error is not None:
            definitive = self._definitive_reject(error)
            try:
                response = await self.real.get_order(trade.pair, client_order_id=trade.entry_client_order_id)
            except BinanceAPIError as lookup_exc:
                if lookup_exc.code == -2013 and definitive:
                    self._revert_unsent_entry(trade)
                    raise MarketEntryRejected("BINANCE_LIMIT_REJECTED", str(error)[:400]) from error
                response = None
            except Exception:
                response = None
            if response is None:
                trade.real_submit_ambiguous = True
                trade.real_state = "REAL_SUBMIT_UNKNOWN"
                trade.real_error = str(error)[:500]
                await self._save_active_state()
                log.warning("[ENTRY] %s hasil POST limit tidak pasti; hanya lookup clientOrderId=%s, tidak ada POST ulang | %s",
                            trade.pair, trade.entry_client_order_id, error)
                await self.reply(
                    "╔══ VOL / REAL LIMIT ENTRY ══╗\n"
                    f"PAIR      : {trade.pair} · {trade.direction}\n"
                    f"CLIENT ID : {trade.entry_client_order_id}\n"
                    "STATE     : ACK BINANCE BELUM PASTI\n"
                    "SAFETY    : POST ULANG DIMATIKAN · HANYA LOOKUP"
                )
                return
        await self._apply_market_entry_response(trade, response, live, source)

    async def _apply_market_entry_response(
        self, trade: Trade, response: dict[str, Any], live: Decimal, source: str
    ) -> None:
        terminal_states = {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}

        def read(order: dict[str, Any]) -> tuple[str, Decimal, Decimal]:
            return (
                str(order.get("status") or "UNKNOWN").upper(),
                self._safe_decimal(order.get("executedQty")),
                self._safe_decimal(order.get("avgPrice")),
            )

        status, executed, avg = read(response)
        trade.real_submit_ambiguous = False
        if response.get("orderId") is not None:
            trade.entry_order_id = int(response["orderId"])
        # RESULT normally carries the final MARKET state; confirm by GET if not.
        if status not in terminal_states | {"NEW"} or (status == "FILLED" and avg <= 0):
            for _ in range(3):
                try:
                    polled = await self.real.get_order(
                        trade.pair, order_id=trade.entry_order_id, client_order_id=trade.entry_client_order_id
                    )
                except BinanceAPIError:
                    break
                response = polled
                status, executed, avg = read(polled)
                if status in terminal_states and (status != "FILLED" or avg > 0):
                    break
                await asyncio.sleep(0.3)
        trade.entry_order_status = status
        trade.entry_executed_qty = executed
        if executed > 0:
            cum_quote = self._safe_decimal(response.get("cumQuote"))
            fill_price = avg if avg > 0 else (cum_quote / executed if cum_quote > 0 else live)
            trade.quantity = executed
            trade.entry_order_terminal = status in terminal_states
            trade.real_state = "REAL_FILLED" if trade.entry_order_terminal else "REAL_PARTIALLY_FILLED"
            deferred = await self._mark_filled(
                trade, fill_price, source or "BINANCE_MARKET_RESPONSE",
                defer_persist=True, filled_at=self._exchange_event_time(response),
            )
            # TP/SL first; GitHub persistence of the fill follows.
            await self._install_protection_now(trade)
            if deferred is not None:
                await self._record_event(deferred[0], trade, **deferred[1])
            await self._record_event(
                "MARKET_ENTRY_FILLED", trade, client_order_id=trade.entry_client_order_id,
                order_id=trade.entry_order_id, trigger_price=decimal_to_str(trade.entry_trigger_price),
                fill_price=decimal_to_str(trade.fill_price), quantity=decimal_to_str(trade.quantity),
                protection_state=trade.protection_state, source=source,
            )
            await self._save_active_state()
            if not trade.exchange_adopted:
                self._schedule_ema_exit_initialization(trade)
                await self._sync_ws_symbols()
            return
        if status in terminal_states:
            self._revert_unsent_entry(trade)
            raise MarketEntryRejected(f"BINANCE_MARKET_{status}", f"Order market berakhir {status} tanpa eksekusi.")
        # LIMIT belum terisi: direkonsiliasi lewat user stream / polling.
        trade.real_state = "REAL_PENDING"
        await self._save_active_state()

    def _notify_entry_filled(self, trade: Trade, source: str) -> None:
        text = (
            f"{'🟢' if trade.direction == 'LONG' else '🔴'} ENTRY TERCAPAI {trade.direction} • {trade.pair}\n"
            f"Fill: {fmt_price(trade.fill_price)} · Mode {'REAL' if trade.real_enabled else 'PAPER'}\n"
            f"{'SL mirror (harga absolut)' if trade.mirror_trade else 'SL'}: {fmt_price(trade.stop_loss)} · {'TP mirror' if trade.mirror_trade else 'TP'}: {fmt_price(trade.take_profit)}\n"
            f"Effective RR at fill: 1:{decimal_to_str(trade.take_profit_rr)} · Forced exit: {'inverse H1 EMA9/21' if self.h1_exit_enabled else 'H1 OFF'}"
        )
        task = asyncio.create_task(self.reply(text), name=f"entry-filled-{trade.pair}")
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    def _spawn_tp_reprice(self, trade: Trade) -> None:
        async def run() -> None:
            try:
                await self._ensure_real_protection(trade)
            except Exception as exc:
                log.warning("[TRAIL TP] %s reprice tertunda; maintenance mengulang: %s", trade.pair, str(exc)[:200])
        task = asyncio.create_task(run(), name=f"tp-reprice-{trade.pair}")
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    async def _install_protection_now(self, trade: Trade) -> None:
        """Place closePosition SL/TP immediately; maintenance continues on any failure."""
        if trade.protection_state in {"INVALID_RISK", NO_SLTP}:
            return  # _reconcile_filled_real raises the one-time warning for INVALID_RISK
        for attempt in range(1, MARKET_ENTRY_PROTECTION_ATTEMPTS + 1):
            try:
                await self._ensure_real_protection(trade)
                if trade.protection_state == "ACTIVE":
                    return
            except BinanceRateLimitError:
                break
            except BinanceAPIError as exc:
                if exc.code == -2015:
                    await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                    return
                log.warning("[ENTRY] %s proteksi percobaan %s/%s gagal: %s", trade.pair, attempt, MARKET_ENTRY_PROTECTION_ATTEMPTS, exc)
                if trade.protection_state == "ERROR_REJECTED":
                    break
            except Exception as exc:
                log.warning("[ENTRY] %s proteksi percobaan %s/%s gagal: %s", trade.pair, attempt, MARKET_ENTRY_PROTECTION_ATTEMPTS, exc)
                if trade.protection_state == "ERROR_REJECTED":
                    break
            if attempt < MARKET_ENTRY_PROTECTION_ATTEMPTS:
                await asyncio.sleep(0.5)
        if trade.protection_state != "ACTIVE":
            log.error("[ENTRY] %s %s terisi tetapi TP/SL belum lengkap (%s); maintenance melanjutkan.",
                      trade.pair, trade.direction, trade.protection_state)

    # -------------------------- Orders / positions -----------------------
    @staticmethod
    def _order_fill_price(order: dict[str, Any], fallback: Decimal) -> Decimal:
        for key in ("avgPrice", "price"):
            try:
                value = Decimal(str(order.get(key) or "0"))
                if value > 0: return value
            except (InvalidOperation, TypeError):
                pass
        return fallback

    async def _mark_filled(
        self, trade: Trade, price: Decimal, source: str, *, defer_persist: bool = False,
        filled_at: datetime | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        # Once Binance has confirmed both closePosition Algo Orders, protection is
        # intentionally locked. Later cumulative-fill/account/REST events may update
        # size and average entry for PnL, but must not reprice, reinstall, re-query,
        # or re-notify TP/SL. This also keeps the original user-confirmed levels.
        protection_locked = bool(
            trade.real_enabled
            and trade.protection_state == "ACTIVE"
            and trade.sl_algo_id is not None
            and trade.tp_algo_id is not None
        )
        first_fill = trade.status == "PENDING"
        if first_fill:
            trade.status = "FILLED"
            trade.filled_at = filled_at or now_utc()
            if trade.strategy_version == volumatic.STRATEGY_VERSION:
                # Treat the M15 bar containing the actual fill as the starting
                # boundary; only subsequent confirmed M15 closes may trail SL.
                interval_ms = SIGNAL_MS
                fill_ms = int(trade.filled_at.timestamp() * 1000)
                trade.trailing_last_close_ms = (fill_ms // interval_ms) * interval_ms
        if price > 0:
            trade.fill_price = price
        if trade.fill_price is None or trade.fill_price <= 0:
            trade.fill_price = trade.entry
        if trade.quantity is None:
            trade.quantity = (trade.target_notional or trade.margin_usdt * trade.leverage) / trade.fill_price
        trade.actual_notional = trade.quantity * trade.fill_price
        if trade.leverage > 0:
            trade.margin_usdt = trade.actual_notional / Decimal(trade.leverage)

        stop = trade.reference_sl or trade.stop_loss
        risk_decimal = trade.initial_risk if protection_locked else None
        if trade.protection_state == NO_SLTP:
            trade.stop_loss = None
            trade.take_profit = None
            trade.initial_risk = None
        elif protection_locked:
            # Keep the exact Binance-confirmed SL/TP. Do not change protection_state.
            trade.protection_state = "ACTIVE"
            trade.protection_error = None
        elif trade.mirror_trade:
            # Mirrored exits are absolute switched levels. The execution fill may
            # differ from the M15 next-open reference, so recompute only the risk
            # distance/effective RR; never derive a new TP from RR after fill.
            meta = self.symbols.get(trade.pair)
            tick_size = meta.tick_size if meta is not None else Decimal("0")
            raw_stop = trade.reference_sl or trade.stop_loss
            raw_target = trade.take_profit
            if raw_stop is None or raw_target is None:
                risk_decimal = None
            else:
                rounded_stop = (
                    quantized_price(raw_stop, tick_size)
                    if meta is not None and trade.direction == "LONG"
                    else quantized_price_ceiling(raw_stop, tick_size)
                    if meta is not None
                    else raw_stop
                )
                rounded_target = (
                    quantized_price_ceiling(raw_target, tick_size)
                    if meta is not None and trade.direction == "LONG"
                    else quantized_price(raw_target, tick_size)
                    if meta is not None
                    else raw_target
                )
                candidate_risk = (
                    trade.fill_price - rounded_stop if trade.direction == "LONG"
                    else rounded_stop - trade.fill_price
                )
                bracket_valid = (
                    rounded_stop < trade.fill_price < rounded_target
                    if trade.direction == "LONG"
                    else rounded_target < trade.fill_price < rounded_stop
                )
                if candidate_risk <= 0 or not bracket_valid or rounded_target <= 0:
                    risk_decimal = None
                else:
                    risk_decimal = candidate_risk
                    trade.stop_loss = rounded_stop
                    trade.reference_sl = rounded_stop
                    trade.take_profit = rounded_target
                    trade.take_profit_rr = directional_reward_r(
                        trade.direction, trade.fill_price, rounded_target, candidate_risk
                    ) or Decimal("0")
                    trade.tp_follow_st = False
            if risk_decimal is None:
                trade.protection_state = "INVALID_RISK"
                trade.protection_error = (
                    "Actual market fill crossed or invalidated one of the fixed mirrored SL/TP levels; "
                    "the absolute levels were not recalculated."
                )
                if trade.real_enabled:
                    # A preflight can reject a known-bad quote, but MARKET slippage
                    # can still cross a fixed bracket after the POST. Queue a
                    # one-shot fail-safe close; reconciliation waits until Binance
                    # confirms the exact side is open before submitting it.
                    trade.ema_exit_state = "EXIT_PENDING"
                    trade.ema_exit_trigger_close_ms = None
                    trade.ema_exit_trigger_price = trade.fill_price
                    trade.ema_exit_reason = "MIRROR_BRACKET_INVALID_AFTER_FILL"
                    trade.ema_exit_last_error = trade.protection_error
            else:
                trade.initial_risk = risk_decimal
                trade.protection_state = "WAITING_FOR_EXCHANGE" if trade.real_enabled else "PAPER_ACTIVE"
        else:
            if stop is not None:
                candidate_risk = trade.fill_price - stop if trade.direction == "LONG" else stop - trade.fill_price
                if candidate_risk > 0:
                    risk_decimal = candidate_risk
            if risk_decimal is None:
                trade.protection_state = "INVALID_RISK"
                trade.protection_error = "Actual fill price and M15 Supertrend SL do not form a positive risk distance."
            else:
                trade.initial_risk = risk_decimal
                meta = self.symbols.get(trade.pair)
                tick_size = meta.tick_size if meta is not None else Decimal("0")
                if meta is not None:
                    trade.stop_loss = (
                        quantized_price(stop, tick_size)
                        if trade.direction == "LONG"
                        else quantized_price_ceiling(stop, tick_size)
                    )
                else:
                    trade.stop_loss = stop

                raw_base_target = trade.fill_price + (
                    trade.initial_risk * trade.rr_target
                    if trade.direction == "LONG"
                    else -trade.initial_risk * trade.rr_target
                )
                base_target = (
                    quantized_price_ceiling(raw_base_target, tick_size)
                    if meta is not None and trade.direction == "LONG"
                    else (
                        quantized_price(raw_base_target, tick_size)
                        if meta is not None else raw_base_target
                    )
                )

                # A selected pool is an absolute structural price. Keep it only
                # when the actual/cumulative fill still places it inside this
                # trade's saved RR_MIN..RR_MAX band; otherwise use RR_MIN fallback.
                candidate_pool = trade.liquidity_pool_price or trade.take_profit
                pool_rr = (
                    directional_reward_r(trade.direction, trade.fill_price, candidate_pool, trade.initial_risk)
                    if candidate_pool is not None else None
                )
                pool_still_valid = (
                    trade.take_profit_source == "VOLUME_LIQUIDITY"
                    and candidate_pool is not None
                    and is_valid_liquidity_reward_r(pool_rr, trade.rr_min, trade.rr_max)
                    and (
                        candidate_pool > trade.fill_price
                        if trade.direction == "LONG"
                        else candidate_pool < trade.fill_price
                    )
                )
                if pool_still_valid:
                    trade.take_profit = candidate_pool
                    trade.take_profit_rr = pool_rr or trade.rr_min
                else:
                    trade.take_profit = base_target
                    trade.take_profit_rr = (
                        directional_reward_r(trade.direction, trade.fill_price, base_target, trade.initial_risk)
                        or trade.rr_min
                    )
                    if trade.take_profit_source == "VOLUME_LIQUIDITY":
                        trade.take_profit_source = "RR_MIN_FALLBACK_AFTER_FILL"
                trade.protection_state = "WAITING_FOR_EXCHANGE" if trade.real_enabled else "PAPER_ACTIVE"

        trade.real_state = "REAL_FILLED" if trade.real_enabled else "PAPER_FILLED"
        if first_fill and not trade.exchange_adopted and trade.strategy_version == volumatic.STRATEGY_VERSION:
            self._notify_entry_filled(trade, source)
        event_name = "ORDER_FILLED" if first_fill else "ORDER_PARTIAL_FILL_UPDATED"
        event_extra = dict(
            fill_price=decimal_to_str(trade.fill_price), source=source,
            quantity=decimal_to_str(trade.quantity), stop_loss=decimal_to_str(trade.stop_loss),
            take_profit=decimal_to_str(trade.take_profit),
            rr_target=f"1:{decimal_to_str(trade.take_profit_rr)}",
            rr_min=decimal_to_str(trade.rr_min), rr_max=decimal_to_str(trade.rr_max),
            take_profit_source=trade.take_profit_source,
            liquidity_pool_price=decimal_to_str(trade.liquidity_pool_price),
            liquidity_pool_timeframe=trade.liquidity_pool_timeframe,
            protection_locked=protection_locked,
        )
        if defer_persist:
            return event_name, event_extra
        await self._record_event(event_name, trade, **event_extra)
        await self._save_active_state()
        # REAL protection is deferred to _reconcile_filled_real, which first confirms
        # that this exact LONG/SHORT exposure still exists on Binance. This prevents
        # false "SL cannot be placed" alerts after an already-flat close event.
        log.info("[TRADE] FILLED %s %s @ %s (%s) | SL=%s TP=%s protection=%s locked=%s",
                 trade.pair, trade.direction, trade.fill_price, source,
                 trade.stop_loss, trade.take_profit, trade.protection_state, protection_locked)
        if trade.status == "FILLED":
            # PAPER can warm up immediately. Locally-created REAL entries still
            # give protection setup priority; exchange-adopted positions have no
            # local protection setup and can initialize H1 directly.
            if not trade.real_enabled or trade.exchange_adopted:
                self._schedule_ema_exit_initialization(trade)
            await self._sync_ws_symbols()
        return None

    async def _ensure_real_protection(self, trade: Trade) -> None:
        """Single-flight wrapper: the entry task and the maintenance loop never install in parallel."""
        lock = self._protection_locks.setdefault(trade.trade_id, asyncio.Lock())
        async with lock:
            await self._ensure_real_protection_locked(trade)

    async def _ensure_real_protection_locked(self, trade: Trade) -> None:
        """Install closePosition SL/TP once; confirmed protection is left untouched."""
        if not trade.real_enabled or trade.status != "FILLED" or trade.exchange_adopted or trade.protection_state == NO_SLTP:
            return
        if self._real_ip_permission_blocked_for_current_route():
            return
        # User-requested behavior: after BOTH protection orders are confirmed,
        # leave them on Binance. Do not poll/replace them from maintenance and do
        # not send the success notification again. /trade shows the cached status.
        if (trade.protection_state == "ACTIVE"
                and trade.sl_algo_id is not None
                and trade.tp_algo_id is not None):
            return
        if self._binance_cooldown_remaining() > 0:
            raise _local_rate_limit_error("/fapi/v1/algoOrder")
        if trade.fill_price is None or trade.reference_sl is None:
            raise RuntimeError("Fill/SL reference belum tersedia untuk proteksi.")
        follow = bool(
            not trade.mirror_trade and trade.tp_follow_st and trade.take_profit is not None
            and trade.initial_risk is not None and trade.initial_risk > 0
        )
        reprice = follow and str(trade.tp_algo_status or "").upper() == "REPRICE_REQUIRED"
        risk_decimal = (
            trade.initial_risk if follow else
            (trade.fill_price - trade.reference_sl if trade.direction == "LONG"
             else trade.reference_sl - trade.fill_price)
        )
        if risk_decimal <= 0:
            raise RuntimeError("SL Supertrend tidak berada di sisi protektif dari harga fill; proteksi ditolak.")
        trade.initial_risk = risk_decimal
        meta = self.symbols.get(trade.pair)
        if meta is None:
            filters = await self.rest.get_symbol_filters(trade.pair)
            # Convert the compact dict to the same tickSize contract used elsewhere.
            tick_size = Decimal(str(filters.get("tick_size") or "0"))
        else:
            tick_size = meta.tick_size
        if tick_size <= 0:
            raise RuntimeError("tickSize tidak tersedia untuk quantize TP/SL.")
        tp_still_working = bool(trade.tp_algo_id is not None and trade.tp_algo_status.upper() not in {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED", "REPRICE_REQUIRED"})
        if trade.direction == "LONG":
            stop = quantized_price(trade.reference_sl, tick_size)
            close_side = "SELL"
            if trade.mirror_trade:
                target = quantized_price_ceiling(trade.take_profit, tick_size) if trade.take_profit is not None else Decimal("0")
                base_target = target
            else:
                raw_tp = trade.fill_price + trade.initial_risk * trade.rr_target
                base_target = quantized_price_ceiling(raw_tp, tick_size)
                target = base_target
        else:
            stop = quantized_price_ceiling(trade.reference_sl, tick_size)
            close_side = "BUY"
            if trade.mirror_trade:
                target = quantized_price(trade.take_profit, tick_size) if trade.take_profit is not None else Decimal("0")
                base_target = target
            else:
                raw_tp = trade.fill_price - trade.initial_risk * trade.rr_target
                base_target = quantized_price(raw_tp, tick_size)
                target = base_target

        if trade.mirror_trade:
            # Do not rebase the switched TP at actual fill; only verify the
            # fixed absolute bracket and recompute its displayed effective RR.
            target = base_target
            follow = False
            trade.take_profit_rr = directional_reward_r(
                trade.direction, trade.fill_price, target, trade.initial_risk
            ) or Decimal("0")
        elif (tp_still_working or follow) and trade.take_profit is not None:
            # Never alter an already-working Binance TP; follow-ST trades carry their shifted TP.
            target = trade.take_profit
        elif trade.take_profit_source == "VOLUME_LIQUIDITY":
            candidate_pool = trade.liquidity_pool_price or trade.take_profit
            pool_rr = (
                directional_reward_r(trade.direction, trade.fill_price, candidate_pool, trade.initial_risk)
                if candidate_pool is not None else None
            )
            if (
                candidate_pool is not None
                and is_valid_liquidity_reward_r(pool_rr, trade.rr_min, trade.rr_max)
                and (candidate_pool > trade.fill_price if trade.direction == "LONG" else candidate_pool < trade.fill_price)
            ):
                target = candidate_pool
                trade.take_profit_rr = pool_rr or trade.rr_min
            else:
                trade.take_profit_source = "RR_MIN_FALLBACK_AFTER_FILL"
                trade.take_profit_rr = directional_reward_r(
                    trade.direction, trade.fill_price, base_target, trade.initial_risk
                ) or trade.rr_min
        else:
            trade.take_profit_rr = directional_reward_r(
                trade.direction, trade.fill_price, base_target, trade.initial_risk
            ) or trade.rr_min
        if follow:
            level_ok = stop < target if trade.direction == "LONG" else target < stop
        else:
            level_ok = (
                stop < trade.fill_price < target if trade.direction == "LONG"
                else target < trade.fill_price < stop
            )
        if stop <= 0 or target <= 0 or not level_ok:
            raise RuntimeError("Level TP/SL tidak valid pada harga fill aktual.")
        trade.stop_loss, trade.take_profit = stop, target
        trade.take_profit_rr = directional_reward_r(
            trade.direction, trade.fill_price, target, trade.initial_risk
        ) or trade.take_profit_rr
        base = re.sub(r"[^A-Za-z0-9_-]", "", trade.trade_id.upper())[-26:]
        trade.sl_client_algo_id = trade.sl_client_algo_id or f"VTSL{base}"[:36]
        trade.tp_client_algo_id = trade.tp_client_algo_id or f"VTTP{base}"[:36]
        await self._save_active_state()

        async def ensure_one(kind: str, order_type: str, trigger: Decimal) -> tuple[int | None, str]:
            id_attr = "sl_algo_id" if kind == "SL" else "tp_algo_id"
            client_attr = "sl_client_algo_id" if kind == "SL" else "tp_client_algo_id"
            status_attr = "sl_algo_status" if kind == "SL" else "tp_algo_status"
            ambiguous_attr = "sl_submit_ambiguous" if kind == "SL" else "tp_submit_ambiguous"
            algo_id = getattr(trade, id_attr)
            client_id = getattr(trade, client_attr)
            current_status = str(getattr(trade, status_attr) or "").upper()
            if kind == "TP" and current_status == "REPRICE_REQUIRED":
                old_status = "UNKNOWN"
                if algo_id is not None or client_id:
                    try:
                        existing = await self.real.get_algo_order(
                            symbol=trade.pair, algo_id=algo_id,
                            client_algo_id=(client_id if algo_id is None else None),
                        )
                        old_status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                        if existing.get("algoId") is not None:
                            setattr(trade, id_attr, int(existing["algoId"]))
                    except BinanceRateLimitError:
                        raise
                    except BinanceAPIError as lookup_exc:
                        if lookup_exc.code not in {-2011, -2013}:
                            raise
                        old_status = "CANCELED"
                if old_status in {"TRIGGERED", "FINISHED"}:
                    trade.protection_exit_reason = "TAKE_PROFIT"
                    setattr(trade, status_attr, old_status)
                    await self._save_active_state()
                    return getattr(trade, id_attr), old_status
                if old_status not in {"CANCELED", "EXPIRED", "REJECTED"}:
                    try:
                        canceled = await self.real.cancel_algo_order(
                            symbol=trade.pair, algo_id=algo_id,
                            client_algo_id=(client_id if algo_id is None else None),
                        )
                        old_status = str(canceled.get("algoStatus") or canceled.get("status") or "CANCELED").upper()
                    except BinanceRateLimitError:
                        raise
                    except BinanceAPIError as cancel_exc:
                        if cancel_exc.code not in {-2011, -2013}:
                            raise
                        try:
                            existing = await self.real.get_algo_order(
                                symbol=trade.pair, algo_id=algo_id,
                                client_algo_id=(client_id if algo_id is None else None),
                            )
                            old_status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                        except BinanceAPIError as lookup_exc:
                            if lookup_exc.code in {-2011, -2013}:
                                old_status = "CANCELED"
                            else:
                                raise
                if old_status not in {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED"}:
                    raise RuntimeError(f"TP lama belum terminal saat reprice ({old_status}); TP baru tidak dikirim.")
                if old_status in {"TRIGGERED", "FINISHED"}:
                    trade.protection_exit_reason = "TAKE_PROFIT"
                    setattr(trade, status_attr, old_status)
                    await self._save_active_state()
                    return getattr(trade, id_attr), old_status
                setattr(trade, id_attr, None)
                setattr(trade, client_attr, f"VTTP{uuid4().hex[:28]}")
                setattr(trade, status_attr, "NOT_PLACED")
                setattr(trade, ambiguous_attr, False)
                algo_id = None
                client_id = getattr(trade, client_attr)
                current_status = "NOT_PLACED"
                await self._save_active_state()
            if algo_id is not None or client_id:
                try:
                    existing = await self.real.get_algo_order(symbol=trade.pair, algo_id=algo_id, client_algo_id=(client_id if algo_id is None else None))
                    found_id = existing.get("algoId", existing.get("ai"))
                    if found_id is not None:
                        setattr(trade, id_attr, int(found_id))
                    status = str(existing.get("algoStatus") or existing.get("status") or current_status or "WORKING").upper()
                    setattr(trade, status_attr, status)
                    if status == "REJECTED":
                        trade.protection_state = "ERROR_REJECTED"
                        trade.protection_error = f"{kind} Algo Order ditolak Binance saat lookup; POST ulang otomatis dihentikan."
                        await self._save_active_state()
                        raise RuntimeError(trade.protection_error)
                    if status not in {"CANCELED", "FINISHED", "EXPIRED", "TRIGGERED"}:
                        return getattr(trade, id_attr), status
                except BinanceRateLimitError:
                    raise
                except BinanceAPIError as lookup_exc:
                    if lookup_exc.code == -2013:
                        if getattr(trade, ambiguous_attr):
                            raise RuntimeError(f"{kind} Algo Order masih ambigu; POST ulang dinonaktifkan sampai Binance mengonfirmasi clientAlgoId.")
                    else:
                        raise
            if current_status == "REJECTED":
                trade.protection_state = "ERROR_REJECTED"
                trade.protection_error = f"{kind} Algo Order ditolak Binance; POST ulang otomatis dihentikan."
                await self._save_active_state()
                raise RuntimeError(trade.protection_error)
            if getattr(trade, ambiguous_attr):
                raise RuntimeError(f"{kind} Algo Order berstatus submit ambiguous; tidak akan POST ulang.")
            # Binance trigger source follows the user's requested TP/SL split:
            # TP triggers from Mark Price; SL triggers from Last/Contract Price.
            working_type = "MARK_PRICE" if kind == "TP" else "CONTRACT_PRICE"
            try:
                response = await self.real.place_algo_order(
                    symbol=trade.pair, side=close_side, order_type=order_type,
                    trigger_price=trigger, position_side=trade.position_side or "BOTH",
                    client_algo_id=client_id, working_type=working_type,
                )
            except BinanceRateLimitError:
                raise
            except BinanceAPIError as submit_exc:
                if submit_exc.code == -4509:
                    # Binance says this closePosition/GTE protection has no open
                    # exposure to attach to. Treat it as a flat/race condition, not
                    # a protection rejection; the next side-specific reconcile closes it.
                    setattr(trade, status_attr, "NOT_PLACED")
                    trade.protection_state = "WAITING_FOR_EXCHANGE"
                    trade.protection_error = "Binance reports no matching open position (-4509); waiting for side-specific reconciliation."
                    await self._save_active_state()
                    log.info("[PROTECTION] %s %s became flat before %s could be placed (-4509).", trade.pair, trade.direction, kind)
                    return None, "NO_POSITION"
                if submit_exc.status_code is not None and 400 <= submit_exc.status_code < 500 and submit_exc.status_code not in {418, 429}:
                    setattr(trade, status_attr, "REJECTED")
                    trade.protection_state = "ERROR_REJECTED"
                    trade.protection_error = f"{kind} Algo Order ditolak Binance: {str(submit_exc)[:400]}"
                    await self._save_active_state()
                    raise RuntimeError(trade.protection_error) from submit_exc
                setattr(trade, ambiguous_attr, True)
                setattr(trade, status_attr, "SUBMIT_UNKNOWN")
                await self._save_active_state()
                try:
                    existing = await self.real.get_algo_order(symbol=trade.pair, client_algo_id=client_id)
                    found_id = existing.get("algoId", existing.get("ai"))
                    if found_id is not None:
                        setattr(trade, id_attr, int(found_id))
                        setattr(trade, status_attr, str(existing.get("algoStatus") or "WORKING").upper())
                        setattr(trade, ambiguous_attr, False)
                        return int(found_id), getattr(trade, status_attr)
                except Exception:
                    pass
                raise RuntimeError(f"{kind} Algo Order acknowledgement unknown; lookup-only recovery: {submit_exc}") from submit_exc
            except Exception as submit_exc:
                setattr(trade, ambiguous_attr, True)
                setattr(trade, status_attr, "SUBMIT_UNKNOWN")
                await self._save_active_state()
                # Only a lookup is permitted after uncertain transport/server result.
                try:
                    existing = await self.real.get_algo_order(symbol=trade.pair, client_algo_id=client_id)
                    found_id = existing.get("algoId", existing.get("ai"))
                    if found_id is not None:
                        setattr(trade, id_attr, int(found_id))
                        setattr(trade, status_attr, str(existing.get("algoStatus") or "WORKING").upper())
                        setattr(trade, ambiguous_attr, False)
                        return int(found_id), getattr(trade, status_attr)
                except Exception:
                    pass
                raise RuntimeError(f"{kind} Algo Order acknowledgement unknown; lookup-only recovery: {submit_exc}") from submit_exc
            found_id = response.get("algoId", response.get("ai"))
            if found_id is not None:
                setattr(trade, id_attr, int(found_id))
            setattr(trade, ambiguous_attr, False)
            status = str(response.get("algoStatus") or "NEW").upper()
            setattr(trade, status_attr, status)
            return getattr(trade, id_attr), status

        # SL first: protection is never intentionally left with TP only.
        if trade.sl_algo_id is None or trade.sl_algo_status.upper() in {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED", "NOT_PLACED"}:
            _sl_id, _sl_status = await ensure_one("SL", "STOP_MARKET", stop)
            await self._save_active_state()
            if _sl_status == "NO_POSITION":
                return
        if trade.tp_algo_id is None or trade.tp_algo_status.upper() in {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED", "NOT_PLACED", "REPRICE_REQUIRED"}:
            _tp_id, _tp_status = await ensure_one("TP", "TAKE_PROFIT_MARKET", target)
            await self._save_active_state()
            if _tp_status == "NO_POSITION":
                return
        # Recheck position after submitting closePosition protections; if it's already flat,
        # the ACCOUNT_UPDATE/User WS or next reconciliation will finalize it.
        trade.protection_state = "ACTIVE" if trade.sl_algo_id is not None and trade.tp_algo_id is not None else "PARTIAL"
        trade.protection_error = None if trade.protection_state == "ACTIVE" else "One protective Algo Order is not yet confirmed."
        await self._record_event("REAL_TP_SL_PROTECTION_ACTIVE", trade,
                                 sl=decimal_to_str(stop), tp=decimal_to_str(target),
                                 rr_target=f"1:{decimal_to_str(trade.take_profit_rr)}",
                                 take_profit_source=trade.take_profit_source,
                                 liquidity_pool_price=decimal_to_str(trade.liquidity_pool_price),
                                 liquidity_pool_timeframe=trade.liquidity_pool_timeframe,
                                 sl_algo_id=trade.sl_algo_id, tp_algo_id=trade.tp_algo_id,
                                 sl_working_type="CONTRACT_PRICE",
                                 tp_working_type="MARK_PRICE", close_position=True)
        await self._save_active_state()
        if trade.protection_state == "ACTIVE" and not reprice:
            await self.reply(
                f"🛡️ BINANCE TP/SL AKTIF • {trade.pair} {trade.direction}\n"
                f"Entry avg: {fmt_price(trade.fill_price)}\nFixed SL: {fmt_price(trade.stop_loss)}\n"
                f"Fixed TP: {fmt_price(trade.take_profit)} · effective RR 1:{decimal_to_str(trade.take_profit_rr)}\n"
                "SL/TP mirror dipertahankan pada harga absolut; tidak ada ST trailing\n"
                f"Trigger: SL Last Price / TP Mark Price\n"
                "Mode: closePosition Algo Orders"
            )

    async def _cleanup_retired_trailing_stops(self, trade: Trade) -> bool:
        """Cancel superseded trailing SL orders that were not confirmed terminal.

        A tighter SL is installed before the old SL is canceled. If that cancel
        is rate-limited or ambiguous, keep its IDs durable and retry cleanup on
        later M15 closes / position cleanup instead of losing the exchange order.
        """
        if not trade.real_enabled or not trade.retired_sl_algo_orders:
            return True
        if self._binance_cooldown_remaining() > 0:
            return False
        terminal = {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED"}
        remaining: list[dict[str, Any]] = []
        original_orders = list(trade.retired_sl_algo_orders)
        for index, item in enumerate(original_orders):
            algo_id = item.get("algo_id")
            client_id = str(item.get("client_id") or "").strip()
            if algo_id in (None, "") and not client_id:
                continue
            try:
                response = await self.real.cancel_algo_order(
                    symbol=trade.pair, algo_id=algo_id,
                    client_algo_id=(client_id if algo_id in (None, "") else None),
                )
                status = str(response.get("algoStatus") or response.get("status") or "CANCELED").upper()
                if status not in terminal:
                    remaining.append({"algo_id": algo_id, "client_id": client_id})
            except BinanceRateLimitError:
                remaining.append({"algo_id": algo_id, "client_id": client_id})
                remaining.extend(original_orders[index + 1:])
                break
            except BinanceAPIError as exc:
                try:
                    existing = await self.real.get_algo_order(
                        symbol=trade.pair, algo_id=algo_id,
                        client_algo_id=(client_id if algo_id in (None, "") else None),
                    )
                    status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                    if status not in terminal:
                        remaining.append({"algo_id": algo_id, "client_id": client_id})
                except BinanceAPIError as lookup_exc:
                    if lookup_exc.code not in {-2011, -2013}:
                        remaining.append({"algo_id": algo_id, "client_id": client_id})
                except Exception:
                    remaining.append({"algo_id": algo_id, "client_id": client_id})
            except Exception:
                remaining.append({"algo_id": algo_id, "client_id": client_id})
        trade.retired_sl_algo_orders = remaining
        await self._save_active_state()
        if remaining:
            log.warning(
                "[TRAIL SL] %s masih memiliki %s superseded SL Algo Order yang menunggu cancel confirmation.",
                trade.pair, len(remaining),
            )
            return False
        return True


    async def _cancel_real_protections(self, trade: Trade, *, keep_triggered: str | None = None) -> bool:
        """Cancel sibling Algo exits and confirm cleanup before releasing the trade slot."""
        if not trade.real_enabled:
            return True
        if self._binance_cooldown_remaining() > 0:
            trade.protection_state = "CANCEL_WAIT_API"
            trade.protection_error = "Proteksi closePosition menunggu REST pulih; tidak dianggap sudah dibatalkan."
            await self._save_active_state()
            return False
        all_cleared = True
        errors: list[str] = []
        terminal = {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED"}
        pending_trailing_client = str(trade.trailing_pending_algo_client_id or "").strip()
        if pending_trailing_client:
            try:
                response = await self.real.cancel_algo_order(
                    symbol=trade.pair, client_algo_id=pending_trailing_client
                )
                pending_status = str(response.get("algoStatus") or response.get("status") or "CANCELED").upper()
                if pending_status in terminal:
                    trade.trailing_pending_algo_client_id = None
                    trade.trailing_pending_algo_trigger = None
                else:
                    all_cleared = False
                    errors.append(f"Pending trailing SL cancel belum terminal ({pending_status})")
            except BinanceRateLimitError as exc:
                all_cleared = False
                errors.append(f"Pending trailing SL: REST cooldown ({str(exc)[:140]})")
            except Exception as exc:
                # Lookup can prove it has already disappeared; otherwise keep its
                # clientAlgoId persisted so cleanup can retry without losing identity.
                try:
                    existing = await self.real.get_algo_order(
                        symbol=trade.pair, client_algo_id=pending_trailing_client
                    )
                    pending_status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                    if pending_status in terminal:
                        trade.trailing_pending_algo_client_id = None
                        trade.trailing_pending_algo_trigger = None
                    else:
                        all_cleared = False
                        errors.append(f"Pending trailing SL tetap {pending_status}")
                except BinanceAPIError as lookup_exc:
                    all_cleared = False
                    errors.append(
                        "Pending trailing SL belum dapat dipastikan hilang "
                        f"(lookup code {lookup_exc.code}); clientAlgoId dipertahankan untuk retry."
                    )
                except Exception as lookup_exc:
                    all_cleared = False
                    errors.append(f"Pending trailing SL: {str(lookup_exc)[:140]}")
        for kind, algo_id, client_id, status in (
            ("SL", trade.sl_algo_id, trade.sl_client_algo_id, trade.sl_algo_status),
            ("TP", trade.tp_algo_id, trade.tp_client_algo_id, trade.tp_algo_status),
        ):
            current = str(status or "").upper()
            if kind == keep_triggered or (algo_id is None and not client_id) or current in terminal:
                continue
            try:
                response = await self.real.cancel_algo_order(
                    symbol=trade.pair, algo_id=algo_id,
                    client_algo_id=(client_id if algo_id is None else None),
                )
                confirmed = str(response.get("algoStatus") or response.get("status") or "CANCELED").upper()
                if confirmed not in terminal:
                    confirmed = "CANCELED" if response else "UNKNOWN"
                if kind == "SL":
                    trade.sl_algo_status = confirmed
                else:
                    trade.tp_algo_status = confirmed
                if confirmed not in terminal:
                    all_cleared = False
                    errors.append(f"{kind} cancel belum terminal ({confirmed})")
            except BinanceRateLimitError as exc:
                all_cleared = False
                errors.append(f"{kind}: REST cooldown ({str(exc)[:180]})")
            except BinanceAPIError as exc:
                # -2011/-2013 can mean the Algo Order is already gone; query once
                # before declaring cancellation complete.
                try:
                    existing = await self.real.get_algo_order(
                        symbol=trade.pair, algo_id=algo_id,
                        client_algo_id=(client_id if algo_id is None else None),
                    )
                    confirmed = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                    if kind == "SL": trade.sl_algo_status = confirmed
                    else: trade.tp_algo_status = confirmed
                    if confirmed not in terminal:
                        all_cleared = False
                        errors.append(f"{kind}: status tetap {confirmed}")
                except BinanceAPIError as lookup_exc:
                    if lookup_exc.code in {-2011, -2013}:
                        if kind == "SL": trade.sl_algo_status = "CANCELED"
                        else: trade.tp_algo_status = "CANCELED"
                    else:
                        all_cleared = False
                        errors.append(f"{kind}: {str(lookup_exc)[:180]}")
                except Exception as lookup_exc:
                    all_cleared = False
                    errors.append(f"{kind}: {str(lookup_exc)[:180]}")
            except Exception as exc:
                all_cleared = False
                errors.append(f"{kind}: {str(exc)[:180]}")
        if not await self._cleanup_retired_trailing_stops(trade):
            all_cleared = False
            errors.append("Superseded trailing SL belum terkonfirmasi dibatalkan")
        if not all_cleared:
            trade.protection_state = "CANCEL_WAIT_API"
            trade.protection_error = "; ".join(errors)[:500] or "Algo Order belum terkonfirmasi dibatalkan."
            await self._save_active_state()
            log.warning("[PROTECTION] %s cancellation incomplete: %s", trade.pair, trade.protection_error)
            return False
        trade.protection_state = "CANCELED"
        trade.protection_error = None
        await self._save_active_state()
        return True

    async def _cancel_real_entry_remainder(self, trade: Trade, reason: str) -> None:
        """Cancel only the unfilled remainder; never treat a rate-limit as cancellation.

        A partial fill is an actual position. Its filled quantity stays FILLED while
        the remaining GTC LIMIT is canceled/reconciled once REST is available.
        """
        if not trade.real_enabled or trade.entry_order_terminal:
            return
        if self._binance_cooldown_remaining() > 0:
            trade.pending_cancel_reason = reason
            trade.real_state = "REAL_EXPIRY_WAIT_API" if "EXPIRE" in reason else "REAL_CANCEL_WAIT_API"
            trade.real_error = f"REST cooldown aktif; LIMIT tetap dibiarkan berjalan. {reason}"
            await self._save_active_state()
            # Bubble/maintenance expiry does not call this while cooling down.
            # A manual /close or /del receives this signal and is durably queued.
            raise _local_rate_limit_error("/fapi/v1/order")
        if not (trade.entry_order_id or trade.entry_client_order_id):
            trade.pending_cancel_reason = reason
            trade.real_state = "REAL_CANCEL_UNKNOWN"
            trade.real_error = "Order REAL belum memiliki ID untuk rekonsiliasi/cancel."
            await self._save_active_state()
            raise RuntimeError(trade.real_error)

        try:
            order = await self.real.get_order(
                trade.pair, order_id=trade.entry_order_id,
                client_order_id=trade.entry_client_order_id,
            )
            status = str(order.get("status") or "UNKNOWN").upper()
            executed = Decimal(str(order.get("executedQty") or "0"))
            if status in {"NEW", "PARTIALLY_FILLED", "UNKNOWN"}:
                if status == "UNKNOWN":
                    raise RuntimeError(f"Status order belum diketahui saat cancel: {status}")
                await self.real.cancel_order(
                    trade.pair, order_id=trade.entry_order_id,
                    client_order_id=trade.entry_client_order_id,
                )
                # Confirm terminal state. A cancel response alone is not enough.
                order = await self.real.get_order(
                    trade.pair, order_id=trade.entry_order_id,
                    client_order_id=trade.entry_client_order_id,
                )
                status = str(order.get("status") or "UNKNOWN").upper()
                executed = Decimal(str(order.get("executedQty") or "0"))

            trade.entry_order_status = status
            trade.entry_executed_qty = executed
            if order.get("orderId") is not None:
                trade.entry_order_id = int(order["orderId"])
            if status in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}:
                trade.entry_order_terminal = True
                trade.pending_cancel_reason = None
                self._remove_exchange_order_cache(trade)
                if executed > 0:
                    trade.quantity = executed
                    avg = self._order_fill_price(order, trade.fill_price or trade.entry)
                    if trade.status == "PENDING":
                        await self._mark_filled(
                            trade, avg, "BINANCE_CANCEL_RECONCILED_FILL",
                            filled_at=self._exchange_event_time(order),
                        )
                    else:
                        trade.fill_price = avg
                        trade.actual_notional = executed * avg
                        trade.margin_usdt = trade.actual_notional / Decimal(max(1, trade.leverage))
                        trade.real_state = "REAL_PARTIAL_TERMINAL" if status != "FILLED" else "REAL_FILLED"
                        await self._record_event("ENTRY_REMAINDER_TERMINAL", trade, order_status=status, executed_qty=decimal_to_str(executed), reason=reason)
                        await self._save_active_state()
                    return
                if trade.status == "PENDING":
                    result = "EXPIRED" if status == "EXPIRED" or "EXPIRE" in reason else "CANCELED"
                    await self._finalize_trade(trade, result, None, f"{reason}; BINANCE_{status}")
                else:
                    trade.real_state = "REAL_FILLED"
                    await self._save_active_state()
                return

            trade.pending_cancel_reason = reason
            trade.real_state = "REAL_CANCEL_UNKNOWN"
            trade.real_error = f"Cancel belum terkonfirmasi; status Binance={status}."
            await self._save_active_state()
            raise RuntimeError(trade.real_error)
        except BinanceRateLimitError:
            trade.pending_cancel_reason = reason
            trade.real_state = "REAL_CANCEL_WAIT_API"
            trade.real_error = "Cancel ditunda sampai Binance REST kembali tersedia; order tidak dibatalkan saat cooldown."
            await self._save_active_state()
            raise
        except Exception as exc:
            trade.pending_cancel_reason = reason
            trade.real_state = "REAL_CANCEL_UNKNOWN"
            trade.real_error = str(exc)[:500]
            await self._save_active_state()
            log.exception("[REAL] cancel/reconcile remainder %s gagal; order tetap ditahan", trade.pair)
            raise

    async def _cancel_pending_trade(self, trade: Trade, reason: str) -> None:
        """Cancel a pending order only after exchange confirmation.

        When Binance is rate-limited, the real LIMIT remains on Binance. The
        user-data stream can still turn it into FILLED while REST is unavailable.
        """
        if trade.status != "PENDING":
            return
        if trade.entry_inflight:
            log.info("[ENTRY] %s sedang dieksekusi; pembatalan %s ditolak.", trade.pair, reason)
            return
        if trade.real_enabled:
            trade.pending_cancel_reason = reason
            await self._cancel_real_entry_remainder(trade, reason)
            return
        await self._finalize_trade(
            trade, "EXPIRED" if "EXPIRE" in reason else "CANCELED", None, reason
        )

    async def _close_trade(
        self, trade: Trade, reference_price: Decimal, reason: str, *,
        keep_protections_until_flat: bool = False, client_order_id: str | None = None,
    ) -> None:
        if trade.status != "FILLED":
            return
        exit_price = reference_price
        market_order_submitted = False
        position_was_open = False
        if trade.real_enabled:
            try:
                # Manual closes retain the legacy cancel-first behavior. EMA exits
                # deliberately keep SL/TP armed until the MARKET position is flat.
                if not keep_protections_until_flat:
                    if not await self._cancel_real_protections(trade):
                        raise RuntimeError(
                            trade.protection_error or "Proteksi Binance belum terkonfirmasi dibatalkan; MARKET close ditahan."
                        )
                # A partially-filled GTC entry may still have an unfilled
                # remainder. Cancel and confirm that remainder before MARKET
                # close so it cannot fill later and unexpectedly reopen exposure.
                if not trade.entry_order_terminal:
                    await self._cancel_real_entry_remainder(
                        trade, "CLOSE_POSITION_CANCEL_ENTRY_REMAINDER"
                    )
                position = await self.real.get_position(trade.pair, trade.entry_side)
                position_was_open = position is not None
                if position is not None:
                    if keep_protections_until_flat:
                        trade.ema_exit_state = "CLOSE_SUBMITTING"
                        await self._save_active_state()
                    response = await self.real.place_market_close(
                        symbol=trade.pair, position=position, entry_direction=trade.entry_side,
                        new_client_order_id=(client_order_id if keep_protections_until_flat else None),
                    )
                    market_order_submitted = True
                    avg = Decimal(str(response.get("avgPrice") or "0"))
                    if avg > 0:
                        exit_price = avg
                    if keep_protections_until_flat:
                        trade.ema_exit_order_id = (int(response.get("orderId")) if response.get("orderId") not in (None, "") else trade.ema_exit_order_id)
                        trade.ema_exit_order_status = str(response.get("status") or "UNKNOWN").upper()
                        trade.ema_exit_state = "CLOSE_VERIFY"
                        await self._save_active_state()
                        # In Hedge Mode an opposite-side position on this symbol
                        # is unrelated; verify only the side being closed.
                        remaining = await self.real.get_position(trade.pair, trade.entry_side)
                        if remaining is not None:
                            raise RuntimeError(
                                f"EMA MARKET close {trade.pair} {trade.direction} belum flat; "
                                "Algo SL/TP tetap aktif dan close akan direkonsiliasi tanpa POST ulang."
                            )
                    else:
                        # A successful REST response is not enough: verify that no
                        # exchange exposure remains before recording close/reversal.
                        remaining = await self.real.get_positions(trade.pair)
                        if remaining:
                            raise RuntimeError(
                                f"Market close {trade.pair} belum flat; reversal/ledger close diblokir."
                            )
                else:
                    if not keep_protections_until_flat:
                        remaining = await self.real.get_positions(trade.pair)
                        if remaining:
                            raise RuntimeError(
                                "Posisi Binance tidak cocok dengan arah trade; reversal diblokir."
                            )
                    log.warning("[REAL] %s posisi %s tidak ditemukan; kemungkinan ditutup oleh SL/TP atau manual.", trade.pair, trade.direction)
                if keep_protections_until_flat:
                    if not await self._cancel_real_protections(trade):
                        if trade.protection_exit_reason is None:
                            trade.protection_exit_reason = (
                                reason if market_order_submitted else
                                ("TP_SL_EXIT_RECONCILED" if trade.protection_state == "ACTIVE" else "EXCHANGE_POSITION_FLAT_RECONCILED")
                            )
                        trade.ema_exit_state = "CLEANUP_WAIT_API"
                        await self._save_active_state()
                        return
            except Exception as exc:
                trade.real_error = str(exc)[:500]
                await self._save_active_state()
                raise
        if trade.protection_exit_reason in {"STOP_LOSS", "TAKE_PROFIT"}:
            final_reason = trade.protection_exit_reason
        elif keep_protections_until_flat and not market_order_submitted and not position_was_open:
            final_reason = "TP_SL_EXIT_RECONCILED" if trade.protection_state == "ACTIVE" else "EXCHANGE_POSITION_FLAT_RECONCILED"
        else:
            final_reason = reason
        await self._finalize_trade(trade, "CLOSED", exit_price, final_reason)

    _AMBIGUOUS_EXIT_REASONS = frozenset({
        "EXCHANGE_POSITION_FLAT_WS", "EXCHANGE_POSITION_FLAT_RECONCILED",
        "EXTERNAL_CLOSE_RECONCILED", "TP_SL_EXIT_RECONCILED",
    })

    @staticmethod
    def _exit_by_levels(direction: str, price: Any, stop: Any, target: Any) -> str | None:
        try:
            px, sl, tp = Decimal(str(price)), Decimal(str(stop)), Decimal(str(target))
        except (InvalidOperation, TypeError, ValueError):
            return None
        if direction == "LONG":
            return "STOP_LOSS" if px <= sl else "TAKE_PROFIT" if px >= tp else None
        return "STOP_LOSS" if px >= sl else "TAKE_PROFIT" if px <= tp else None

    def _classify_exit_reason(self, trade: Trade, price: Decimal | None, reason: str) -> str:
        """Exchange-detected flat: SL/TP if triggered or price reached it, else manual close."""
        if reason not in self._AMBIGUOUS_EXIT_REASONS:
            return reason
        if str(trade.sl_algo_status or "").upper() in {"TRIGGERED", "FINISHED"}:
            return "STOP_LOSS"
        if str(trade.tp_algo_status or "").upper() in {"TRIGGERED", "FINISHED"}:
            return "TAKE_PROFIT"
        if price is not None and trade.stop_loss is not None and trade.take_profit is not None:
            hit = self._exit_by_levels(trade.direction, price, trade.stop_loss, trade.take_profit)
            if hit:
                return hit
        return "MANUAL_CLOSE_EXCHANGE"

    async def _finalize_trade(self, trade: Trade, result: str, exit_price: Decimal | None, reason: str) -> None:
        # Idempotent terminal transition: WS flat, Algo exit reconciliation, and
        # REST position reconciliation may all report the same close. The first
        # caller marks the object terminal before its first await; later callers exit.
        if trade.status not in {"PENDING", "FILLED"} or any(
            str(row.get("trade_id") or "") == trade.trade_id
            and str(row.get("result") or "").upper() == "CLOSED"
            for row in self.history_records[-1000:]
            if isinstance(row, dict)
        ):
            log.debug("[TRADE] duplicate terminal event ignored | id=%s status=%s reason=%s", trade.trade_id, trade.status, reason)
            return
        if result == "CLOSED":
            reason = self._classify_exit_reason(trade, exit_price, reason)
        trade.status = "CLOSED" if result == "CLOSED" else result
        trade.closed_at = now_utc()
        trade.result = result
        trade.result_reason = reason
        if result == "CLOSED" and exit_price is not None and trade.fill_price is not None:
            trade.exit_price = exit_price
            move = exit_price - trade.fill_price if trade.direction == "LONG" else trade.fill_price - exit_price
            trade.pnl_percent = (move / trade.fill_price * Decimal("100")) if trade.fill_price > 0 else Decimal("0")
            trade.pnl_usdt = move * (trade.quantity or Decimal("0"))
            if not trade.real_enabled:
                trade.pnl_usdt -= (trade.fill_price + exit_price) * (trade.quantity or Decimal("0")) * PAPER_TAKER_FEE
            if trade.initial_risk is not None and trade.initial_risk > 0:
                trade.realized_r = move / trade.initial_risk
            if trade.real_enabled and self._real_equity_baseline is not None:
                # Book a REAL close exactly once against the /real on baseline.
                self._realized_since_baseline += trade.pnl_usdt
        self.active_trades.pop(trade.trade_id, None)
        self._protection_locks.pop(trade.trade_id, None)
        self._entry_attempts.pop(trade.trade_id, None)
        self._entry_retry_after.pop(trade.trade_id, None)
        # The local/exchange ledger must converge immediately after a confirmed
        # terminal order or confirmed flat position; otherwise stale cache rows
        # would count toward active-position MAX or reappear in /trade.
        self._remove_exchange_order_cache(trade)
        if trade.real_enabled and result == "CLOSED":
            # Remove only the closed direction. In Hedge Mode the opposite side
            # of the same symbol may still be a valid live position.
            for position_key, position_row in list(self.exchange_positions.items()):
                if position_key[0] != trade.pair:
                    continue
                amount = position_row.get("_position_amount_decimal")
                direction = self._exchange_position_direction(position_row, amount if isinstance(amount, Decimal) else None)
                if direction == trade.direction:
                    self.exchange_positions.pop(position_key, None)
            self._refresh_real_position_cache(trade.pair)
        record = trade.to_record()
        self.history_records.append(record)
        await self._record_event("POSITION_CLOSED" if result == "CLOSED" else f"ORDER_{result}", trade, reason=reason, exit_price=decimal_to_str(exit_price))
        await self._persist_markdown_trade(record)
        await self._save_active_state()
        if trade.real_enabled and self._real_equity_baseline is not None:
            await self._save_real_guard_checkpoint()
        await self._sync_ws_symbols()
        log.info("[TRADE] %s %s %s reason=%s pnl=%s", result, trade.pair, trade.direction, reason, decimal_to_str(trade.pnl_usdt))
        if result == "CLOSED" and not str(reason).startswith("FORCED_CLOSE"):
            await self.reply(
                f"✅ POSITION CLOSED • {trade.pair} {trade.direction}\n"
                f"TF: {trade.timeframe}\nEntry: {fmt_price(trade.fill_price)}\nExit: {fmt_price(trade.exit_price)}\n"
                f"PnL: {fmt_num(trade.pnl_percent, 2)}% | {fmt_num(trade.pnl_usdt, 4)} USDT\n"
                f"R: {fmt_num(trade.realized_r, 3)}\nReason: {reason}"
            )

    async def _persist_markdown_trade(self, record: dict[str, Any]) -> None:
        lines = [
            f"## {record.get('pair')} {record.get('direction')} — {record.get('result')}",
            f"- Trade ID: `{record.get('trade_id')}`",
            f"- Timeframe: {record.get('timeframe')} | Signal: {record.get('signal')}",
            f"- Entry: {record.get('fill_price')} | Exit: {record.get('exit_price')}",
            f"- PnL: {record.get('pnl_usdt')} USDT ({record.get('pnl_percent')}%) | R: {record.get('realized_r')}",
            f"- Closed: {record.get('closed_at')} | Reason: {record.get('result_reason')}",
            "",
        ]
        addition = "\n".join(lines)
        try:
            async with self._journal_lock:
                local = self._local_path(self.session_history_markdown_path)
                old = local.read_text(encoding="utf-8") if local.exists() else "# Volumatic Trend Trade Journal\n\n"
                journal = (old + addition).encode("utf-8")
                await self._persist_bytes(
                    self.session_history_markdown_path, journal,
                    "volumatic: session trade journal snapshot",
                )
        except Exception as exc:
            log.error("Markdown journal local/outbox persistence gagal; detail tetap ada di session trades.json: %s", exc)

    async def _expire_due_pending(self) -> None:
        now = now_utc()
        for trade in list(self.active_trades.values()):
            if trade.entry_inflight:
                continue
            if trade.real_enabled and trade.status == "PENDING" and trade.real_state == "REAL_PREPARED" and trade.entry_order_created_at is None:
                # No Binance order exists yet. A confirmed M15 entry intent may
                # only be submitted before the next M15 candle closes.
                if trade.entry_window_closes_at and now >= trade.entry_window_closes_at:
                    await self._finalize_trade(trade, "EXPIRED", None, "ENTRY_WINDOW_CLOSED_BEFORE_SUBMIT")
                continue
            if trade.real_enabled and trade.preserve_gtc_after_cooldown:
                # Never touch a live GTC while REST is rate-limited. Once REST
                # recovers, resume normal one-hour expiry handling for bot-tagged
                # orders, including those adopted from the exchange snapshot.
                if self._binance_cooldown_remaining() > 0:
                    continue
                trade.preserve_gtc_after_cooldown = False
                await self._save_active_state()
                log.info("[REAL] %s GTC REST protection cleared; one-hour expiry handling resumed", trade.pair)

            if self._autostop_triggered and self._is_resting_limit(trade):
                await self._cancel_resting_limit(trade, "AUTOSTOP_BEFORE_ENTRY")
                continue

            if trade.status == "PENDING" and now >= trade.expires_at:
                if trade.real_enabled:
                    cooldown_active = self._binance_cooldown_remaining() > 0
                    # A PREPARED order has never been submitted to Binance. Never
                    # turn an expired local intent into a late exchange order.
                    if trade.real_state == "REAL_PREPARED" or not trade.entry_client_order_id:
                        if cooldown_active:
                            continue
                        await self._finalize_trade(
                            trade, "EXPIRED", None, "REAL_ORDER_NEVER_SUBMITTED"
                        )
                        continue
                    order_may_exist = bool(trade.entry_client_order_id)
                    if order_may_exist and cooldown_active:
                        trade.preserve_gtc_after_cooldown = True
                        trade.pending_cancel_reason = "ENTRY_LIMIT_TIMEOUT_1H"
                        trade.real_state = "REAL_GTC_PRESERVED_AFTER_COOLDOWN"
                        trade.real_error = (
                            "Order GTC dibiarkan tanpa perubahan selama Binance REST cooldown. "
                            "Pembatalan karena timeout satu jam akan dilanjutkan begitu REST pulih."
                        )
                        await self._record_event(
                            "ORDER_GTC_PRESERVED_AFTER_API_COOLDOWN", trade,
                            order_status=trade.entry_order_status,
                            expires_at=iso_utc(trade.expires_at), expiry_seconds=ENTRY_ORDER_TTL_SECONDS,
                            ban_until_epoch=BINANCE_COOLDOWN._until_epoch,
                        )
                        await self._save_active_state()
                        log.info("[REAL] GTC preserved | pair=%s | 1h timeout during REST cooldown; order remains on Binance until fill/reversal/cancel", trade.pair)
                        continue
                expiry_reason = (
                    "SIGNAL_TRACE_EXPIRED_4_M15_CANDLES"
                    if trade.strategy_version == volumatic.STRATEGY_VERSION
                    else ("ENTRY_NEXT_M15_OPEN_WINDOW_EXPIRED" if trade.real_intent else "ENTRY_WINDOW_EXPIRED")
                )
                await self._cancel_pending_trade(trade, expiry_reason)

            elif trade.status == "FILLED" and trade.real_enabled and not trade.entry_order_terminal and now >= trade.expires_at:
                cooldown_active = self._binance_cooldown_remaining() > 0
                if cooldown_active:
                    trade.preserve_gtc_after_cooldown = True
                    trade.pending_cancel_reason = "ENTRY_LIMIT_TIMEOUT_1H"
                    trade.real_state = "REAL_PARTIAL_GTC_PRESERVED_AFTER_COOLDOWN"
                    trade.real_error = (
                        "Sisa quantity LIMIT GTC dipertahankan setelah partial fill karena batas satu jam "
                        "terjadi selama Binance REST cooldown."
                    )
                    await self._record_event(
                        "PARTIAL_ENTRY_REMAINDER_GTC_PRESERVED_AFTER_API_COOLDOWN", trade,
                        order_status=trade.entry_order_status,
                        executed_qty=decimal_to_str(trade.entry_executed_qty),
                    )
                    await self._save_active_state()
                else:
                    await self._cancel_real_entry_remainder(trade, "ENTRY_LIMIT_TIMEOUT_1H")

    async def _reconcile_pending_real(self, trade: Trade) -> None:
        if not trade.real_enabled or trade.status != "PENDING" or trade.entry_inflight:
            return
        if self._real_ip_permission_blocked_for_current_route():
            return
        if self._binance_cooldown_remaining() > 0:
            return  # open Binance LIMIT remains untouched; private WS still reports fills.
        if trade.real_state == "REAL_PREPARED":
            # Legacy LIMIT intent that never reached Binance. LIMIT entries no
            # longer exist, so it is discarded instead of being submitted.
            await self._finalize_trade(trade, "EXPIRED", None, "LEGACY_LIMIT_INTENT_DISCARDED")
            return
        if time.monotonic() - trade.last_real_check_monotonic < REAL_PENDING_POLL_SECONDS:
            return
        trade.last_real_check_monotonic = time.monotonic()
        if not (trade.entry_order_id or trade.entry_client_order_id):
            trade.real_error = "REAL order tidak memiliki order ID/client ID."
            trade.real_state = "REAL_CANCEL_UNKNOWN"
            await self._save_active_state()
            return
        try:
            order = await self.real.get_order(
                trade.pair, order_id=trade.entry_order_id,
                client_order_id=trade.entry_client_order_id,
            )
        except BinanceRateLimitError:
            # A shared IP cooldown is not an order failure. Leave the Binance
            # LIMIT untouched and let the user-data stream keep reporting fills.
            raise
        except BinanceAPIError as exc:
            # Crash recovery for the narrow window after REAL_SUBMITTING was
            # persisted but before the POST reached Binance. -2013 means the
            # stable clientOrderId is not present. Reuse that same ID (never mint
            # a second one); if a first POST actually exists, Binance duplicate
            # detection plus the subsequent lookup prevents a second exposure.
            if exc.code == -2013 and trade.real_submit_ambiguous:
                # A missing lookup immediately after a transport/5xx ambiguity is
                # not proof that the POST never arrived. Keep the slot UNKNOWN and
                # retry only the GET lookup on later maintenance passes.
                trade.real_state = "REAL_SUBMIT_UNKNOWN"
                trade.real_error = "ACK submit belum ditemukan pada lookup ini; status UNKNOWN tetap ditahan dan POST tidak diulang."
                await self._save_active_state()
                log.info("[REAL/RECON] %s clientOrderId belum terlihat; lanjut lookup GET berkala tanpa POST ulang.", trade.pair)
                return
            if exc.code == -2013 and trade.preserve_gtc_after_cooldown:
                # This path is for an order that was previously acknowledged by
                # Binance. Do not create a new order after its preserved GTC vanishes.
                trade.entry_order_terminal = True
                trade.preserve_gtc_after_cooldown = False
                trade.real_state = "REAL_ORDER_NOT_FOUND"
                trade.real_error = "Order GTC yang sebelumnya dikenal tidak ditemukan; posisi akan diverifikasi terpisah."
                await self._save_active_state()
                if trade.status == "FILLED":
                    await self._reconcile_filled_real(trade)
                else:
                    await self._finalize_trade(trade, "EXPIRED", None, "PRESERVED_GTC_NOT_FOUND_AFTER_COOLDOWN")
                return
            if (now_utc() >= trade.expires_at and not trade.preserve_gtc_after_cooldown) or trade.real_state == "REAL_CANCEL_UNKNOWN":
                reason = "ENTRY_LIMIT_TIMEOUT_1H" if now_utc() >= trade.expires_at else "RETRY_CANCEL_UNKNOWN"
                await self._cancel_pending_trade(trade, reason)
                return
            raise
        except Exception:
            if (now_utc() >= trade.expires_at and not trade.preserve_gtc_after_cooldown) or trade.real_state == "REAL_CANCEL_UNKNOWN":
                reason = "ENTRY_LIMIT_TIMEOUT_1H" if now_utc() >= trade.expires_at else "RETRY_CANCEL_UNKNOWN"
                await self._cancel_pending_trade(trade, reason)
                return
            raise
        status = str(order.get("status") or "UNKNOWN").upper()
        trade.entry_order_status = status
        executed = Decimal(str(order.get("executedQty") or "0"))
        trade.entry_executed_qty = executed
        if status == "FILLED":
            trade.entry_order_terminal = True
            if executed > 0:
                trade.quantity = executed
            await self._mark_filled(
                trade, self._order_fill_price(order, trade.entry), "BINANCE_POLL",
                filled_at=self._exchange_event_time(order),
            )
            trade.real_state = "REAL_FILLED"
            await self._save_active_state()
        elif status == "PARTIALLY_FILLED":
            # The filled amount is live exposure. Normally cancel the remaining
            # LIMIT at one-hour entry timeout/reversal; if that expiry occurred during
            # a REST IP ban, preserve the GTC remainder until fill/reversal/manual cancel.
            trade.entry_order_terminal = False
            if executed > 0:
                trade.quantity = executed
                await self._mark_filled(
                    trade, self._order_fill_price(order, trade.entry), "BINANCE_POLL_PARTIAL",
                    filled_at=self._exchange_event_time(order),
                )
            trade.real_state = "REAL_PARTIALLY_FILLED"
            await self._save_active_state()
        elif status in {"NEW", "UNKNOWN"} and (
            (now_utc() >= trade.expires_at and not trade.preserve_gtc_after_cooldown)
            or trade.real_state == "REAL_CANCEL_UNKNOWN"
        ):
            # Retry a failed manual/expiry cancellation until Binance confirms
            # a terminal order state. An ambiguous submit blocks new entries until reconciled.
            reason = "ENTRY_LIMIT_TIMEOUT_1H" if now_utc() >= trade.expires_at else "RETRY_CANCEL_UNKNOWN"
            await self._cancel_pending_trade(trade, reason)
        elif status in {"CANCELED", "EXPIRED", "REJECTED"}:
            executed = Decimal(str(order.get("executedQty") or "0"))
            if executed > 0:
                trade.quantity = executed
                await self._mark_filled(
                    trade, self._order_fill_price(order, trade.entry), "BINANCE_TERMINAL_PARTIAL_FILL",
                    filled_at=self._exchange_event_time(order),
                )
            else:
                await self._finalize_trade(
                    trade, "EXPIRED" if status == "EXPIRED" else "CANCELED",
                    None, f"BINANCE_{status}",
                )
        elif now_utc() >= trade.expires_at and not trade.preserve_gtc_after_cooldown:
            await self._cancel_pending_trade(trade, "ENTRY_LIMIT_TIMEOUT_1H")

    async def _sync_real_entry_remainder(self, trade: Trade) -> None:
        """Refresh cumulative fill/status for a still-open entry LIMIT.

        This is important when User Data WS disconnected during an IP ban: after
        REST recovers, reconciliation can discover additional fills or that the
        remaining GTC order became terminal without inventing/canceling exposure.
        """
        if trade.entry_order_terminal or not (trade.entry_order_id or trade.entry_client_order_id):
            return
        try:
            order = await self.real.get_order(
                trade.pair, order_id=trade.entry_order_id,
                client_order_id=trade.entry_client_order_id,
            )
        except BinanceAPIError as exc:
            if exc.code == -2013 and trade.real_submit_ambiguous:
                trade.real_state = "REAL_SUBMIT_UNKNOWN"
                trade.real_error = "Order submit ambigu belum ditemukan; tetap UNKNOWN dan tidak dibuat ulang."
                await self._save_active_state()
                return
            if exc.code == -2013 and trade.preserve_gtc_after_cooldown:
                trade.entry_order_terminal = True
                trade.preserve_gtc_after_cooldown = False
                trade.real_error = "GTC yang dipertahankan tidak ditemukan lagi di Binance; lanjut verifikasi posisi."
                await self._record_event("PRESERVED_GTC_ORDER_NOT_FOUND", trade, error=str(exc)[:300])
                await self._save_active_state()
                return
            raise

        status = str(order.get("status") or "UNKNOWN").upper()
        executed = Decimal(str(order.get("executedQty") or "0"))
        previous_executed = trade.entry_executed_qty or Decimal("0")
        trade.entry_order_status = status
        trade.entry_executed_qty = executed
        if order.get("orderId") is not None:
            trade.entry_order_id = int(order["orderId"])
        terminal = status in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}
        trade.entry_order_terminal = terminal

        if executed > 0:
            avg = self._order_fill_price(order, trade.fill_price or trade.entry)
            trade.quantity = executed
            # A REST reconciliation can discover additional GTC fills while the
            # private stream was disconnected. Route every cumulative-size/avg-price
            # change through _mark_filled so the fixed Supertrend SL remains intact
            # and the TP is revalidated against the new cumulative average using the trade's saved RR band.
            if trade.status != "FILLED" or executed != previous_executed or avg != (trade.fill_price or trade.entry):
                await self._mark_filled(
                    trade, avg, "BINANCE_REST_CUMULATIVE_FILL_RECONCILIATION",
                    filled_at=self._exchange_event_time(order),
                )
            else:
                trade.fill_price = avg
                trade.actual_notional = executed * avg
                trade.margin_usdt = trade.actual_notional / Decimal(max(1, trade.leverage))
            if executed != previous_executed or status != "PARTIALLY_FILLED":
                await self._record_event(
                    "ENTRY_REMAINDER_RECONCILED", trade,
                    order_status=status,
                    previous_executed_qty=decimal_to_str(previous_executed),
                    executed_qty=decimal_to_str(executed),
                    average_price=decimal_to_str(avg),
                )
        elif terminal and trade.status == "PENDING":
            await self._finalize_trade(
                trade, "EXPIRED" if status in {"EXPIRED", "EXPIRED_IN_MATCH"} else "CANCELED",
                None, f"BINANCE_ENTRY_{status}_WITHOUT_FILL",
            )
            return

        if terminal:
            trade.pending_cancel_reason = None
            if status == "FILLED":
                trade.real_state = "REAL_FILLED"
            else:
                trade.real_state = "REAL_PARTIAL_TERMINAL" if executed > 0 else f"REAL_{status}"
        else:
            trade.real_state = "REAL_PARTIALLY_FILLED" if executed > 0 else "REAL_PENDING"
        await self._save_active_state()

    async def _reconcile_filled_real(self, trade: Trade) -> None:
        if not trade.real_enabled or trade.status != "FILLED":
            return
        if self._real_ip_permission_blocked_for_current_route():
            return
        if self._binance_cooldown_remaining() > 0:
            return
        mirror_fail_safe_pending = bool(
            trade.mirror_trade and trade.protection_state == "INVALID_RISK"
            and trade.ema_exit_reason == "MIRROR_BRACKET_INVALID_AFTER_FILL"
        )
        if trade.ema_exit_state in {"EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN"} and not mirror_fail_safe_pending:
            trigger_close_ms = int(trade.ema_exit_trigger_close_ms or 0)
            m5_bar_ready = bool(trigger_close_ms and self._m5_last_closed_end_ms.get(trade.pair, 0) >= trigger_close_ms)
            if trade.ema_exit_state != "EXIT_PENDING" or m5_bar_ready:
                await self._process_ema_exit_real(trade)
                if trade.status != "FILLED" or trade.ema_exit_state in {"EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN", "CLEANUP_WAIT_API"}:
                    return
        if trade.protection_state == "CANCEL_WAIT_API":
            if trade.ema_exit_state == "CLEANUP_WAIT_API":
                now_mono = time.monotonic()
                if now_mono - self._ema_exit_close_last_check.get(trade.trade_id, 0.0) < EMA_EXIT_RECONCILE_SECONDS:
                    return
                self._ema_exit_close_last_check[trade.trade_id] = now_mono
            remaining_now = await self.real.get_position(trade.pair, trade.entry_side)
            if remaining_now is None:
                keep = "SL" if trade.protection_exit_reason == "STOP_LOSS" else "TP" if trade.protection_exit_reason == "TAKE_PROFIT" else None
                if await self._cancel_real_protections(trade, keep_triggered=keep):
                    price = self._current_price(trade.pair) or trade.fill_price or trade.entry
                    reason = trade.protection_exit_reason or "EXCHANGE_POSITION_FLAT_WS"
                    await self._finalize_trade(trade, "CLOSED", price, reason)
                return
            # Position still exists. Rebuild any protection that had to be canceled
            # for a manual close that did not reach the exchange.
            trade.protection_state = "PARTIAL"
            await self._save_active_state()
        if trade.pending_cancel_reason == "PROTECTION_EXIT_CANCEL_ENTRY_REMAINDER" and not trade.entry_order_terminal:
            await self._cancel_real_entry_remainder(trade, "PROTECTION_EXIT_CANCEL_ENTRY_REMAINDER")
            if trade.status != "FILLED":
                return
        if (not trade.entry_order_terminal and trade.expires_at <= now_utc()
                and not trade.preserve_gtc_after_cooldown):
            await self._cancel_real_entry_remainder(trade, trade.pending_cancel_reason or "ENTRY_LIMIT_TIMEOUT_1H")
            if trade.status != "FILLED":
                return
        ws_covered = (
            self.user_ws.status == "LIVE" and trade.protection_state == "ACTIVE"
            and trade.entry_order_terminal and not trade.trailing_replace_phase
            and not trade.trailing_pending_algo_client_id
        )
        reconcile_interval = REAL_RECONCILE_WS_COVERED_SECONDS if ws_covered else REAL_RECONCILE_INTERVAL_SECONDS
        if time.monotonic() - trade.last_real_check_monotonic < reconcile_interval:
            return
        trade.last_real_check_monotonic = time.monotonic()

        # A late/partial GTC preserved during a REST ban is not canceled while
        # the ban is active. The maintenance loop queues/resumes the timeout cancel
        # immediately after REST recovers.
        if trade.preserve_gtc_after_cooldown and not trade.entry_order_terminal:
            if time.monotonic() - trade.last_real_order_status_check >= REAL_PENDING_POLL_SECONDS:
                trade.last_real_order_status_check = time.monotonic()
                await self._sync_real_entry_remainder(trade)
                if trade.status != "FILLED":
                    return
                if not trade.entry_order_terminal and trade.entry_order_status in {"NEW", "PARTIALLY_FILLED", "UNKNOWN"}:
                    # It is intentionally still a live GTC. A missing position
                    # snapshot must not cause a cancel that violates preservation.
                    position = await self.real.get_position(trade.pair, trade.entry_side)
                    if position is None:
                        return

        position = await self.real.get_position(trade.pair, trade.entry_side)
        if position is None:
            # Give the exchange a brief settlement window after a WS fill before
            # treating a temporarily invisible position as externally closed.
            if trade.filled_at and (now_utc() - trade.filled_at).total_seconds() < REAL_POSITION_SETTLE_SECONDS:
                return
            if not trade.entry_order_terminal:
                if trade.preserve_gtc_after_cooldown and trade.pending_cancel_reason != "ENTRY_LIMIT_TIMEOUT_1H":
                    # A preserved/adopted live GTC is still allowed to fill; do not
                    # remove it only because the position endpoint is momentarily flat.
                    return
                await self._cancel_real_entry_remainder(
                    trade, "EXTERNAL_POSITION_MISSING_CANCEL_ENTRY_REMAINDER"
                )
            # get_position() is direction-aware (LONG/SHORT or signed BOTH). An
            # opposite-side position on the same symbol must not keep this ledger alive.
            price = self._current_price(trade.pair) or trade.fill_price or trade.entry
            log.warning("[REAL] %s %s exposure hilang di Binance; menutup ledger untuk arah ini.", trade.pair, trade.direction)
            reason = trade.protection_exit_reason or ("TP_SL_EXIT_RECONCILED" if trade.protection_state == "ACTIVE" else "EXTERNAL_CLOSE_RECONCILED")
            if not await self._cancel_real_protections(trade, keep_triggered=("SL" if reason == "STOP_LOSS" else "TP" if reason == "TAKE_PROFIT" else None)):
                trade.protection_exit_reason = reason
                return
            await self._finalize_trade(trade, "CLOSED", price, reason)
            return

        if mirror_fail_safe_pending:
            # The exact Binance side is now confirmed open. Close the exposure
            # rather than leave it unprotected when MARKET slippage invalidated
            # the immutable mirrored bracket. The close helper cancels any entry
            # remainder and reconciles its client ID without duplicate POSTs.
            await self._process_ema_exit_real(trade)
            if trade.status != "FILLED" or trade.ema_exit_state in {
                "EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN", "CLEANUP_WAIT_API"
            }:
                return

        # Exchange-adopted positions have no trustworthy local initial-risk
        # snapshot. Adopt their live Algo Orders, then leave them exchange-managed.
        if trade.exchange_adopted:
            if (
                not trade.exchange_algo_sync_complete
                or time.monotonic() - self._exchange_algo_sync_at.get(trade.pair, 0.0) >= 30.0
            ):
                await self._sync_exchange_algo_protection(trade)
        if trade.trailing_replace_phase or trade.trailing_pending_algo_client_id:
            if not await self._resolve_pending_trailing_stop(trade):
                return
        if trade.exchange_adopted:
            return

        # The exact side is confirmed open. Only now may we install protection or
        # warn that the confirmed live position has an invalid Supertrend risk level.
        if trade.protection_state == "INVALID_RISK":
            if not trade.protection_warning_sent:
                trade.protection_warning_sent = True
                await self._save_active_state()
                await self.reply(
                    f"🚨 PROTEKSI BELUM BISA DIPASANG • {trade.pair} {trade.direction}\n"
                    f"Fill: {fmt_price(trade.fill_price)} • Fixed SL: {fmt_price(trade.stop_loss or trade.reference_sl)} • Fixed TP: {fmt_price(trade.take_profit)}\n"
                    "Fill aktual sudah berada di luar bracket mirror; proteksi otomatis tidak dapat dipasang. Periksa dan amankan exposure LIVE segera."
                )
        elif trade.protection_state not in {"ACTIVE", "ERROR_REJECTED", "TRAILING_REPLACE_PENDING", NO_SLTP} and not trade.trailing_replace_phase:
            try:
                # Give the first exchange SL/TP installation attempt priority.
                # EMA history warm-up is scheduled in finally, never ahead of it.
                await self._ensure_real_protection(trade)
            finally:
                if (
                    trade.status == "FILLED" and not trade.exchange_adopted
                    and trade.ema_exit_state in {"UNINITIALIZED", "WAITING_API", "INIT_RETRY", "BACKFILL_PENDING"}
                ):
                    self._schedule_ema_exit_initialization(trade)
                    await self._sync_ws_symbols()

        if (
            trade.status == "FILLED"
            and trade.protection_state in {"ACTIVE", "PARTIAL", "INVALID_RISK", "ERROR_REJECTED"}
            and trade.ema_exit_state in {"UNINITIALIZED", "WAITING_API", "INIT_RETRY", "BACKFILL_PENDING"}
        ):
            self._schedule_ema_exit_initialization(trade)
            await self._sync_ws_symbols()

    async def _reconcile_restored_trades(self) -> None:
        if self._binance_cooldown_remaining() > 0:
            log.info("[RECOVERY] REST reconciliation ditunda selama Binance cooldown; local state dan User WS tetap aktif.")
            return
        for trade in list(self.active_trades.values()):
            if trade.real_enabled:
                try:
                    if trade.status == "PENDING":
                        if trade.real_state == "REAL_SUBMITTING":
                            trade.real_submit_ambiguous = True
                            trade.real_state = "REAL_SUBMIT_UNKNOWN"
                            trade.real_error = "Proses berhenti saat submit; status dipulihkan sebagai UNKNOWN dan hanya lookup clientOrderId."
                            await self._save_active_state()
                        if trade.real_state == "REAL_PREPARED":
                            await self._finalize_trade(trade, "EXPIRED", None, "LEGACY_LIMIT_INTENT_DISCARDED")
                            continue
                        try:
                            order = await self.real.get_order(
                                trade.pair, order_id=trade.entry_order_id,
                                client_order_id=trade.entry_client_order_id,
                            )
                        except BinanceAPIError as exc:
                            if exc.code == -2013 and (
                                trade.real_submit_ambiguous
                                or trade.real_state in {"REAL_SUBMITTING", "REAL_SUBMIT_UNKNOWN"}
                            ):
                                # A process may have died between POST and response.
                                # Never infer "not submitted" from one missing lookup;
                                # never POST again with a possibly-live clientOrderId.
                                trade.real_submit_ambiguous = True
                                trade.real_state = "REAL_SUBMIT_UNKNOWN"
                                trade.real_error = (
                                    "Startup lookup belum menemukan clientOrderId; POST tidak diulang. "
                                    "Order harus direkonsiliasi berkala atau diverifikasi manual di Binance."
                                )
                                await self._save_active_state()
                                log.info(
                                    "[REAL] startup submit remains UNKNOWN | pair=%s | clientOrderId=%s | lookup-only",
                                    trade.pair, trade.entry_client_order_id,
                                )
                                continue
                            if exc.code == -2013 and trade.preserve_gtc_after_cooldown:
                                if trade.status == "FILLED":
                                    trade.entry_order_terminal = True
                                    trade.preserve_gtc_after_cooldown = False
                                    trade.real_state = "REAL_ORDER_NOT_FOUND"
                                    trade.real_error = "GTC tidak ditemukan; posisi terisi akan diverifikasi terpisah."
                                    await self._save_active_state()
                                else:
                                    await self._finalize_trade(
                                        trade, "EXPIRED", None,
                                        "STARTUP_PRESERVED_GTC_NOT_FOUND_AFTER_COOLDOWN",
                                    )
                                continue
                            raise
                        status = str(order.get("status") or "UNKNOWN").upper()
                        executed = Decimal(str(order.get("executedQty") or "0"))
                        trade.entry_order_status = status
                        trade.entry_executed_qty = executed
                        if order.get("orderId") is not None:
                            trade.entry_order_id = int(order["orderId"])
                        if status in {"FILLED", "PARTIALLY_FILLED"} and executed > 0:
                            trade.real_submit_ambiguous = False
                            trade.entry_order_terminal = status == "FILLED"
                            await self._mark_filled(
                                trade, self._order_fill_price(order, trade.entry),
                                "STARTUP_RECONCILIATION" if status == "FILLED" else "STARTUP_PARTIAL_FILL_RECONCILIATION",
                                filled_at=self._exchange_event_time(order),
                            )
                            trade.real_state = "REAL_FILLED" if status == "FILLED" else "REAL_PARTIALLY_FILLED"
                            await self._save_active_state()
                        elif status == "NEW":
                            trade.real_submit_ambiguous = False
                            trade.entry_order_terminal = False
                            trade.real_state = "REAL_PENDING"
                            trade.real_error = None
                            await self._save_active_state()
                        elif status in {"CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}:
                            trade.real_submit_ambiguous = False
                            if executed > 0:
                                trade.entry_order_terminal = True
                                await self._mark_filled(
                                    trade, self._order_fill_price(order, trade.entry),
                                    "STARTUP_TERMINAL_PARTIAL_FILL_RECONCILIATION",
                                    filled_at=self._exchange_event_time(order),
                                )
                            else:
                                await self._finalize_trade(
                                    trade, "EXPIRED" if status.startswith("EXPIRED") else "CANCELED",
                                    None, f"STARTUP_{status}",
                                )
                        else:
                            # Unknown exchange state is retained; do not free max slot.
                            trade.real_submit_ambiguous = True
                            trade.real_state = "REAL_SUBMIT_UNKNOWN"
                            trade.real_error = f"Startup order status belum dikenal: {status}"
                            await self._save_active_state()
                    elif trade.status == "FILLED":
                        position = await self.real.get_position(trade.pair, trade.entry_side)
                        if position is None:
                            remaining = await self.real.get_positions(trade.pair)
                            if not remaining:
                                trade.real_error = "Posisi ledger tidak ditemukan di Binance; cek manual sebelum trading pair ini."
                                log.error("[RECOVERY] %s: %s", trade.pair, trade.real_error)
                except BinanceRateLimitError as exc:
                    trade.real_error = str(exc)[:500]
                    self._was_in_binance_cooldown = True
                    await self._notify_binance_cooldown(exc, source="STARTUP RECONCILIATION", symbol=trade.pair)
                    log.info("[RECOVERY] reconciliation dijeda oleh rate governor | pair=%s", trade.pair)
                    break
                except BinanceAPIError as exc:
                    trade.real_error = str(exc)[:500]
                    if exc.code == -2015:
                        await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                        break
                    log.exception("[RECOVERY] reconcile %s gagal.", trade.pair)
                except Exception as exc:
                    trade.real_error = str(exc)[:500]
                    log.exception("[RECOVERY] reconcile %s gagal.", trade.pair)
        await self._save_active_state()

    async def _maintenance_loop(self) -> None:
        """Serialized recovery loop: never poll REST during an IP cooldown."""
        while self._running:
            try:
                real_route_needed = self.real_mode or any(
                    trade.real_enabled and trade.status in {"PENDING", "FILLED"}
                    for trade in self.active_trades.values()
                )
                if real_route_needed:
                    PROXY_MANAGER.tick()  # REAL lane only when REAL mode/exposure needs it
                # Local-only guard runs even while Binance REST is rate-limited.
                await self._autostop_check()
                await self._check_stop_balance()
                cooldown = self._binance_cooldown_remaining()
                if cooldown > 0:
                    self._was_in_binance_cooldown = True
                    self._rest_recovery_active = True
                    await self._sync_cooldown_marker_to_github()
                    # Local PAPER expiration still happens. REAL orders are left
                    # untouched on Binance; WS events continue updating the ledger.
                    await self._expire_due_pending()
                    await asyncio.sleep(min(10.0, max(2.0, cooldown)))
                    continue

                if self._was_in_binance_cooldown:
                    self._rest_recovery_active = True
                    self._scan_trigger_now = False
                    await self._sync_cooldown_marker_to_github()
                    # Retain warm symbol metadata after recovery. Do not wake the
                    # scanner here: maintenance must first reconcile live REAL
                    # trades and drain at most one deferred command per pass.
                    self._last_universe_refresh = (
                        time.monotonic() if self.symbols else 0.0
                    )
                    now_mono = time.monotonic()
                    if now_mono - self._last_api_recovery_notice >= BINANCE_RECOVERY_NOTICE_INTERVAL_SECONDS:
                        self._last_api_recovery_notice = now_mono
                        await self._notify_binance_recovered()
                    self._was_in_binance_cooldown = False
                    log.info("[BINANCE] REST restored; recovery queue started.")

                # Reconnect private stream after cooldown if it was unable to
                # obtain a listenKey at startup. If an existing listenKey is
                # valid, this starts/reuses the socket without another REST call.
                needs_private_stream = self.real_mode or any(
                    t.real_enabled and t.status in {"PENDING", "FILLED"}
                    for t in self.active_trades.values()
                )
                if (
                    needs_private_stream
                    and self.user_ws.status == "OFFLINE"
                    and not self._real_route_waiting_user
                    and not self._real_ip_permission_blocked_for_current_route()
                ):
                    if time.monotonic() - self._last_user_stream_start_attempt >= 15.0:
                        self._last_user_stream_start_attempt = time.monotonic()
                        try:
                            await self.user_ws.start()
                        except BinanceRateLimitError:
                            await asyncio.sleep(2.0)
                            continue
                        except BinanceAPIError as exc:
                            if exc.code == -2015:
                                await self._mark_real_ip_permission_blocked(exc)
                            else:
                                log.warning("[USER WS] start/reconnect ditunda: %s", exc)
                        except Exception:
                            log.exception("[USER WS] start/reconnect ditunda")

                # Account Guard uses a one-time /real on wallet baseline, then local
                # realized PnL + live floating PnL. No periodic wallet-balance REST poll.

                # Commands are FIFO and only one API-dependent command per pass. /real off
                # remains immediate and can cancel a queued /real on.
                await self._process_deferred_commands()

                # Refresh universe only when scanner needs it. ExchangeInfo is
                # cached for one hour; no forced repeat on every recovery pass.
                if self.scan_enabled and (not self.symbols or time.monotonic() - self._last_universe_refresh > UNIVERSE_REFRESH_SECONDS):
                    if time.monotonic() - self._last_exchange_info_retry >= 30.0:
                        self._last_exchange_info_retry = time.monotonic()
                        try:
                            await self._universe()
                        except BinanceRateLimitError as exc:
                            self._was_in_binance_cooldown = True
                            await self._notify_binance_cooldown(exc, source="UNIVERSE REFRESH")
                            await asyncio.sleep(2.0)
                            continue
                        except Exception as exc:
                            log.warning("[UNIVERSE] refresh belum berhasil; retry bertahap: %s", exc)

                await self._expire_due_pending()
                transport_failure_seen = False
                for trade in list(self.active_trades.values()):
                    if self._real_route_waiting_user and trade.real_enabled:
                        continue
                    if self._binance_cooldown_remaining() > 0:
                        break
                    if trade.status == "FILLED" and trade.ema_exit_state in {"UNINITIALIZED", "WAITING_API", "INIT_RETRY", "BACKFILL_PENDING"}:
                        self._schedule_ema_exit_initialization(trade)
                    if trade.real_enabled and trade.status == "PENDING":
                        try:
                            await self._reconcile_pending_real(trade)
                        except BinanceRateLimitError as exc:
                            self._was_in_binance_cooldown = True
                            await self._notify_binance_cooldown(exc, source="ORDER RECONCILIATION", symbol=trade.pair)
                            break
                        except BinanceAPIError as exc:
                            if exc.code == -2015:
                                await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                                break
                            self._log_real_sync_failure("pending sync", trade.pair, exc)
                            if self._is_binance_transport_failure(exc):
                                transport_failure_seen = True
                                break
                        except Exception as exc:
                            self._log_real_sync_failure("pending sync", trade.pair, exc)
                            if self._is_binance_transport_failure(exc):
                                transport_failure_seen = True
                                break
                    elif trade.real_enabled and trade.status == "FILLED":
                        try:
                            await self._reconcile_filled_real(trade)
                        except BinanceRateLimitError as exc:
                            self._was_in_binance_cooldown = True
                            await self._notify_binance_cooldown(exc, source="POSITION RECONCILIATION", symbol=trade.pair)
                            break
                        except BinanceAPIError as exc:
                            if exc.code == -2015:
                                await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                                break
                            self._log_real_sync_failure("position sync", trade.pair, exc)
                            if self._is_binance_transport_failure(exc):
                                transport_failure_seen = True
                                break
                        except Exception as exc:
                            self._log_real_sync_failure("position sync", trade.pair, exc)
                            if self._is_binance_transport_failure(exc):
                                transport_failure_seen = True
                                break

                if transport_failure_seen:
                    # One failed symbol is enough to stop this pass. Repeating
                    # the same 10s timeout for every position only delays failover.
                    await asyncio.sleep(2.0)
                    continue

                if self._binance_cooldown_remaining() <= 0:
                    if not self._real_route_waiting_user and not self._real_ip_permission_blocked_for_current_route():
                        await self._retry_signals()
                    await self._monitor_active_positions()

                # Recovery has now had one complete serialized maintenance pass.
                # Release scanner only if no request in that pass re-triggered a ban.
                if self._rest_recovery_active and self._binance_cooldown_remaining() <= 0:
                    self._rest_recovery_active = False
                    if self.scan_enabled and not self._autostop_triggered:
                        self._scan_trigger_now = True
                    log.info("[BINANCE] post-cooldown reconciliation pass complete; scanner gate released.")
                await asyncio.sleep(MAINTENANCE_POLL_SECONDS)
            except asyncio.CancelledError:
                break
            except BinanceRateLimitError as exc:
                self._was_in_binance_cooldown = True
                await self._notify_binance_cooldown(exc, source="MAINTENANCE")
                log.info("[MAINTENANCE] REST maintenance paused by shared rate governor.")
                await asyncio.sleep(3.0)
            except Exception as exc:
                # Include the exception message in the Telegram-forwarded log
                # record so a future maintenance failure is diagnosable without
                # SSH access; the full traceback remains in Render logs.
                log.exception("[MAINTENANCE] loop error: %s", exc)
                await asyncio.sleep(3)

    def _kline_history_limit(
        self, trend_length: int | None = None, supertrend_atr_length: int | None = None
    ) -> int:
        """M15 history sized for Volumatic EMA-SWMA and configured Supertrend warm-up."""
        length = volumatic.normalize_trend_length(
            self.trend_length if trend_length is None else trend_length
        )
        atr_length = volumatic.normalize_supertrend_atr_length(
            self.supertrend_atr_length if supertrend_atr_length is None else supertrend_atr_length
        )
        needed = max(KLINE_HISTORY, atr_length + 20, length * 4 + 12)
        return min(1500, int(needed))

    def _h4_ema_history_limit(self, ema_config: Any = None) -> int:
        selected = volumatic.normalize_ema_filter_length(
            self.ema_filter_length if ema_config is None else ema_config
        )
        periods = max(selected) if isinstance(selected, tuple) else (selected or 1)
        return min(1500, max(100, int(periods) * 4 + 12))

    def _log_real_sync_failure(self, phase: str, symbol: str, exc: Exception) -> None:
        """Rate-limit repeated reconciliation warnings forwarded to Telegram."""
        message = str(exc)[:400]
        is_transport = (
            isinstance(exc, BinanceAPIError) and exc.status_code is None
        ) or "transport error" in message.lower() or "read timed out" in message.lower()
        key = "transport" if is_transport else f"{phase}:{symbol}:{getattr(exc, 'endpoint', '')}"
        now = time.monotonic()
        last = self._position_sync_warning_at.get(key, 0.0)
        if now - last < (60.0 if is_transport else 120.0):
            self._position_sync_warning_suppressed[key] = self._position_sync_warning_suppressed.get(key, 0) + 1
            return
        suppressed = self._position_sync_warning_suppressed.pop(key, 0)
        self._position_sync_warning_at[key] = now
        suffix = f" | {suppressed} pesan berulang disatukan" if suppressed else ""
        if is_transport:
            log.warning("[REAL] %s %s gagal (transport; timeout posisi %ss): %s%s",
                        phase, symbol, BINANCE_POSITION_SYNC_TIMEOUT_SECONDS, message, suffix)
        else:
            log.warning("[REAL] %s %s gagal: %s%s", phase, symbol, message, suffix)

    @staticmethod
    def _is_binance_transport_failure(exc: Exception) -> bool:
        message = str(exc).lower()
        return (
            (isinstance(exc, BinanceAPIError) and exc.status_code is None)
            or "transport error" in message
            or "read timed out" in message
            or "connection timed out" in message
        )

    async def _cancel_opposite_signal_trace(self, symbol: str, bubble: dict[str, Any]) -> None:
        """Cancel only an unfilled local trace when a newer opposite bubble forms."""
        pair = normalize_symbol(symbol)
        direction = str(bubble.get("direction") or "").upper()
        bubble_time_ms = int(bubble.get("bubble_time_ms") or 0)
        if not pair or direction not in {"LONG", "SHORT"} or bubble_time_ms <= 0:
            return
        for trade in list(self.active_trades.values()):
            if (
                trade.pair != pair
                or trade.timeframe != SIGNAL_TF
                or trade.status != "PENDING"
                or (trade.signal_direction or ("LONG" if trade.signal == "BLUE" else "SHORT")) == direction
                or trade.entry_inflight
                or trade.exchange_adopted
                or (not trade.real_enabled and bool(trade.entry_order_id or trade.entry_client_order_id))
            ):
                continue
            old_bubble_time = trade.bubble_time or (
                trade.signal_time - timedelta(milliseconds=SIGNAL_MS)
            )
            old_bubble_ms = int(old_bubble_time.timestamp() * 1000)
            expiry_ms = int(trade.expires_at.timestamp() * 1000)
            if bubble_time_ms <= old_bubble_ms or bubble_time_ms >= expiry_ms:
                continue  # only an opposite bubble formed inside the trace's own one-hour window cancels it
            if trade.real_enabled:
                await self._cancel_resting_limit(trade, "SIGNAL_TRACE_OPPOSITE_BUBBLE")
                if trade.status == "PENDING":
                    continue
            else:
                await self._cancel_pending_trade(trade, "SIGNAL_TRACE_OPPOSITE_BUBBLE")
            await self._record_event(
                "SIGNAL_TRACE_CANCELED_OPPOSITE_BUBBLE", None, pair=pair,
                old_direction=(trade.signal_direction or ("LONG" if trade.signal == "BLUE" else "SHORT")), new_direction=direction,
                old_bubble_time_ms=old_bubble_ms, new_bubble_time_ms=bubble_time_ms,
                reason="A confirmed opposite M15 bubble appeared before the trace's one-hour expiry.",
            )
            log.info(
                "[SIGNAL TRACE] %s %s dibatalkan oleh bubble lawan %s | umur trace %.1f menit",
                pair, (trade.signal_direction or ("LONG" if trade.signal == "BLUE" else "SHORT")), direction,
                max(0.0, (bubble_time_ms - old_bubble_ms) / 60_000.0),
            )

    async def _exit_on_opposite_bubble(self, symbol: str, bubble: dict[str, Any]) -> None:
        """Force-close filled positions when an opposite bubble is confirmed after fill."""
        pair = normalize_symbol(symbol)
        direction = str(bubble.get("direction") or "").upper()
        confirm_ms = int(bubble.get("confirmation_time_ms") or 0)
        if not pair or direction not in {"LONG", "SHORT"} or confirm_ms <= 0:
            return
        victims = [
            t for t in self.active_trades.values()
            if t.pair == pair and t.status == "FILLED" and t.timeframe == SIGNAL_TF
            and t.strategy_version == volumatic.STRATEGY_VERSION and t.direction != direction
            and int((t.filled_at or t.created_at).timestamp() * 1000) < confirm_ms
        ]
        if victims:
            await self._forced_close_all(
                "BUBBLE_EXIT", trades=victims,
                detail=f"{pair} bubble {bubble.get('tf', SIGNAL_TF)} {'BLUE' if direction == 'LONG' else 'RED'} berlawanan terkonfirmasi",
            )

    async def _replay_legacy_m15_forced_exits(self, symbol: str, closed_candles: np.ndarray) -> None:
        """Compatibility-only replay for persisted pre-v2.4.0 positions."""
        pair = normalize_symbol(symbol)
        legacy = [
            trade for trade in self.active_trades.values()
            if trade.pair == pair and trade.timeframe == SIGNAL_TF
            and trade.status == "FILLED"
            and trade.strategy_version != volumatic.STRATEGY_VERSION
            and trade.ema_exit_state not in {
                "EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY",
                "CLOSE_UNKNOWN", "CLEANUP_WAIT_API", "SUPERSEDED_BY_PROTECTION",
            }
        ]
        if not legacy:
            return
        for trade in legacy:
            filled_ms = int((trade.filled_at or trade.created_at).timestamp() * 1000)
            try:
                event = volumatic.find_m15_forced_exit(
                    closed_candles,
                    direction=trade.direction,
                    filled_at_ms=filled_ms,
                    trend_length=max(1, int(trade.trend_length or 100)),
                    threshold_pct=0.075,
                )
            except Exception as exc:
                log.warning("[MIGRATION] legacy M15 exit replay failed | %s | %s", pair, exc)
                continue
            if event is None:
                continue
            event_open = int(event.get("open_time_ms") or 0)
            if event_open <= int(trade.ema_exit_last_open_ms or 0):
                continue
            trade.ema_exit_last_open_ms = event_open
            close_ms = int(event.get("close_time_ms") or 0)
            close_price = self._safe_decimal(event.get("close_price"))
            if close_ms <= 0 or close_price <= 0:
                continue
            await self._queue_m15_forced_exit(
                trade, close_ms, close_price, str(event.get("reason") or "LEGACY_M15_FORCED_EXIT")
            )

    async def _refresh_signal_trace_state(self, symbol: str, closed_candles: np.ndarray, trend_length: int | None = None) -> None:
        """Seed Pine-compatible M15 bubble state and replay opposite markers for waiting traces."""
        pair = normalize_symbol(symbol)
        if not pair or not isinstance(closed_candles, np.ndarray) or not closed_candles.size:
            return
        pending_traces = [
            trade for trade in self.active_trades.values()
            if trade.pair == pair and trade.timeframe == SIGNAL_TF
            and trade.status == "PENDING" and not trade.entry_inflight
            and trade.strategy_version == volumatic.STRATEGY_VERSION
        ]
        if pending_traces:
            oldest_checkpoint = min(
                int((trade.bubble_time or trade.signal_time).timestamp() * 1000)
                for trade in pending_traces
            )
            for bubble in volumatic.confirmed_bubble_events_since(
                closed_candles,
                after_open_time_ms=oldest_checkpoint,
                trend_length=self.trend_length,
                interval_ms=SIGNAL_MS,
            ):
                await self._cancel_opposite_signal_trace(pair, bubble)

        state = volumatic.prepare_bubble_trace_state(closed_candles, trend_length=self.trend_length)
        if state is None:
            self._bubble_trace_states.pop(pair, None)
        else:
            self._bubble_trace_states[pair] = state

    async def _queue_m15_forced_exit(
        self, trade: Trade, close_ms: int, close_price: Decimal, reason: str,
    ) -> None:
        """Persist one confirmed M15 exit; execute only after its final M5 bar."""
        if trade.status != "FILLED" or trade.timeframe != SIGNAL_TF:
            return
        filled_ms = int((trade.filled_at or trade.created_at).timestamp() * 1000)
        if int(close_ms) <= filled_ms or close_price <= 0:
            return
        if trade.ema_exit_state in {
            "EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN",
            "CLEANUP_WAIT_API", "SUPERSEDED_BY_PROTECTION",
        }:
            return
        trade.ema_exit_state = "EXIT_PENDING"
        trade.ema_exit_trigger_close_ms = int(close_ms)
        trade.ema_exit_trigger_price = close_price
        trade.ema_exit_reason = str(reason)
        trade.ema_exit_last_error = None
        trade.ema_exit_order_status = "NOT_SUBMITTED"
        await self._record_event(
            "M15_FORCED_EXIT_CONFIRMED", trade,
            trigger_close_time_ms=int(close_ms),
            trigger_close_price=decimal_to_str(close_price),
            forced_exit_reason=str(reason),
            execution_gate="WAIT_FOR_FINAL_M5_CANDLE",
        )
        await self._save_active_state()
        log.warning(
            "[M15 EXIT] %s %s reason=%s close=%s; waiting final M5 candle before exit",
            trade.pair, trade.direction, reason, close_price,
        )
        await self._sync_ws_symbols()
        if self._m5_last_closed_end_ms.get(trade.pair, 0) >= int(close_ms):
            if trade.real_enabled:
                await self._process_ema_exit_real(trade)
            else:
                await self._finalize_trade(trade, "CLOSED", close_price, str(reason))

    async def _handle_closed_m15_bubble(self, symbol: str, kline: dict[str, Any]) -> None:
        """Consume confirmed M15 bars only to cancel a pending opposite-source trace."""
        if kline.get("x") is not True or str(kline.get("i") or "").lower() != SIGNAL_API:
            return
        pair = normalize_symbol(symbol)
        # A permanent ban blocks new entries only; M15 remains only a pending-trace watcher.
        if pair in self.banned_symbols:
            self._bubble_trace_states.pop(pair, None)
        try:
            open_ms = int(kline["t"])
            close_ms = open_ms + SIGNAL_MS
            close_price = Decimal(str(kline["c"]))
            if not close_price.is_finite() or close_price <= 0:
                return
        except (KeyError, TypeError, ValueError, InvalidOperation, OverflowError):
            return

        bubble_state = self._bubble_trace_states.get(pair)
        if bubble_state is None:
            has_managed_trade = any(
                trade.pair == pair and trade.timeframe == SIGNAL_TF
                and trade.status in {"PENDING", "FILLED"}
                for trade in self.active_trades.values()
            )
            if has_managed_trade:
                try:
                    history = await self.rest.get_klines(
                        pair, SIGNAL_API, self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
                        SIGNAL_MS, force_refresh=True,
                    )
                    if history is not None and len(history) >= 5:
                        await self._refresh_signal_trace_state(pair, history, 9)
                except BinanceRateLimitError:
                    pass
                except Exception as exc:
                    log.info("[M15 TRACE] %s trace state recovery deferred: %s", pair, exc)
            # No filled-position exit/trailing is processed by the M15 bubble watcher.
        else:
            previous_open = int(bubble_state.get("last_candle_open_time_ms") or 0)
            if open_ms > previous_open:
                try:
                    next_state, bubble = volumatic.advance_bubble_trace_state(
                        bubble_state,
                        open_time_ms=open_ms,
                        close_price=float(close_price),
                        interval_ms=SIGNAL_MS,
                    )
                except (TypeError, ValueError, OverflowError):
                    next_state, bubble = None, None
                if next_state is None:
                    self._bubble_trace_states.pop(pair, None)
                    try:
                        history = await self.rest.get_klines(
                            pair, SIGNAL_API, self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
                            SIGNAL_MS, force_refresh=True,
                        )
                        if history is not None and len(history) >= 5:
                            await self._refresh_signal_trace_state(pair, history, 9)
                    except Exception:
                        pass
                else:
                    self._bubble_trace_states[pair] = next_state
                    if bubble is not None:
                        # A new opposite visual marker cancels only the older pending
                        # source-direction trace; filled positions exit via fixed SL/TP or H1 EMA cross.
                        await self._cancel_opposite_signal_trace(pair, bubble)

        # v2.4.0 exit levels are fixed; M15 closes only update/cancel pending bubble traces.

    def _clear_trailing_replace_state(self, trade: Trade) -> None:
        trade.trailing_replace_phase = None
        trade.trailing_replace_old_algo_id = None
        trade.trailing_replace_old_client_id = None
        trade.trailing_replace_old_trigger = None
        trade.trailing_replace_submit_ambiguous = False
        trade.trailing_conflict_warning_sent = False
        trade.trailing_pending_algo_client_id = None
        trade.trailing_pending_algo_trigger = None
        trade.trailing_tp_target = None

    async def _start_trailing_sl_replacement(
        self, trade: Trade, *, new_stop: Decimal, latest_st: Decimal,
        close_ms: int, processed_close_ms: int, new_tp: Decimal | None = None,
    ) -> bool:
        """Persist a cancel-confirm-replace intent and advance it once immediately."""
        trade.trailing_tp_target = new_tp
        old_id = trade.sl_algo_id
        old_client = trade.sl_client_algo_id
        old_stop = trade.stop_loss or trade.reference_sl
        trade.trailing_replace_old_algo_id = old_id
        trade.trailing_replace_old_client_id = old_client
        trade.trailing_replace_old_trigger = old_stop
        trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
        trade.trailing_pending_algo_trigger = new_stop
        trade.trailing_replace_submit_ambiguous = False
        trade.trailing_replace_phase = (
            "CANCEL_OLD" if (old_id is not None or old_client) else "SUBMIT_NEW"
        )
        trade.protection_state = "TRAILING_REPLACE_PENDING"
        trade.trailing_last_st = latest_st
        trade.trailing_last_reason = "TRAILING_SL_CANCEL_OLD_FIRST" if trade.trailing_replace_phase == "CANCEL_OLD" else "TRAILING_SL_FIRST_PROTECTION_SUBMIT"
        trade.trailing_last_close_ms = int(processed_close_ms)
        await self._save_active_state()
        log.warning(
            "[TRAIL SL] %s begin cancel-confirm-replace | old=%s/%s | new=%s | phase=%s",
            trade.pair, old_id or "-", old_stop or "-", new_stop, trade.trailing_replace_phase,
        )
        return await self._resolve_pending_trailing_stop(trade)

    async def _resolve_pending_trailing_stop(self, trade: Trade) -> bool:
        """Advance a durable Binance SL replacement without ever overlapping closePosition stops.

        Binance error -4130 is a definitive rejection, not an ambiguous ACK. The
        old stop is canceled and confirmed first; on a definitive replacement
        rejection the old trigger is immediately restored under a new client ID.
        """
        phase = str(trade.trailing_replace_phase or "").upper()
        client_id = str(trade.trailing_pending_algo_client_id or "").strip()
        if not phase and not client_id:
            return True
        if self._binance_cooldown_remaining() > 0:
            trade.trailing_last_reason = "TRAILING_REPLACE_WAITING_REST_COOLDOWN"
            await self._save_active_state()
            return False

        terminal = {"CANCELED", "FINISHED", "REJECTED", "EXPIRED", "TRIGGERED"}

        # Compatibility with a v4 state saved by the previous install-before-
        # cancel implementation. Resolve the new clientAlgoId first; if it is
        # definitively absent, move to cancel-old-first before any retry.
        if not phase and client_id:
            try:
                existing = await self.real.get_algo_order(symbol=trade.pair, client_algo_id=client_id)
            except BinanceRateLimitError:
                trade.trailing_last_reason = "PENDING_TRAILING_SL_LOOKUP_RATE_LIMIT"
                await self._save_active_state()
                return False
            except BinanceAPIError as exc:
                if exc.code not in {-2011, -2013}:
                    trade.trailing_last_reason = f"PENDING_TRAILING_SL_LOOKUP_ERROR: {str(exc)[:90]}"
                    await self._save_active_state()
                    return False
                existing = None
            except Exception as exc:
                trade.trailing_last_reason = f"PENDING_TRAILING_SL_ACK_UNKNOWN: {str(exc)[:90]}"
                await self._save_active_state()
                return False
            if existing is not None:
                found_id = existing.get("algoId", existing.get("ai"))
                status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
                if found_id is not None and status in {"NEW", "WORKING"}:
                    trade.trailing_replace_old_algo_id = trade.sl_algo_id
                    trade.trailing_replace_old_client_id = trade.sl_client_algo_id
                    trade.trailing_replace_old_trigger = trade.stop_loss or trade.reference_sl
                    trade.trailing_replace_phase = "ADOPT_CONFIRMED_NEW"
                    phase = "ADOPT_CONFIRMED_NEW"
                else:
                    trade.trailing_last_reason = f"PENDING_TRAILING_SL_NOT_ACTIVE: {status}"
                    await self._save_active_state()
                    return False
            else:
                trade.trailing_replace_old_algo_id = trade.sl_algo_id
                trade.trailing_replace_old_client_id = trade.sl_client_algo_id
                trade.trailing_replace_old_trigger = trade.stop_loss or trade.reference_sl
                trade.trailing_replace_phase = "CANCEL_OLD" if (trade.sl_algo_id is not None or trade.sl_client_algo_id) else "SUBMIT_NEW"
                phase = trade.trailing_replace_phase
                trade.trailing_replace_submit_ambiguous = False
                await self._save_active_state()

        if phase == "CANCEL_OLD":
            old_id = trade.trailing_replace_old_algo_id
            old_client = str(trade.trailing_replace_old_client_id or "").strip()
            old_status = str(trade.sl_algo_status or "").upper()
            canceled = old_id is None and not old_client or old_status in terminal
            if not canceled:
                try:
                    response = await self.real.cancel_algo_order(
                        symbol=trade.pair, algo_id=old_id,
                        client_algo_id=(old_client if old_id is None else None),
                    )
                    old_status = str(response.get("algoStatus") or response.get("status") or "CANCELED").upper()
                    canceled = old_status in terminal
                except BinanceRateLimitError:
                    trade.trailing_last_reason = "WAITING_OLD_SL_CANCEL_RATE_LIMIT"
                    await self._save_active_state()
                    return False
                except BinanceAPIError as cancel_exc:
                    if cancel_exc.code not in {-2011, -2013}:
                        trade.trailing_last_reason = f"OLD_SL_CANCEL_ERROR: {str(cancel_exc)[:100]}"
                        await self._save_active_state()
                        return False
                    # -2011/-2013 on cancel is only accepted after a query proves
                    # the previous Algo Order is no longer open.
                    try:
                        existing_old = await self.real.get_algo_order(
                            symbol=trade.pair, algo_id=old_id,
                            client_algo_id=(old_client if old_id is None else None),
                        )
                        old_status = str(existing_old.get("algoStatus") or existing_old.get("status") or "UNKNOWN").upper()
                        canceled = old_status in terminal
                    except BinanceAPIError as lookup_exc:
                        canceled = lookup_exc.code in {-2011, -2013}
                    except Exception:
                        canceled = False
                except Exception as cancel_exc:
                    trade.trailing_last_reason = f"OLD_SL_CANCEL_ACK_UNKNOWN: {str(cancel_exc)[:100]}"
                    await self._save_active_state()
                    return False
            if not canceled:
                trade.trailing_last_reason = f"WAITING_OLD_SL_CANCEL_CONFIRMATION: {old_status}"
                await self._save_active_state()
                return False
            if old_status in {"TRIGGERED", "FINISHED"}:
                trade.sl_algo_status = old_status
                trade.protection_exit_reason = "STOP_LOSS"
                trade.trailing_last_reason = f"OLD_SL_{old_status}_DURING_TRAIL_REPLACE"
                self._clear_trailing_replace_state(trade)
                await self._save_active_state()
                return False
            trade.sl_algo_status = "CANCELED"
            trade.trailing_replace_phase = "SUBMIT_NEW"
            trade.protection_state = "TRAILING_REPLACE_PENDING"
            trade.trailing_last_reason = "OLD_SL_CANCEL_CONFIRMED_SUBMITTING_NEW"
            await self._save_active_state()
            phase = "SUBMIT_NEW"

        if phase == "WAIT_EXISTING_CLOSEPOSITION_ORDER":
            # A definitive -4130 means Binance still sees another GTE/closePosition
            # conditional order in this position direction. Never hammer POST or
            # cancel an independently managed TP automatically. Re-inventory first.
            if not await self._sync_exchange_algo_protection(trade, force=True):
                trade.trailing_last_reason = "WAIT_4130_CONFLICT_OPEN_ALGO_SYNC_UNAVAILABLE"
                await self._save_active_state()
                return False
            if trade.sl_algo_id is not None and trade.stop_loss is not None:
                self._clear_trailing_replace_state(trade)
                trade.protection_state = "ACTIVE" if trade.tp_algo_id is not None else "PARTIAL"
                trade.trailing_last_reason = "EXISTING_BINANCE_SL_ADOPTED_AFTER_4130"
                trade.trailing_conflict_warning_sent = False
                await self._save_active_state()
                return True
            if trade.tp_algo_id is not None:
                trade.protection_state = "MISSING_SL"
                trade.protection_error = (
                    "Binance -4130: a closePosition TP remains active and no SL is visible. "
                    "The TP is preserved; trailing is paused until the conflict is resolved."
                )
                trade.trailing_last_reason = "WAITING_EXISTING_CLOSEPOSITION_TP_CONFLICT_NO_SL"
                await self._save_active_state()
                return False

            # No conflicting conditional order remains. Restore the previous SL
            # before trying another tighter level; a first-stop install has no
            # previous trigger and can safely retry its original candidate.
            if trade.trailing_replace_old_trigger is not None:
                trade.trailing_pending_algo_trigger = trade.trailing_replace_old_trigger
                trade.trailing_replace_phase = "RESTORE_OLD"
            else:
                trade.trailing_replace_phase = "SUBMIT_NEW"
            trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
            trade.trailing_replace_submit_ambiguous = False
            trade.trailing_last_reason = "4130_CONFLICT_CLEARED_RETRYING_PROTECTION"
            await self._save_active_state()
            phase = str(trade.trailing_replace_phase or "SUBMIT_NEW").upper()

        if phase == "ADOPT_CONFIRMED_NEW":
            # A previous release may have persisted this intermediate phase.
            # Re-query by clientAlgoId after restart; never rely on a local variable
            # that only existed in the pre-restart compatibility path.
            try:
                existing = await self.real.get_algo_order(symbol=trade.pair, client_algo_id=client_id)
            except BinanceRateLimitError:
                trade.trailing_last_reason = "PENDING_TRAILING_SL_LOOKUP_RATE_LIMIT"
                await self._save_active_state()
                return False
            except BinanceAPIError as lookup_exc:
                if lookup_exc.code not in {-2011, -2013}:
                    trade.trailing_last_reason = f"PENDING_TRAILING_SL_LOOKUP_ERROR: {str(lookup_exc)[:90]}"
                    await self._save_active_state()
                    return False
                existing = None
            except Exception as lookup_exc:
                trade.trailing_last_reason = f"PENDING_TRAILING_SL_LOOKUP_UNKNOWN: {str(lookup_exc)[:90]}"
                await self._save_active_state()
                return False

            found_id = existing.get("algoId", existing.get("ai")) if isinstance(existing, dict) else None
            found_status = str((existing or {}).get("algoStatus") or (existing or {}).get("status") or "UNKNOWN").upper()
            if found_id is not None and found_status in {"NEW", "WORKING"}:
                old_id = trade.trailing_replace_old_algo_id
                old_client = trade.trailing_replace_old_client_id
                trade.sl_algo_id = int(found_id)
                trade.sl_client_algo_id = client_id
                trade.sl_algo_status = found_status
                if trade.trailing_pending_algo_trigger is not None:
                    trade.stop_loss = trade.trailing_pending_algo_trigger
                    trade.reference_sl = trade.trailing_pending_algo_trigger
                if old_id is not None or old_client:
                    if not any(
                        (old_id is not None and item.get("algo_id") == old_id)
                        or (old_client and str(item.get("client_id") or "") == old_client)
                        for item in trade.retired_sl_algo_orders
                    ):
                        trade.retired_sl_algo_orders.append({"algo_id": old_id, "client_id": old_client})
                self._clear_trailing_replace_state(trade)
                trade.protection_state = "ACTIVE" if trade.tp_algo_id is not None else "PARTIAL"
                trade.trailing_last_reason = "PENDING_TRAILING_SL_CONFIRMED_BY_LOOKUP"
                await self._save_active_state()
                return await self._cleanup_retired_trailing_stops(trade)

            # The pending new stop is definitively absent/terminal. Check whether
            # the previous stop survived; if yes, adopt it. Otherwise restore it.
            old_id = trade.trailing_replace_old_algo_id
            old_client = str(trade.trailing_replace_old_client_id or "").strip()
            old_exists = None
            if old_id is not None or old_client:
                try:
                    old_exists = await self.real.get_algo_order(
                        symbol=trade.pair, algo_id=old_id,
                        client_algo_id=(old_client if old_id is None else None),
                    )
                except BinanceAPIError as old_exc:
                    if old_exc.code not in {-2011, -2013}:
                        trade.trailing_last_reason = f"PREVIOUS_SL_LOOKUP_ERROR: {str(old_exc)[:90]}"
                        await self._save_active_state()
                        return False
                except Exception as old_exc:
                    trade.trailing_last_reason = f"PREVIOUS_SL_LOOKUP_UNKNOWN: {str(old_exc)[:90]}"
                    await self._save_active_state()
                    return False
            old_status = str((old_exists or {}).get("algoStatus") or (old_exists or {}).get("status") or "UNKNOWN").upper()
            if old_exists and old_status in {"NEW", "WORKING"}:
                trade.sl_algo_id = int(old_exists.get("algoId", old_exists.get("ai", old_id)) or 0) or old_id
                trade.sl_client_algo_id = old_client or None
                trade.sl_algo_status = old_status
                if trade.trailing_replace_old_trigger is not None:
                    trade.stop_loss = trade.trailing_replace_old_trigger
                    trade.reference_sl = trade.trailing_replace_old_trigger
                self._clear_trailing_replace_state(trade)
                trade.protection_state = "ACTIVE" if trade.tp_algo_id is not None else "PARTIAL"
                trade.trailing_last_reason = "PREVIOUS_SL_STILL_ACTIVE_AFTER_PENDING_REPLACEMENT_ABSENT"
                await self._save_active_state()
                return True
            await self._begin_trailing_sl_restore(trade, "PENDING_REPLACEMENT_NOT_FOUND_AFTER_RESTART")
            return False

        phase = str(trade.trailing_replace_phase or phase).upper()
        if phase not in {"SUBMIT_NEW", "LOOKUP_NEW", "RESTORE_OLD", "LOOKUP_RESTORE"}:
            trade.trailing_last_reason = f"UNKNOWN_TRAILING_REPLACE_PHASE: {phase}"
            await self._save_active_state()
            return False

        restoring = phase in {"RESTORE_OLD", "LOOKUP_RESTORE"}
        client_id = str(trade.trailing_pending_algo_client_id or "").strip()
        trigger = trade.trailing_pending_algo_trigger
        if not client_id or trigger is None or trigger <= 0:
            trade.trailing_last_reason = "TRAILING_REPLACE_INTENT_INCOMPLETE"
            await self._save_active_state()
            return False

        if phase in {"LOOKUP_NEW", "LOOKUP_RESTORE"} or trade.trailing_replace_submit_ambiguous:
            try:
                existing = await self.real.get_algo_order(symbol=trade.pair, client_algo_id=client_id)
            except BinanceRateLimitError:
                trade.trailing_last_reason = "TRAILING_REPLACE_LOOKUP_RATE_LIMIT"
                await self._save_active_state()
                return False
            except BinanceAPIError as lookup_exc:
                # A missing ID after a transport-ambiguous POST remains ambiguous.
                # We never send a second POST with a different client ID.
                trade.trailing_last_reason = f"TRAILING_REPLACE_LOOKUP_UNKNOWN: {str(lookup_exc)[:100]}"
                await self._save_active_state()
                return False
            except Exception as lookup_exc:
                trade.trailing_last_reason = f"TRAILING_REPLACE_LOOKUP_UNKNOWN: {str(lookup_exc)[:100]}"
                await self._save_active_state()
                return False
            found_id = existing.get("algoId", existing.get("ai"))
            found_status = str(existing.get("algoStatus") or existing.get("status") or "UNKNOWN").upper()
            if found_id is None or found_status not in {"NEW", "WORKING"}:
                if found_status in terminal:
                    if restoring:
                        # The restoration order was definitively rejected/ended.
                        # Retain the phase and use a fresh client ID on next pass.
                        trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
                        trade.trailing_replace_submit_ambiguous = False
                        trade.trailing_replace_phase = "RESTORE_OLD"
                        trade.trailing_last_reason = f"OLD_SL_RESTORE_NOT_ACTIVE: {found_status}"
                    else:
                        await self._begin_trailing_sl_restore(trade, f"NEW_SL_TERMINAL_{found_status}")
                else:
                    trade.trailing_last_reason = f"TRAILING_REPLACE_STATUS_UNKNOWN: {found_status}"
                await self._save_active_state()
                return False
            return await self._confirm_trailing_sl_replacement(
                trade, int(found_id), found_status, client_id, trigger, restoring=restoring
            )

        # Persist the client ID and ambiguity marker BEFORE POST. If the process
        # stops or transport fails, subsequent passes only query this same ID.
        trade.trailing_replace_submit_ambiguous = True
        await self._save_active_state()
        close_side = "SELL" if trade.direction == "LONG" else "BUY"
        try:
            response = await self.real.place_algo_order(
                symbol=trade.pair, side=close_side, order_type="STOP_MARKET",
                trigger_price=trigger, position_side=trade.position_side or "BOTH",
                client_algo_id=client_id, working_type="CONTRACT_PRICE",
            )
            found_id = response.get("algoId", response.get("ai"))
            found_status = str(response.get("algoStatus") or response.get("status") or "NEW").upper()
            if found_id is None or found_status not in {"NEW", "WORKING"}:
                trade.trailing_replace_phase = "LOOKUP_RESTORE" if restoring else "LOOKUP_NEW"
                trade.trailing_last_reason = f"TRAILING_REPLACE_ACK_NOT_FINAL: {found_status}"
                await self._save_active_state()
                return False
            return await self._confirm_trailing_sl_replacement(
                trade, int(found_id), found_status, client_id, trigger, restoring=restoring
            )
        except BinanceRateLimitError:
            # The exchange explicitly rate-limited the request; after cooldown we
            # can safely retry the same persisted clientAlgoId.
            trade.trailing_replace_submit_ambiguous = False
            trade.trailing_last_reason = "TRAILING_REPLACE_RATE_LIMIT_RETRY_SAME_CLIENT_ID"
            await self._save_active_state()
            return False
        except BinanceAPIError as submit_exc:
            if submit_exc.status_code == 400 and submit_exc.code == -4130:
                trade.trailing_replace_submit_ambiguous = False
                sync_ok = await self._sync_exchange_algo_protection(trade, force=True)
                if sync_ok and trade.sl_algo_id is not None and trade.stop_loss is not None:
                    # The snapshot found a stop that survived or was installed by
                    # another controller. Adopt it instead of posting duplicates.
                    self._clear_trailing_replace_state(trade)
                    trade.protection_state = "ACTIVE" if trade.tp_algo_id is not None else "PARTIAL"
                    trade.trailing_last_reason = "EXISTING_BINANCE_SL_ADOPTED_AFTER_4130"
                    trade.trailing_conflict_warning_sent = False
                    await self._save_active_state()
                    return False

                if sync_ok and trade.tp_algo_id is not None:
                    # Do not cancel an independently active TP to make room for a
                    # stop. Binance's -4130 explicitly reports a same-direction
                    # closePosition conflict; pause and surface the missing SL.
                    trade.trailing_replace_phase = "WAIT_EXISTING_CLOSEPOSITION_ORDER"
                    trade.protection_state = "MISSING_SL"
                    trade.trailing_last_reason = "WAITING_EXISTING_CLOSEPOSITION_TP_CONFLICT_NO_SL"
                    trade.protection_error = "Binance -4130: an existing closePosition TP/SL conflicts with this stop. Existing TP was left untouched; check open Algo Orders."
                    await self._save_active_state()
                    if not trade.trailing_conflict_warning_sent:
                        trade.trailing_conflict_warning_sent = True
                        await self.reply(
                            f"🚨 TRAILING SL TERHALANG • {trade.pair} {trade.direction}\n"
                            "Binance menolak SL baru (-4130). TP aktif yang ditemukan tidak dibatalkan otomatis. "
                            "Bot akan memeriksa ulang Algo Orders; pastikan tidak ada TP/SL duplikat di Binance."
                        )
                    log.error("[TRAIL SL] %s -4130 conflict; no live SL found, TP was preserved and replacement paused.", trade.pair)
                    return False

                if not sync_ok:
                    # The POST was explicitly rejected, but the openAlgoOrders
                    # snapshot failed. Do not classify as ACK_UNKNOWN or repeat
                    # with another client ID until the inventory can be checked.
                    trade.trailing_replace_phase = "WAIT_EXISTING_CLOSEPOSITION_ORDER"
                    trade.protection_state = "TRAILING_REPLACE_PENDING"
                    trade.trailing_last_reason = "BINANCE_4130_OPEN_ALGO_SNAPSHOT_UNAVAILABLE"
                    await self._save_active_state()
                    return False

                if restoring:
                    trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
                    trade.trailing_replace_submit_ambiguous = False
                    trade.trailing_replace_phase = "RESTORE_OLD"
                    trade.trailing_last_reason = "BINANCE_REJECTED_RESTORE_SL_4130_RETRY_AFTER_EMPTY_SNAPSHOT"
                    await self._save_active_state()
                else:
                    await self._begin_trailing_sl_restore(trade, "BINANCE_REJECTED_NEW_SL_4130")
                return False
            if submit_exc.status_code is not None and 400 <= int(submit_exc.status_code) < 500 and submit_exc.status_code not in {418, 429}:
                trade.trailing_replace_submit_ambiguous = False
                if not restoring:
                    await self._begin_trailing_sl_restore(trade, f"NEW_SL_REJECTED_{submit_exc.code or submit_exc.status_code}")
                else:
                    trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
                    trade.trailing_replace_phase = "RESTORE_OLD"
                    trade.trailing_replace_submit_ambiguous = False
                    trade.trailing_last_reason = f"OLD_SL_RESTORE_REJECTED: {str(submit_exc)[:100]}"
                    await self._save_active_state()
                return False
            trade.trailing_replace_phase = "LOOKUP_RESTORE" if restoring else "LOOKUP_NEW"
            trade.trailing_last_reason = f"TRAILING_REPLACE_ACK_UNKNOWN: {str(submit_exc)[:100]}"
            await self._save_active_state()
            log.warning("[TRAIL SL] %s Algo SL POST ambiguous; lookup-only recovery: %s", trade.pair, submit_exc)
            return False
        except Exception as submit_exc:
            trade.trailing_replace_phase = "LOOKUP_RESTORE" if restoring else "LOOKUP_NEW"
            trade.trailing_last_reason = f"TRAILING_REPLACE_ACK_UNKNOWN: {str(submit_exc)[:100]}"
            await self._save_active_state()
            log.warning("[TRAIL SL] %s Algo SL POST ambiguous; lookup-only recovery: %s", trade.pair, submit_exc)
            return False

    async def _begin_trailing_sl_restore(self, trade: Trade, reason: str) -> None:
        old_trigger = trade.trailing_replace_old_trigger
        if old_trigger is None or old_trigger <= 0:
            trade.trailing_last_reason = f"NEW_SL_FAILED_NO_PREVIOUS_SL_TO_RESTORE: {reason}"[:160]
            trade.protection_state = "MISSING_SL"
            trade.protection_error = "No active SL after rejected trailing replacement; manual intervention may be required."
            trade.trailing_pending_algo_client_id = None
            trade.trailing_pending_algo_trigger = None
            trade.trailing_replace_phase = None
            trade.trailing_replace_old_algo_id = None
            trade.trailing_replace_old_client_id = None
            trade.trailing_replace_submit_ambiguous = False
            await self._save_active_state()
            await self.reply(
                f"🚨 TRAILING SL GAGAL • {trade.pair} {trade.direction}\n"
                f"SL baru ditolak ({reason}) dan tidak ada SL lama yang bisa dipulihkan. Periksa posisi LIVE segera."
            )
            return
        trade.trailing_pending_algo_client_id = f"VTSL{uuid4().hex[:28]}"[:36]
        trade.trailing_pending_algo_trigger = old_trigger
        trade.trailing_replace_phase = "RESTORE_OLD"
        trade.protection_state = "TRAILING_REPLACE_PENDING"
        trade.trailing_replace_submit_ambiguous = False
        trade.trailing_last_reason = f"RESTORING_PREVIOUS_SL_AFTER_{reason}"[:160]
        await self._save_active_state()
        log.error("[TRAIL SL] %s restoring previous SL trigger=%s after replacement failure: %s", trade.pair, old_trigger, reason)

    async def _confirm_trailing_sl_replacement(
        self, trade: Trade, algo_id: int, status: str, client_id: str,
        trigger: Decimal, *, restoring: bool,
    ) -> bool:
        old_trigger = trade.trailing_replace_old_trigger
        old_id = trade.trailing_replace_old_algo_id
        tp_target = trade.trailing_tp_target
        reprice_tp = False
        trade.sl_algo_id = int(algo_id)
        trade.sl_client_algo_id = client_id
        trade.sl_algo_status = str(status or "NEW").upper()
        trade.stop_loss = trigger
        trade.reference_sl = trigger
        if restoring:
            trade.trailing_last_reason = "PREVIOUS_SL_RESTORED_AFTER_REPLACEMENT_FAILURE"
            trade.protection_error = None
            trade.protection_state = "PARTIAL" if trade.tp_algo_id is None else "ACTIVE"
            await self._record_event(
                "REAL_TRAILING_SL_PREVIOUS_RESTORED", trade,
                restored_sl=decimal_to_str(trigger), restored_algo_id=algo_id,
                failed_replacement_reason=trade.trailing_last_reason,
            )
        else:
            trade.trailing_last_reason = "UPDATED_REAL_FROM_LATEST_M15_ST"
            trade.protection_error = None
            trade.protection_state = "PARTIAL" if trade.exchange_adopted and trade.tp_algo_id is None else "ACTIVE"
            await self._record_event(
                "REAL_TRAILING_SL_UPDATED", trade,
                previous_sl=decimal_to_str(old_trigger), new_sl=decimal_to_str(trigger),
                latest_m15_st=decimal_to_str(trade.trailing_last_st),
                previous_algo_id=old_id, new_algo_id=algo_id,
                m15_close_time_ms=trade.trailing_last_close_ms,
            )
            if tp_target is not None and tp_target > 0 and trade.tp_algo_id is not None:
                trade.take_profit = tp_target
                trade.tp_algo_status = "REPRICE_REQUIRED"
                trade.protection_state = "PARTIAL"
                reprice_tp = True
        self._clear_trailing_replace_state(trade)
        await self._save_active_state()
        if reprice_tp:
            self._spawn_tp_reprice(trade)
        log.info(
            "[TRAIL SL] %s REAL %s | SL=%s | algo=%s | status=%s",
            trade.pair, "previous SL restored" if restoring else "updated",
            trigger, algo_id, status,
        )
        return True

    async def _trail_trade_on_m15_close(self, trade: Trade, close_ms: int, closed_kline: dict[str, Any]) -> None:
        if trade.real_enabled:
            lock = self._protection_locks.setdefault(trade.trade_id, asyncio.Lock())
            async with lock:
                await self._trail_trade_on_m15_close_impl(trade, close_ms, closed_kline)
        else:
            await self._trail_trade_on_m15_close_impl(trade, close_ms, closed_kline)

    async def _trail_trade_on_m15_close_impl(
        self, trade: Trade, close_ms: int, closed_kline: dict[str, Any]
    ) -> None:
        """Trail from the exact WebSocket-confirmed M15 close, never a stale cache row."""
        if trade.status != "FILLED" or trade.strategy_version != volumatic.STRATEGY_VERSION or not trade.tp_follow_st:
            return
        close_ms = int(close_ms)
        if close_ms <= int(trade.trailing_last_close_ms or 0):
            return
        interval_ms = int(SIGNAL_MS)
        expected_open_ms = close_ms - interval_ms
        try:
            event_open = int(closed_kline["t"])
            if event_open != expected_open_ms or closed_kline.get("x") is not True:
                raise ValueError("WebSocket M15 closed candle timestamp tidak sesuai dengan close event.")
            event_row = np.asarray([(
                event_open,
                float(closed_kline["o"]), float(closed_kline["h"]),
                float(closed_kline["l"]), float(closed_kline["c"]),
                float(closed_kline.get("v") or 0.0), float(closed_kline.get("q") or 0.0),
            )], dtype=KLINE_CACHE_DTYPE)
            if not np.all(np.isfinite(np.asarray([
                event_row["o"][0], event_row["h"][0], event_row["l"][0],
                event_row["c"][0], event_row["v"][0], event_row["qv"][0],
            ], dtype=np.float64))):
                raise ValueError("OHLCV pada candle M15 penutup tidak finite.")
            if (
                event_row["o"][0] <= 0 or event_row["l"][0] <= 0
                or event_row["h"][0] < max(event_row["o"][0], event_row["c"][0], event_row["l"][0])
                or event_row["l"][0] > min(event_row["o"][0], event_row["c"][0], event_row["h"][0])
            ):
                raise ValueError("OHLC candle M15 penutup tidak valid.")

            history = await self.rest.get_klines(
                trade.pair, SIGNAL_API, self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
                interval_ms, force_refresh=False,
            )
            if history is None or len(history) < 20:
                history = await self.rest.get_klines(
                    trade.pair, SIGNAL_API, self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
                    interval_ms, force_refresh=True,
                )
            if history is None or len(history) < 20:
                raise RuntimeError("History M15 tidak cukup untuk menghitung SuperTrend ATR14.")

            # Retain only data through this exact candle; if the cache is stale,
            # insert/replace the x=True WS row as the last indicator input.
            matches = np.flatnonzero(np.asarray(history["t"], dtype=np.int64) == event_open)
            if matches.size:
                history = np.asarray(history[:int(matches[-1]) + 1], dtype=KLINE_CACHE_DTYPE).copy()
                history[-1] = event_row[0]
            elif int(history["t"][-1]) < event_open and int(history["t"][-1]) + interval_ms == event_open:
                history = np.concatenate((history, event_row))
            else:
                history = await self.rest.get_klines(
                    trade.pair, SIGNAL_API, self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
                    interval_ms, force_refresh=True,
                )
                if history is None or len(history) < 20:
                    raise RuntimeError("REST refresh M15 gagal mengembalikan history yang cukup.")
                matches = np.flatnonzero(np.asarray(history["t"], dtype=np.int64) == event_open)
                if not matches.size:
                    raise RuntimeError(
                        f"Candle WS open={event_open} tidak ditemukan di history REST dan tidak bisa disambung tanpa gap."
                    )
                history = np.asarray(history[:int(matches[-1]) + 1], dtype=KLINE_CACHE_DTYPE).copy()
                history[-1] = event_row[0]

            if int(history["t"][-1]) != event_open:
                raise RuntimeError("Candle M15 terakhir bukan candle yang memicu trailing.")
            if len(history) > 1 and np.any(np.diff(history["t"]) != interval_ms):
                raise RuntimeError("History M15 mengandung gap; trailing ditahan sampai data lengkap.")

            line, _direction = volumatic.calculate_supertrend(
                history, atr_length=volumatic.H4_SUPERTREND_ATR_LENGTH,
                factor=volumatic.H4_SUPERTREND_FACTOR,
            )
            latest_st_float = float(line[-1]) if len(line) else float("nan")
            if not math.isfinite(latest_st_float) or latest_st_float <= 0:
                raise RuntimeError("Nilai SuperTrend ATR14×2.5 candle terakhir tidak valid.")
            latest_st = Decimal(str(latest_st_float))
            latest_close = Decimal(str(history["c"][-1]))
            if latest_close <= 0:
                raise RuntimeError("Close candle M15 terakhir tidak valid.")

            candle_close_times = np.asarray(history["t"], dtype=np.int64) + interval_ms
            if int(candle_close_times[-1]) != close_ms:
                raise RuntimeError("Waktu close history M15 tidak sama dengan event WebSocket.")
            last_processed_ms = int(trade.trailing_last_close_ms or 0)
            if last_processed_ms <= 0 and trade.filled_at is not None:
                fill_ms = int(trade.filled_at.timestamp() * 1000)
                last_processed_ms = (fill_ms // interval_ms) * interval_ms
            eligible = np.flatnonzero(
                (candle_close_times > last_processed_ms)
                & (candle_close_times <= close_ms)
                & np.isfinite(line) & (line > 0)
            )
            if not eligible.size:
                trade.trailing_last_st = latest_st
                trade.trailing_last_reason = "NO_NEW_CLOSED_M15_CANDLE_AFTER_FILL"
                trade.trailing_last_close_ms = close_ms
                await self._save_active_state()
                return
            processed_close_ms = int(candle_close_times[int(eligible[-1])])
            if processed_close_ms != close_ms:
                raise RuntimeError("Trailing replay belum mencapai candle M15 penutup terbaru.")
        except BinanceRateLimitError:
            trade.trailing_last_reason = "WAITING_BINANCE_REST_COOLDOWN"
            await self._save_active_state()
            return
        except Exception as exc:
            trade.trailing_last_reason = f"M15_ST_CALCULATION_ERROR: {str(exc)[:110]}"
            await self._save_active_state()
            log.warning("[TRAIL SL] %s candle close %s tidak diproses: %s", trade.pair, close_ms, exc)
            return

        # An exchange-adopted position is eligible only after its current Binance
        # Algo protections have been inventoried. Resolve any interrupted
        # cancel/replace before considering a newer candle.
        if trade.exchange_adopted and not trade.exchange_algo_sync_complete:
            if not await self._sync_exchange_algo_protection(trade):
                return
        if trade.real_enabled and (trade.trailing_replace_phase or trade.trailing_pending_algo_client_id):
            if not await self._resolve_pending_trailing_stop(trade):
                trade.trailing_last_st = latest_st
                await self._save_active_state()
                return

        old_stop = trade.stop_loss or trade.reference_sl
        live = self._current_price(trade.pair) or latest_close
        # Each M15 close uses exactly this candle's own SuperTrend. For an
        # adopted position with no existing SL, the first valid ST becomes its
        # first protective stop; we never invent an initial risk/TP for it.
        if trade.direction == "LONG":
            if old_stop is None:
                candidate = latest_st if latest_st < live else None
                no_move_reason = "LATEST_ST_NOT_BELOW_LIVE_PRICE" if latest_st >= live else "LATEST_ST_INVALID_FOR_INITIAL_SL"
            else:
                candidate = latest_st if old_stop < latest_st < live else None
                no_move_reason = (
                    "LATEST_ST_NOT_TIGHTER_THAN_CURRENT_SL" if latest_st <= old_stop else
                    "LATEST_ST_NOT_BELOW_LIVE_PRICE" if latest_st >= live else
                    "LATEST_ST_INVALID_FOR_TRAILING"
                )
        else:
            if old_stop is None:
                candidate = latest_st if latest_st > live else None
                no_move_reason = "LATEST_ST_NOT_ABOVE_LIVE_PRICE" if latest_st <= live else "LATEST_ST_INVALID_FOR_INITIAL_SL"
            else:
                candidate = latest_st if live < latest_st < old_stop else None
                no_move_reason = (
                    "LATEST_ST_NOT_TIGHTER_THAN_CURRENT_SL" if latest_st >= old_stop else
                    "LATEST_ST_NOT_ABOVE_LIVE_PRICE" if latest_st <= live else
                    "LATEST_ST_INVALID_FOR_TRAILING"
                )

        if candidate is None:
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = no_move_reason
            trade.trailing_last_close_ms = processed_close_ms
            await self._record_event(
                "TRAILING_SL_NOT_MOVED", trade,
                current_sl=decimal_to_str(old_stop), latest_m15_st=decimal_to_str(latest_st),
                latest_m15_close=decimal_to_str(latest_close), live_price=decimal_to_str(live),
                reason=no_move_reason, m15_close_time_ms=close_ms,
                detail="Trailing hanya memperketat SL; ST yang tidak lebih ketat tidak mengganti SL aktif.",
            )
            log.info(
                "[TRAIL SL] %s %s unchanged | current=%s | latest M15 ST=%s | live=%s | reason=%s",
                trade.pair, trade.direction, old_stop or "-", latest_st, live, no_move_reason,
            )
            await self._save_active_state()
            return

        meta = self.symbols.get(trade.pair)
        if meta is None:
            try:
                filters = await self.rest.get_symbol_filters(trade.pair)
                tick = Decimal(str(filters.get("tick_size") or "0"))
            except BinanceRateLimitError:
                trade.trailing_last_st = latest_st
                trade.trailing_last_reason = "WAITING_TICKSIZE_BINANCE_REST_COOLDOWN"
                await self._save_active_state()
                return
            except Exception as exc:
                trade.trailing_last_st = latest_st
                trade.trailing_last_reason = f"TICKSIZE_LOOKUP_ERROR: {str(exc)[:100]}"
                await self._save_active_state()
                log.warning("[TRAIL SL] %s tickSize unavailable: %s", trade.pair, exc)
                return
        else:
            tick = meta.tick_size
        if tick <= 0:
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = "INVALID_TICK_SIZE"
            await self._save_active_state()
            return
        new_stop = (
            quantized_price(candidate, tick) if trade.direction == "LONG"
            else quantized_price_ceiling(candidate, tick)
        )
        valid_new_stop = (
            (new_stop > 0 and new_stop < live and (old_stop is None or new_stop > old_stop))
            if trade.direction == "LONG" else
            (new_stop > live and (old_stop is None or new_stop < old_stop))
        )
        if not valid_new_stop:
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = (
                "UNCHANGED_AFTER_TICKSIZE_ROUNDING"
                if old_stop is not None and new_stop == old_stop
                else "CANDIDATE_INVALID_AFTER_TICKSIZE_ROUNDING"
            )
            trade.trailing_last_close_ms = processed_close_ms
            await self._record_event(
                "TRAILING_SL_NOT_MOVED", trade,
                current_sl=decimal_to_str(old_stop), latest_m15_st=decimal_to_str(latest_st),
                rounded_candidate=decimal_to_str(new_stop), tick_size=decimal_to_str(tick),
                live_price=decimal_to_str(live), reason=trade.trailing_last_reason,
                m15_close_time_ms=close_ms,
            )
            await self._save_active_state()
            return

        new_tp = None
        if trade.tp_follow_st and trade.take_profit is not None and old_stop is not None:
            raw_tp = trade.take_profit + (new_stop - old_stop)
            new_tp = (
                quantized_price_ceiling(raw_tp, tick) if trade.direction == "LONG"
                else quantized_price(raw_tp, tick)
            )

        if not trade.real_enabled:
            trade.stop_loss = new_stop
            trade.reference_sl = new_stop
            if new_tp is not None and new_tp > 0:
                trade.take_profit = new_tp
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = "UPDATED_PAPER_FROM_LATEST_M15_ST"
            trade.trailing_last_close_ms = processed_close_ms
            await self._record_event(
                "PAPER_TRAILING_SL_UPDATED", trade,
                previous_sl=decimal_to_str(old_stop), new_sl=decimal_to_str(new_stop),
                latest_m15_st=decimal_to_str(latest_st),
                candidate_st=decimal_to_str(candidate), m15_close_time_ms=close_ms,
            )
            await self._save_active_state()
            log.info(
                "[TRAIL SL] %s PAPER updated %s -> %s | latest M15 ST=%s",
                trade.pair, old_stop or "-", new_stop, latest_st,
            )
            return

        if self._binance_cooldown_remaining() > 0 or self._real_ip_permission_blocked_for_current_route():
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = "WAITING_BINANCE_REST_OR_IP_PERMISSION"
            await self._save_active_state()
            return
        if trade.retired_sl_algo_orders:
            if not await self._cleanup_retired_trailing_stops(trade):
                trade.trailing_last_st = latest_st
                trade.trailing_last_reason = "WAITING_OLD_SL_CANCELLATION_CONFIRMATION"
                await self._save_active_state()
                return

        has_working_sl = (
            trade.sl_algo_id is not None
            and str(trade.sl_algo_status or "").upper() in {"NEW", "WORKING"}
        )
        can_install_first_adopted_sl = (
            trade.exchange_adopted and trade.exchange_algo_sync_complete
            and trade.sl_algo_id is None and old_stop is None
        )
        if not has_working_sl and not can_install_first_adopted_sl:
            trade.trailing_last_st = latest_st
            trade.trailing_last_reason = f"BINANCE_SL_NOT_READY: {trade.protection_state}"
            await self._save_active_state()
            log.warning(
                "[TRAIL SL] %s skip update; protection=%s sl_algo_id=%s adopted=%s algo_sync=%s",
                trade.pair, trade.protection_state, trade.sl_algo_id,
                trade.exchange_adopted, trade.exchange_algo_sync_complete,
            )
            return

        await self._start_trailing_sl_replacement(
            trade, new_stop=new_stop, latest_st=latest_st,
            close_ms=close_ms, processed_close_ms=processed_close_ms, new_tp=new_tp,
        )

    async def _backfill_m5_position_history(self, pair: str, before_open_ms: int, after_open_ms: int | None) -> bool:
        """Recover only M5 bars required by PAPER exits or a queued REAL legacy exit.

        REAL Binance SL/TP are authoritative Algo Orders and must not be
        simulated from M5 OHLC. M5 history is still required for PAPER SL/TP
        ordering and for REAL legacy forced exits waiting on their final M5 bar.
        If neither dependency exists, safely fast-forward the M5 cursor: there
        is no local M5 decision that could be lost by skipping old bars.

        Backfill deliberately bypasses the general kline cache. That cache is
        optimized for indicator windows and can contain a hole in the middle;
        a gap-recovery request must fetch the exact missing interval from REST.
        """
        pair = normalize_symbol(pair)
        span_ms = 300_000
        before_open_ms = int(before_open_ms)
        if not pair or before_open_ms <= 0:
            return False

        paper_positions = [
            trade for trade in self.active_trades.values()
            if trade.pair == pair and trade.timeframe == SIGNAL_TF
            and trade.status == "FILLED" and not trade.real_enabled
            and trade.fill_price is not None
        ]
        real_exit_states = {
            "EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY",
            "CLOSE_UNKNOWN", "CLEANUP_WAIT_API",
        }
        real_exit_positions = [
            trade for trade in self.active_trades.values()
            if trade.pair == pair and trade.timeframe == SIGNAL_TF
            and trade.status == "FILLED" and trade.real_enabled
            and str(trade.ema_exit_state or "").upper() in real_exit_states
            and trade.ema_exit_trigger_close_ms is not None
        ]

        required_starts: list[int] = []
        for trade in paper_positions:
            filled_at = trade.filled_at or trade.created_at
            fill_ms = int(filled_at.timestamp() * 1000)
            # First M5 candle whose OPEN is at/after the fill timestamp.
            required_starts.append(((fill_ms + span_ms - 1) // span_ms) * span_ms)
        for trade in real_exit_positions:
            trigger_close_ms = int(trade.ema_exit_trigger_close_ms or 0)
            if trigger_close_ms > 0:
                # The M5 candle that closes at the forced-exit boundary.
                required_starts.append(((trigger_close_ms + span_ms - 1) // span_ms) * span_ms - span_ms)

        # With REAL positions protected directly by Binance, there is no reason
        # to replay every M5 candle from entry. Move the cursor to the candle
        # immediately before the incoming WS candle and keep the exit barrier
        # current. A later queued legacy exit will backfill from its trigger.
        if not required_starts:
            baseline_open = before_open_ms - span_ms
            current_open = self._m5_last_closed_open_ms.get(pair)
            if current_open is None or current_open < baseline_open:
                self._m5_last_closed_open_ms[pair] = baseline_open
                self._m5_last_closed_end_ms[pair] = before_open_ms
            return True

        start_open = min(required_starts)
        if after_open_ms is not None:
            start_open = max(start_open, int(after_open_ms) + span_ms)
        if start_open >= before_open_ms:
            baseline_open = before_open_ms - span_ms
            current_open = self._m5_last_closed_open_ms.get(pair)
            if current_open is None or current_open < baseline_open:
                self._m5_last_closed_open_ms[pair] = baseline_open
                self._m5_last_closed_end_ms[pair] = before_open_ms
            return True

        expected_open = start_open
        now_ms = int(time.time() * 1000)
        pages = 0
        max_pages = 24
        processed_any = False
        try:
            while expected_open < before_open_ms and pages < max_pages:
                pages += 1
                remaining = max(1, (before_open_ms - expected_open + span_ms - 1) // span_ms)
                page_limit = min(1000, int(remaining))
                payload = await self.rest._get("/fapi/v1/klines", {
                    "symbol": pair,
                    "interval": "5m",
                    "startTime": expected_open,
                    "endTime": before_open_ms - 1,
                    "limit": page_limit,
                })
                if not isinstance(payload, list) or not payload:
                    raise RuntimeError(f"REST returned no M5 rows at expected open={expected_open}")
                packed = self.rest._pack_kline_rows(payload, span_ms, now_ms)
                if not packed.size:
                    raise RuntimeError(f"REST returned no valid closed M5 rows at expected open={expected_open}")
                if packed.size > 1 and (packed["t"][1:] < packed["t"][:-1]).any():
                    packed = packed[np.argsort(packed["t"], kind="stable")]

                page_progress = False
                for row in packed:
                    row_open = int(row["t"])
                    if row_open < expected_open:
                        continue
                    if row_open >= before_open_ms:
                        break
                    if row_open != expected_open:
                        raise RuntimeError(
                            f"REST M5 history has a hole: received={row_open}, expected={expected_open}"
                        )

                    previous_open = self._m5_last_closed_open_ms.get(pair)
                    previous_end = self._m5_last_closed_end_ms.get(pair)
                    # Advance before applying the candle so a REAL legacy exit
                    # sees this exact candle as the final M5 ordering barrier.
                    self._m5_last_closed_open_ms[pair] = row_open
                    self._m5_last_closed_end_ms[pair] = row_open + span_ms
                    try:
                        await self._apply_m5_position_ohlc(
                            pair, row_open, Decimal(str(row["o"])),
                            Decimal(str(row["h"])), Decimal(str(row["l"])),
                            Decimal(str(row["c"])),
                        )
                    except Exception:
                        if previous_open is None:
                            self._m5_last_closed_open_ms.pop(pair, None)
                        else:
                            self._m5_last_closed_open_ms[pair] = previous_open
                        if previous_end is None:
                            self._m5_last_closed_end_ms.pop(pair, None)
                        else:
                            self._m5_last_closed_end_ms[pair] = previous_end
                        raise

                    expected_open += span_ms
                    page_progress = True
                    processed_any = True

                if not page_progress:
                    raise RuntimeError(f"REST M5 backfill made no progress at expected open={expected_open}")

            if expected_open < before_open_ms:
                raise RuntimeError(
                    f"M5 backfill page cap reached before={before_open_ms}, next_expected={expected_open}"
                )
        except BinanceRateLimitError:
            raise
        except Exception as exc:
            now = time.monotonic()
            if now - self._m5_gap_warning_at.get(pair, 0.0) >= 300:
                self._m5_gap_warning_at[pair] = now
                log.error(
                    "[M5 RECOVERY] %s exact REST backfill incomplete before open=%s: %s; "
                    "cursor not advanced past the missing candle",
                    pair, before_open_ms, str(exc)[:180],
                )
            return False

        if processed_any:
            await self._save_active_state()
            log.info(
                "[M5 RECOVERY] %s restored contiguous candles | from=%s | through=%s | rows=%s | "
                "paper=%s real_exit_barriers=%s",
                pair, start_open, before_open_ms - span_ms,
                (before_open_ms - start_open) // span_ms,
                len(paper_positions), len(real_exit_positions),
            )
        return True

    async def _apply_m5_position_ohlc(
        self, pair: str, open_ms: int, open_price: Decimal, high: Decimal,
        low: Decimal, close_price: Decimal,
    ) -> None:
        """Apply one closed M5 candle using the backtest's gap and SL-first rules."""
        close_ms = int(open_ms) + 300_000
        for trade in list(self.active_trades.values()):
            if trade.pair != pair or trade.timeframe != SIGNAL_TF or trade.status != "FILLED":
                continue
            filled_ms = int((trade.filled_at or trade.created_at).timestamp() * 1000)
            # Backtest starts at the first M5 bar whose OPEN is >= entry timestamp.
            if int(open_ms) < filled_ms:
                continue
            if not trade.real_enabled:
                stop = trade.stop_loss or trade.reference_sl
                target = trade.take_profit
                if stop is None or target is None:
                    continue
                reason = None
                fill = None
                if trade.direction == "LONG":
                    if open_price <= stop:
                        reason, fill = "STOP_LOSS", open_price
                    elif open_price >= target:
                        reason, fill = "TAKE_PROFIT", target
                    elif low <= stop:
                        reason, fill = "STOP_LOSS", stop
                    elif high >= target:
                        reason, fill = "TAKE_PROFIT", target
                else:
                    if open_price >= stop:
                        reason, fill = "STOP_LOSS", open_price
                    elif open_price <= target:
                        reason, fill = "TAKE_PROFIT", target
                    elif high >= stop:
                        reason, fill = "STOP_LOSS", stop
                    elif low <= target:
                        reason, fill = "TAKE_PROFIT", target
                if reason is not None and fill is not None:
                    await self._finalize_trade(trade, "CLOSED", fill, reason)
                    continue
            # REAL SL/TP are Binance Algo orders. M5 candles are used as an
            # ordering barrier only; actual fills/flat state come from Binance.
            if (
                trade.status == "FILLED" and trade.ema_exit_state == "EXIT_PENDING"
                and trade.ema_exit_trigger_close_ms is not None
                and close_ms >= int(trade.ema_exit_trigger_close_ms)
            ):
                if trade.real_enabled:
                    await self._process_ema_exit_real(trade)
                else:
                    forced_price = trade.ema_exit_trigger_price or close_price
                    await self._finalize_trade(
                        trade, "CLOSED", forced_price,
                        trade.ema_exit_reason or "M15_FORCED_EXIT",
                    )

    async def _process_m5_position_candle(self, symbol: str, kline: dict[str, Any]) -> None:
        """Consume one closed M5 candle for active-position SL/TP and exit ordering."""
        if not isinstance(kline, dict) or kline.get("x") is not True or str(kline.get("i") or "").lower() != "5m":
            return
        pair = normalize_symbol(symbol)
        try:
            open_ms = int(kline["t"])
            open_price = Decimal(str(kline["o"]))
            high = Decimal(str(kline["h"]))
            low = Decimal(str(kline["l"]))
            close_price = Decimal(str(kline["c"]))
            if not all(v.is_finite() and v > 0 for v in (open_price, high, low, close_price)):
                return
            if high < max(open_price, close_price, low) or low > min(open_price, close_price, high):
                return
        except (KeyError, TypeError, ValueError, InvalidOperation, OverflowError):
            return

        last_open = self._m5_last_closed_open_ms.get(pair)
        if last_open is None or open_ms > last_open + 300_000:
            try:
                recovered = await self._backfill_m5_position_history(pair, open_ms, last_open)
            except BinanceRateLimitError:
                # Keep the cursor unchanged; the next closed M5 candle retries REST.
                return
            if not recovered:
                return
            last_open = self._m5_last_closed_open_ms.get(pair)

        if last_open is not None and open_ms <= last_open:
            return  # duplicate, including an event already recovered through REST
        if last_open is not None and open_ms != last_open + 300_000:
            now = time.monotonic()
            if now - self._m5_gap_warning_at.get(pair, 0.0) >= 300:
                self._m5_gap_warning_at[pair] = now
                log.error(
                    "[M5] %s gap remains unresolved before open=%s; refusing to skip missing bars",
                    pair, open_ms,
                )
            return

        previous_open = self._m5_last_closed_open_ms.get(pair)
        previous_end = self._m5_last_closed_end_ms.get(pair)
        # Mark this confirmed candle before applying it: pending REAL forced
        # exits use _m5_last_closed_end_ms as their execution barrier.
        self._m5_last_closed_open_ms[pair] = open_ms
        self._m5_last_closed_end_ms[pair] = open_ms + 300_000
        try:
            await self._apply_m5_position_ohlc(pair, open_ms, open_price, high, low, close_price)
            await self._save_active_state()
        except Exception:
            if previous_open is None:
                self._m5_last_closed_open_ms.pop(pair, None)
            else:
                self._m5_last_closed_open_ms[pair] = previous_open
            if previous_end is None:
                self._m5_last_closed_end_ms.pop(pair, None)
            else:
                self._m5_last_closed_end_ms[pair] = previous_end
            raise

    def _cache_live_signal_context(
        self, symbol: str, timeframe: str, candles: np.ndarray,
        *, trend_length: int | None = None, ema_filter_length: int | tuple[int, int] | None = None,
    ) -> None:
        """Precompute a small context once; WebSocket ticks then use scalar math."""
        key = f"{str(timeframe).upper()}:{normalize_symbol(symbol)}"
        if not isinstance(candles, np.ndarray) or candles.dtype.names is None or not candles.size:
            return
        selected_trend_length = volumatic.normalize_trend_length(
            self.trend_length if trend_length is None else trend_length
        )
        context = volumatic.prepare_live_visual_context(
            candles, symbol=symbol, timeframe=timeframe,
            trend_length=selected_trend_length,
            interval_ms=volumatic.TIMEFRAME_MS[str(timeframe).upper()],
            ema_filter_length=ema_filter_length,
        )
        if context is None:
            self._live_signal_candles.pop(key, None)
            self._live_signal_last_eval.pop(key, None)
            self._live_signal_seen.pop(key, None)
            return
        previous = self._live_signal_candles.get(key)
        same_live_candle = bool(
            previous
            and int(previous.get("entry_candle_open_time_ms") or 0)
                == int(context.get("entry_candle_open_time_ms") or 0)
            and previous.get("ema_filter_length") == context.get("ema_filter_length")
            and previous.get("trend_length") == context.get("trend_length")
        )
        # A repeated scanner refresh inside the same active candle must not
        # clear the per-candle bubble latch; otherwise a repaint can submit the
        # same direction more than once. The closed visual candle is immutable.
        if same_live_candle:
            return
        self._live_signal_candles[key] = context
        self._live_signal_last_eval[key] = 0.0
        self._live_signal_seen[key] = set()

    async def _monitor_active_positions(self) -> None:
        """Position protection/reconciliation has one owner: _reconcile_filled_real.

        Keeping a second protection installer here caused duplicate POST/alerts and
        could race with a WS close. This hook intentionally performs no REST work.
        """
        return

    async def _retry_signals(self) -> None:
        if not self.scan_enabled:
            if self._signal_retries:
                self._signal_retries.clear()
                await self._save_runtime_settings()
            return
        if (
            not self._signal_retries
            or self._real_route_waiting_user
            or self._binance_cooldown_remaining() > 0
            or self._real_ip_permission_blocked_for_current_route()
        ):
            return
        now = now_utc()
        for key, item in list(self._signal_retries.items()):
            if int(time.time() * 1000) >= int(item["expiry_ms"]):
                try:
                    # Expired confirmed-M15 signals must never open a late LIMIT.
                    outcome = await self._handle_signal(item["signal"], int(item["expiry_ms"]))
                except BinanceRateLimitError as exc:
                    self._was_in_binance_cooldown = True
                    await self._notify_binance_cooldown(exc, source="EXPIRED M15 SIGNAL RETRY", symbol=item["signal"].get("symbol"))
                    break
                except Exception as exc:
                    item["attempts"] = int(item.get("attempts") or 0) + 1
                    item["last_error"] = str(exc)[:500]
                    log.info("[SIGNAL RETRY] stale opposite-close %s deferred: %s", key, exc)
                    continue
                self._signal_retries.pop(key, None)
                self.last_processed_candles[key] = int(item["signal"].get("entry_candle_open_time_ms") or item["signal"]["signal_close_time_ms"])
                await self._record_event(
                    "SIGNAL_RETRY_EXPIRED", None,
                    pair=item["signal"].get("symbol"),
                    direction=item["signal"].get("direction"),
                    timeframe=item["signal"].get("timeframe"),
                    attempts=int(item.get("attempts") or 0), outcome=outcome,
                )
                continue
            retry_at = parse_iso(item.get("next_retry_at")) if item.get("next_retry_at") else None
            if retry_at is not None and now < retry_at:
                continue
            try:
                outcome = await self._handle_signal(item["signal"], int(item["expiry_ms"]))
                self.last_processed_candles[key] = int(item["signal"]["signal_close_time_ms"])
                self._signal_retries.pop(key, None)
                await self._save_runtime_settings()
                log.info("[SIGNAL RETRY] %s selesai | outcome=%s", key, outcome)
            except BinanceRateLimitError as exc:
                self._was_in_binance_cooldown = True
                await self._notify_binance_cooldown(exc, source="SIGNAL RETRY", symbol=item["signal"].get("symbol"))
                break
            except Exception as exc:
                attempts = int(item.get("attempts") or 0) + 1
                delay = min(120, max(5, 5 * (2 ** min(attempts - 1, 5))))
                item["attempts"] = attempts
                item["next_retry_at"] = iso_utc(now_utc() + timedelta(seconds=delay))
                item["last_error"] = str(exc)[:500]
                log.info("[SIGNAL RETRY] %s ditunda %ss | attempt=%s | %s", key, delay, attempts, exc)
                await self._record_event(
                    "SIGNAL_RETRY_DEFERRED", None,
                    pair=item["signal"].get("symbol"),
                    direction=item["signal"].get("direction"),
                    timeframe=item["signal"].get("timeframe"),
                    attempts=attempts, retry_in_seconds=delay, error=str(exc)[:300],
                )

    # ----------------------------- WebSocket ------------------------------
    def _current_price(self, symbol: str) -> Decimal | None:
        snapshot = self.prices.get(symbol)
        return snapshot.price if snapshot and snapshot.live else None

    async def _evaluate_live_visual_bubble(self, symbol: str, price: Decimal, event_time_ms: int) -> None:
        """Evaluate mode-B bubbles on WS ticks for scanned symbols and positions.

        The scanner subscribes the selected USDT perpetual universe in one
        batched WS request. Contexts are precomputed once per pair/candle, so
        each tick only performs scalar EMA2 + trend-flip math.
        """
        active = [
            t for t in self.active_trades.values()
            if t.pair == symbol and t.status in {"PENDING", "FILLED"}
        ]
        scanner_watch = self.scan_enabled and symbol in self._scanner_symbols
        if not active and not scanner_watch:
            return
        now_mono = time.monotonic()
        px = float(price)
        if not math.isfinite(px) or px <= 0:
            return
        timeframes = {t.timeframe for t in active}
        if scanner_watch:
            timeframes.add(self.timeframe)
        for tf in sorted(timeframes):
            if tf not in volumatic.TIMEFRAME_MS:
                continue
            # Do not let the selected scanner timeframe hijack a position that
            # belongs to another timeframe; active positions use their own key.
            key = f"{tf}:{symbol}"
            context = self._live_signal_candles.get(key)
            if context is None:
                continue
            live_open = int(context["entry_candle_open_time_ms"])
            live_close = int(context["entry_candle_close_time_ms"])
            event_ms = int(event_time_ms)
            if not (live_open <= event_ms < live_close):
                continue  # maintenance/scanner refreshes the context at the next candle
            if now_mono - self._live_signal_last_eval.get(key, 0.0) < 0.15:
                continue
            self._live_signal_last_eval[key] = now_mono
            if (
                context.get("ema_filter_length") != self.ema_filter_length
                or int(context.get("trend_length") or volumatic.DEFAULT_TREND_LENGTH) != self.trend_length
            ):
                # Runtime /EMA or /length change invalidates the old indicator snapshot.
                # A fresh strategy context will be built on the next scan/bar.
                continue
            signal = volumatic.evaluate_live_visual_context(context, px, now_ms=event_ms)
            if signal is None:
                continue
            try:
                outcome = await self._dispatch_mode_b_signal(
                    signal, live_close, source="MARKET_WEBSOCKET"
                )
                log.info(
                    "[LIVE BUBBLE] %s %s | visual_close=%s | limit=%s | outcome=%s",
                    symbol, signal.get("signal"), signal.get("visual_candle_close_price"),
                    signal.get("limit_price"), outcome,
                )
            except Exception as exc:
                # Keep the latch after ambiguous outcomes to prevent duplicate
                # POSTs. Queue one retry for transient local execution failures.
                log.exception("[LIVE BUBBLE] %s %s processing failed: %s", symbol, signal.get("signal"), exc)
                retry_key = f"{tf}:{symbol}"
                if retry_key not in self._signal_retries:
                    self._signal_retries[retry_key] = {
                        "signal": signal, "expiry_ms": live_close, "key": retry_key,
                        "attempts": 0, "last_error": str(exc)[:500],
                        "source": "MARKET_WEBSOCKET",
                    }

    @staticmethod
    def _ema_sma_seeded(values: np.ndarray, period: int) -> np.ndarray:
        """Use strategy.py's shared SMA-seeded EMA implementation."""
        return volumatic.ema_sma_seeded(values, period)

    @staticmethod
    def _ema_exit_periods(trade: Trade) -> tuple[int, int] | None:
        fast = trade.ema_exit_fast_length
        slow = trade.ema_exit_slow_length
        if fast is not None and slow is not None:
            try:
                fast_i, slow_i = int(fast), int(slow)
                if fast_i > 0 and slow_i > 0 and fast_i != slow_i:
                    return tuple(sorted((fast_i, slow_i)))
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            selected = volumatic.normalize_ema_filter_length(trade.ema_filter_length)
        except (TypeError, ValueError):
            return None
        return selected if isinstance(selected, tuple) else None

    def _bind_trade_h1_ema_config(self, trade: Trade) -> tuple[int, int] | None:
        """Backfill a missing H1 pair from a legacy trade or current dual /EMA config."""
        periods = self._ema_exit_periods(trade)
        if periods is not None:
            if trade.ema_exit_fast_length is None or trade.ema_exit_slow_length is None:
                trade.ema_exit_fast_length, trade.ema_exit_slow_length = periods
                trade.ema_exit_config_source = "LEGACY_TRADE_EMA_PAIR"
            return periods
        try:
            current = volumatic.normalize_ema_filter_length(self.ema_filter_length)
        except (TypeError, ValueError):
            current = None
        if not isinstance(current, tuple):
            return None
        trade.ema_exit_fast_length, trade.ema_exit_slow_length = current
        trade.ema_exit_config_source = "CURRENT_CONFIG_FALLBACK"
        if trade.ema_exit_state in {"DISABLED", "UNAVAILABLE", "UNINITIALIZED"}:
            trade.ema_exit_state = "UNINITIALIZED"
        trade.ema_exit_last_error = None
        log.info(
            "[EMA EXIT] H1 EMA pair bound from current config | %s %s EMA%s/%s source=%s",
            trade.pair, trade.direction, current[0], current[1], trade.ema_exit_config_source,
        )
        return current

    def _schedule_ema_exit_initialization(self, trade: Trade) -> None:
        """Start at most one low-priority H1 history warm-up per trade."""
        if trade.status != "FILLED" or trade.exchange_adopted:
            return
        if trade.ema_exit_state in {
            "ACTIVE", "ACTIVE_WITH_GAP", "EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY",
            "CLOSE_UNKNOWN", "CLEANUP_WAIT_API", "SUPERSEDED_BY_PROTECTION",
            "DISABLED", "UNAVAILABLE",
        }:
            return
        periods = self._ema_exit_periods(trade)
        if periods is None:
            trade.ema_exit_state = "DISABLED"
            trade.ema_exit_last_error = "Trade tidak memiliki konfigurasi dual EMA yang tersimpan."
            return
        if self._binance_cooldown_remaining() > 0:
            trade.ema_exit_state = "WAITING_API"
            trade.ema_exit_last_error = "H1 EMA warm-up menunggu Binance REST cooldown."
            return
        now = time.monotonic()
        last_attempt = self._ema_exit_last_retry.get(trade.trade_id, 0.0)
        if now - last_attempt < EMA_EXIT_INIT_RETRY_SECONDS:
            return
        existing = self._ema_exit_init_tasks.get(trade.trade_id)
        if existing is not None and not existing.done():
            return
        self._ema_exit_last_retry[trade.trade_id] = now
        task = asyncio.create_task(
            self._initialize_ema_exit_trade(trade.trade_id),
            name=f"ema-h1-init-{trade.pair}",
        )
        self._ema_exit_init_tasks[trade.trade_id] = task

    async def _initialize_ema_exit_trade(self, trade_id: str) -> None:
        """Seed/repair the H1 EMA exit state and replay any missed closed candles."""
        exit_enabled_at_start = self.h1_exit_enabled
        h1_generation_at_start = self._h1_toggle_generation
        try:
            async with self._ema_exit_init_semaphore:
                trade = self.active_trades.get(trade_id)
                if trade is None or trade.status != "FILLED" or trade.exchange_adopted:
                    return
                periods = self._ema_exit_periods(trade)
                if periods is None:
                    trade.ema_exit_state = "DISABLED"
                    trade.ema_exit_last_error = "Dual EMA tidak tersedia pada trade snapshot."
                    await self._save_active_state()
                    return
                fast_len, slow_len = periods
                # Four EMA periods provide a stable SMA-seeded warm-up, while
                # also replaying the interval since the last persisted H1 state.
                slow_bars = max(99, min(1500, slow_len * 4 + 12))
                saved_open = int(trade.ema_exit_last_open_ms or 0)
                filled_ms = int((trade.filled_at or trade.created_at).timestamp() * 1000)
                if saved_open:
                    replay_bars = max(99, int(max(0, int(time.time() * 1000) - saved_open) / H1_MS) + 4)
                    count = min(1500, max(slow_bars, replay_bars))
                else:
                    age_bars = max(0, int((int(time.time() * 1000) - filled_ms) / H1_MS) + 4)
                    count = min(1500, max(slow_bars, age_bars))
                if slow_len > count:
                    trade.ema_exit_state = "UNAVAILABLE"
                    trade.ema_exit_last_error = (
                        f"EMA slow {slow_len} membutuhkan lebih dari {count} candle H1; "
                        "histori Binance yang diminta tidak cukup."
                    )
                    await self._save_active_state()
                    await self.reply(
                        f"⚠️ EMA H1 EXIT BELUM AKTIF • {trade.pair}\n"
                        f"EMA: {fast_len}/{slow_len}\n"
                        f"Alasan: {trade.ema_exit_last_error}\n"
                        "SL/TP tetap aktif di Binance; periksa konfigurasi EMA/history."
                    )
                    return

                trade.ema_exit_state = "INITIALIZING"
                await self._save_active_state()
                candles = await self.rest.get_klines(
                    trade.pair, "1h", count, H1_MS, force_refresh=False
                )
                if not isinstance(candles, np.ndarray) or candles.size < slow_len:
                    raise RuntimeError(
                        f"Histori H1 tidak cukup untuk EMA{slow_len}: "
                        f"{len(candles) if isinstance(candles, np.ndarray) else 0}/{slow_len}."
                    )
                opens = np.asarray(candles["t"], dtype=np.int64)
                closes = np.asarray(candles["c"], dtype=np.float64)
                fast_values = self._ema_sma_seeded(closes, fast_len)
                slow_values = self._ema_sma_seeded(closes, slow_len)
                valid = np.isfinite(fast_values) & np.isfinite(slow_values)
                valid_indices = np.flatnonzero(valid)
                if valid_indices.size == 0:
                    raise RuntimeError("EMA H1 belum memiliki warm-up yang valid.")

                # If a legacy/opened trade predates the available history window,
                # its past cross cannot be reconstructed safely. Resume from the
                # latest confirmed candle and surface the gap instead of inventing
                # an exit signal from the current EMA relationship.
                first_valid = int(valid_indices[0])
                history_first_open = int(opens[first_valid])
                uncovered_gap = False
                if saved_open and history_first_open > saved_open + H1_MS:
                    uncovered_gap = True
                elif not saved_open and history_first_open > (filled_ms // H1_MS) * H1_MS:
                    uncovered_gap = True

                start_index = first_valid + 1
                if saved_open:
                    start_index = max(start_index, int(np.searchsorted(opens, saved_open, side="right")))
                elif not uncovered_gap:
                    fill_bucket = (filled_ms // H1_MS) * H1_MS
                    start_index = max(start_index, int(np.searchsorted(opens, fill_bucket, side="left")))

                triggered = False
                for i in range(start_index, len(opens)):
                    if not (np.isfinite(fast_values[i - 1]) and np.isfinite(slow_values[i - 1])
                            and np.isfinite(fast_values[i]) and np.isfinite(slow_values[i])):
                        continue
                    candle_close_ms = int(opens[i]) + H1_MS
                    if candle_close_ms <= filled_ms:
                        continue
                    previous_fast = float(fast_values[i - 1])
                    previous_slow = float(slow_values[i - 1])
                    current_fast = float(fast_values[i])
                    current_slow = float(slow_values[i])
                    bearish_cross = current_fast < current_slow and previous_fast >= previous_slow
                    bullish_cross = current_fast > current_slow and previous_fast <= previous_slow
                    trade.ema_exit_last_open_ms = int(opens[i])
                    trade.ema_exit_last_fast = Decimal(str(current_fast))
                    trade.ema_exit_last_slow = Decimal(str(current_slow))
                    should_exit = (
                        (trade.direction == "LONG" and bearish_cross)
                        or (trade.direction == "SHORT" and bullish_cross)
                    )
                    if (
                        should_exit and exit_enabled_at_start and self.h1_exit_enabled
                        and self._h1_toggle_generation == h1_generation_at_start
                    ):
                        reason = "EMA_H1_BEARISH_CROSS" if trade.direction == "LONG" else "EMA_H1_BULLISH_CROSS"
                        trade.ema_exit_state = "EXIT_PENDING"
                        trade.ema_exit_trigger_close_ms = candle_close_ms
                        trade.ema_exit_trigger_price = Decimal(str(float(closes[i])))
                        trade.ema_exit_reason = reason
                        trade.ema_exit_last_error = None
                        triggered = True
                        log.warning(
                            "[EMA EXIT] recovered H1 inverse cross | %s %s EMA%s/%s close=%s",
                            trade.pair, trade.direction, fast_len, slow_len,
                            trade.ema_exit_trigger_price,
                        )
                        break

                if not triggered:
                    last_index = int(valid_indices[-1])
                    trade.ema_exit_last_open_ms = int(opens[last_index])
                    trade.ema_exit_last_fast = Decimal(str(float(fast_values[last_index])))
                    trade.ema_exit_last_slow = Decimal(str(float(slow_values[last_index])))
                    trade.ema_exit_state = "ACTIVE_WITH_GAP" if uncovered_gap else "ACTIVE"
                    trade.ema_exit_last_error = (
                        "Sebagian riwayat H1 sebelum warm-up tidak tersedia; exit dilanjutkan dari candle terbaru. "
                        "Cross yang terjadi saat bot tidak aktif di luar histori ini tidak dapat direkonstruksi."
                        if uncovered_gap else None
                    )
                await self._save_active_state()
                await self._sync_ws_symbols()
                if uncovered_gap:
                    await self.reply(
                        f"⚠️ EMA H1 HISTORY GAP • {trade.pair} {trade.direction}\n"
                        f"EMA: {fast_len}/{slow_len}\n"
                        "Histori candle sebelum warm-up tidak cukup untuk merekonstruksi semua cross saat bot tidak aktif.\n"
                        "Exit EMA tetap aktif untuk cross baru; SL/TP tetap dipertahankan. Periksa posisi ini."
                    )
                if (
                    triggered and trade.ema_exit_state == "EXIT_PENDING"
                    and self.h1_exit_enabled
                    and self._h1_toggle_generation == h1_generation_at_start
                ):
                    if not trade.real_enabled:
                        await self._finalize_trade(
                            trade, "CLOSED", trade.ema_exit_trigger_price,
                            trade.ema_exit_reason or "EMA_H1_INVERSE_CROSS",
                        )
                    else:
                        await self._sync_ws_symbols()
        except BinanceRateLimitError as exc:
            trade = self.active_trades.get(trade_id)
            if trade is not None and trade.status == "FILLED":
                trade.ema_exit_state = "WAITING_API"
                trade.ema_exit_last_error = str(exc)[:400]
                await self._save_active_state()
            log.info("[EMA EXIT] H1 initialization deferred by rate governor | trade=%s | %s", trade_id, exc)
        except Exception as exc:
            trade = self.active_trades.get(trade_id)
            if trade is not None and trade.status == "FILLED":
                trade.ema_exit_state = "INIT_RETRY"
                trade.ema_exit_last_error = str(exc)[:500]
                await self._save_active_state()
            log.warning("[EMA EXIT] H1 initialization failed | trade=%s | %s", trade_id, exc)
        finally:
            current = asyncio.current_task()
            if self._ema_exit_init_tasks.get(trade_id) is current:
                self._ema_exit_init_tasks.pop(trade_id, None)

    async def _finalize_ema_exit_after_flat(
        self, trade: Trade, reason: str | None = None, *, market_close_confirmed: bool = False,
    ) -> None:
        """Position is confirmed flat; only now cancel remaining closePosition protections."""
        if trade.protection_exit_reason in {"STOP_LOSS", "TAKE_PROFIT"}:
            final_reason = trade.protection_exit_reason
        elif market_close_confirmed:
            final_reason = trade.ema_exit_reason or reason or "M15_FORCED_EXIT"
        else:
            final_reason = reason or ("TP_SL_EXIT_RECONCILED" if trade.protection_state == "ACTIVE" else "EXTERNAL_CLOSE_RECONCILED")
        keep = None
        if final_reason == "STOP_LOSS":
            keep = "SL"
        elif final_reason == "TAKE_PROFIT":
            keep = "TP"
        if not await self._cancel_real_protections(trade, keep_triggered=keep):
            trade.protection_exit_reason = final_reason
            trade.ema_exit_state = "CLEANUP_WAIT_API"
            await self._save_active_state()
            return
        await self._finalize_trade(
            trade, "CLOSED", self._current_price(trade.pair) or trade.fill_price or trade.entry,
            final_reason,
        )

    async def _reconcile_ema_exit_close(self, trade: Trade) -> None:
        """Resolve a possibly-sent MARKET close by its stable clientOrderId; never POST twice."""
        client_id = str(trade.ema_exit_client_order_id or "").strip()
        if not client_id:
            trade.ema_exit_state = "CLOSE_UNKNOWN"
            trade.ema_exit_last_error = "Close state ambigu tetapi clientOrderId tidak tersimpan; POST ulang dikunci."
            await self._save_active_state()
            return
        try:
            order = await self.real.get_order(trade.pair, client_order_id=client_id)
        except BinanceAPIError as exc:
            if exc.code != -2013:
                raise
            # An absent order is not enough to prove that the original POST never
            # reached Binance. Check exposure; if still open, keep SL/TP and do not
            # manufacture a duplicate MARKET order.
            position = await self.real.get_position(trade.pair, trade.entry_side)
            if position is None:
                await self._finalize_ema_exit_after_flat(trade)
            else:
                trade.ema_exit_state = "CLOSE_UNKNOWN"
                trade.ema_exit_last_error = (
                    "Binance belum menemukan close clientOrderId, tetapi posisi masih terbuka. "
                    "Tidak ada POST ulang otomatis; SL/TP tetap aktif. Perlu verifikasi manual bila berlarut."
                )
                await self._save_active_state()
                log.error("[EMA EXIT] ambiguous close remains open; no duplicate MARKET POST | %s %s", trade.pair, trade.direction)
            return

        status = str(order.get("status") or "UNKNOWN").upper()
        trade.ema_exit_order_id = int(order.get("orderId")) if order.get("orderId") not in (None, "") else trade.ema_exit_order_id
        trade.ema_exit_order_status = status
        await self._save_active_state()
        position = await self.real.get_position(trade.pair, trade.entry_side)
        if position is None:
            await self._finalize_ema_exit_after_flat(
                trade, market_close_confirmed=(status == "FILLED"),
            )
            return
        if status in {"NEW", "PARTIALLY_FILLED", "UNKNOWN"}:
            trade.ema_exit_state = "CLOSE_VERIFY"
            trade.ema_exit_last_error = f"Close order masih {status}; menunggu konfirmasi posisi flat."
            await self._save_active_state()
            return
        if status in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}:
            trade.ema_exit_state = "CLOSE_UNKNOWN"
            trade.ema_exit_last_error = (
                f"Close order berstatus {status}, tetapi posisi arah {trade.direction} masih terbuka. "
                "Bot tidak mengirim MARKET kedua secara otomatis agar tidak menutup exposure tambahan."
            )
            await self._save_active_state()
            log.error("[EMA EXIT] terminal close order but position still open | %s %s | %s", trade.pair, trade.direction, status)
            return

    async def _process_ema_exit_real(self, trade: Trade) -> None:
        """Execute/reconcile one confirmed H1 inverse-EMA exit after its M5 ordering barrier."""
        if not trade.real_enabled or trade.status != "FILLED":
            return
        trigger_close_ms = int(trade.ema_exit_trigger_close_ms or 0)
        if trigger_close_ms and self._m5_last_closed_end_ms.get(trade.pair, 0) < trigger_close_ms:
            return
        if self._real_ip_permission_blocked_for_current_route():
            return
        if self._binance_cooldown_remaining() > 0:
            return
        lock = self._ema_exit_close_locks.setdefault(trade.trade_id, asyncio.Lock())
        async with lock:
            if trade.status != "FILLED":
                return
            if trade.ema_exit_state in {"CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN"}:
                now_mono = time.monotonic()
                interval = (
                    EMA_EXIT_UNKNOWN_RECHECK_SECONDS
                    if trade.ema_exit_state in {"CLOSE_SUBMITTING", "CLOSE_UNKNOWN"}
                    else EMA_EXIT_RECONCILE_SECONDS
                )
                if now_mono - self._ema_exit_close_last_check.get(trade.trade_id, 0.0) < interval:
                    return
                self._ema_exit_close_last_check[trade.trade_id] = now_mono
                await self._reconcile_ema_exit_close(trade)
                return
            if trade.ema_exit_state != "EXIT_PENDING":
                return
            if (
                trade.protection_exit_reason in {"STOP_LOSS", "TAKE_PROFIT"}
                or trade.sl_algo_status.upper() in {"TRIGGERED", "FINISHED"}
                or trade.tp_algo_status.upper() in {"TRIGGERED", "FINISHED"}
            ):
                trade.ema_exit_state = "SUPERSEDED_BY_PROTECTION"
                trade.ema_exit_last_error = "SL/TP Binance terpicu; EMA market close dibatalkan."
                await self._save_active_state()
                return
            if not trade.ema_exit_client_order_id:
                identity = f"{trade.trade_id}|{trade.ema_exit_trigger_close_ms or 0}|{trade.ema_exit_reason or ''}"
                trade.ema_exit_client_order_id = "emaexit" + hashlib.sha256(identity.encode()).hexdigest()[:22]
            trade.ema_exit_attempts += 1
            trade.ema_exit_last_error = None
            await self._save_active_state()
            reference = trade.ema_exit_trigger_price or self._current_price(trade.pair) or trade.fill_price or trade.entry
            try:
                await self._close_trade(
                    trade, reference,
                    trade.ema_exit_reason or "M15_FORCED_EXIT",
                    keep_protections_until_flat=True,
                    client_order_id=trade.ema_exit_client_order_id,
                )
            except BinanceRateLimitError as exc:
                # If the MARKET order itself was rate-limited or preflight was
                # blocked, it was not accepted. If it had been accepted, the
                # state was already moved to CLOSE_VERIFY before verification.
                if trade.ema_exit_state == "CLOSE_SUBMITTING":
                    trade.ema_exit_state = "EXIT_PENDING"
                trade.ema_exit_last_error = str(exc)[:500]
                await self._save_active_state()
                raise
            except BinanceAPIError as exc:
                if exc.code == -2015:
                    if trade.ema_exit_state == "CLOSE_SUBMITTING":
                        # HTTP 401 means Binance rejected the request; it was not a
                        # successful/ambiguous close. Keep the confirmed trigger queued.
                        trade.ema_exit_state = "EXIT_PENDING"
                    trade.ema_exit_last_error = str(exc)[:500]
                    await self._save_active_state()
                    await self._mark_real_ip_permission_blocked(exc, symbol=trade.pair)
                    return
                if trade.ema_exit_state == "CLOSE_SUBMITTING":
                    trade.ema_exit_state = "CLOSE_UNKNOWN"
                trade.ema_exit_last_error = str(exc)[:500]
                await self._save_active_state()
                log.exception("[EMA EXIT] close operation needs reconciliation | %s %s", trade.pair, trade.direction)
            except Exception as exc:
                if trade.ema_exit_state == "CLOSE_SUBMITTING":
                    trade.ema_exit_state = "CLOSE_UNKNOWN"
                trade.ema_exit_last_error = str(exc)[:500]
                await self._save_active_state()
                log.exception("[EMA EXIT] close operation needs reconciliation | %s %s", trade.pair, trade.direction)
            else:
                # _close_trade may leave the ledger open only while Algo cleanup
                # is rate-limited; its CANCEL_WAIT_API state is handled by the
                # existing position reconciler without exposing the position.
                if trade.status == "FILLED" and trade.protection_state == "CANCEL_WAIT_API":
                    trade.ema_exit_state = "CLEANUP_WAIT_API"
                    await self._save_active_state()

    async def _process_ema_exit_candle(self, symbol: str, kline: dict[str, Any]) -> None:
        """Consume only a confirmed H1 close; intrabar EMA crosses are ignored."""
        if not isinstance(kline, dict) or kline.get("i") != "1h" or kline.get("x") is not True:
            return
        try:
            open_ms = int(kline["t"])
            close_ms = open_ms + H1_MS
            close_price = Decimal(str(kline["c"]))
            if not close_price.is_finite() or close_price <= 0:
                return
        except (KeyError, TypeError, ValueError, InvalidOperation, OverflowError):
            return

        changed = False
        for trade in list(self.active_trades.values()):
            if (
                trade.pair != symbol or trade.status != "FILLED" or trade.exchange_adopted
                or self._ema_exit_periods(trade) is None
            ):
                continue
            if trade.ema_exit_state in {"EXIT_PENDING", "CLOSE_SUBMITTING", "CLOSE_VERIFY", "CLOSE_UNKNOWN", "CLEANUP_WAIT_API", "SUPERSEDED_BY_PROTECTION", "DISABLED", "UNAVAILABLE"}:
                continue
            if trade.ema_exit_state not in {"ACTIVE", "ACTIVE_WITH_GAP"}:
                self._schedule_ema_exit_initialization(trade)
                continue
            last_open = int(trade.ema_exit_last_open_ms or 0)
            if open_ms <= last_open:
                continue  # duplicate close event after reconnect
            if last_open <= 0 or open_ms != last_open + H1_MS:
                trade.ema_exit_state = "BACKFILL_PENDING"
                trade.ema_exit_last_error = (
                    f"H1 event gap: last={last_open}, current={open_ms}; reconstructing closed candles."
                )
                changed = True
                self._schedule_ema_exit_initialization(trade)
                continue
            if trade.ema_exit_last_fast is None or trade.ema_exit_last_slow is None:
                trade.ema_exit_state = "INIT_RETRY"
                self._schedule_ema_exit_initialization(trade)
                changed = True
                continue
            periods = self._ema_exit_periods(trade)
            if periods is None:
                trade.ema_exit_state = "DISABLED"
                continue
            fast_len, slow_len = periods
            alpha_fast = 2.0 / (fast_len + 1.0)
            alpha_slow = 2.0 / (slow_len + 1.0)
            previous_fast = float(trade.ema_exit_last_fast)
            previous_slow = float(trade.ema_exit_last_slow)
            current_fast = previous_fast + alpha_fast * (float(close_price) - previous_fast)
            current_slow = previous_slow + alpha_slow * (float(close_price) - previous_slow)
            bearish_cross = current_fast < current_slow and previous_fast >= previous_slow
            bullish_cross = current_fast > current_slow and previous_fast <= previous_slow
            trade.ema_exit_last_open_ms = open_ms
            trade.ema_exit_last_fast = Decimal(str(current_fast))
            trade.ema_exit_last_slow = Decimal(str(current_slow))
            changed = True
            should_exit = (
                (trade.direction == "LONG" and bearish_cross)
                or (trade.direction == "SHORT" and bullish_cross)
            )
            if not self.h1_exit_enabled:
                continue  # update EMA baseline only; ignore H1 exit crosses while /h1 is OFF
            if not should_exit or close_ms <= int((trade.filled_at or trade.created_at).timestamp() * 1000):
                continue
            reason = "EMA_H1_BEARISH_CROSS" if trade.direction == "LONG" else "EMA_H1_BULLISH_CROSS"
            trade.ema_exit_state = "EXIT_PENDING"
            trade.ema_exit_trigger_close_ms = close_ms
            trade.ema_exit_trigger_price = close_price
            trade.ema_exit_reason = reason
            trade.ema_exit_last_error = None
            log.warning(
                "[EMA EXIT] confirmed H1 inverse cross | %s %s EMA%s/%s close=%s | SL=%s TP=%s remain armed",
                trade.pair, trade.direction, fast_len, slow_len, close_price,
                trade.stop_loss, trade.take_profit,
            )
            if not trade.real_enabled:
                # Paper mirrors backtest's H1-close price. Earlier local SL/TP
                # handling removes the trade before this callback can reach it.
                live = self.prices.get(symbol)
                fresh = live is not None and int(time.time() * 1000) - live.event_time_ms < 10_000
                await self._finalize_trade(trade, "CLOSED", live.price if fresh else close_price, reason)
            else:
                await self.reply(
                    f"🔔 EMA H1 EXIT DETECTED • {trade.pair} {trade.direction}\n"
                    f"EMA: {fast_len}/{slow_len}\n"
                    f"H1 close: {fmt_price(close_price)}\n"
                    f"SL: {fmt_price(trade.stop_loss)} · TP: {fmt_price(trade.take_profit)}\n"
                    "SL/TP tetap aktif sampai MARKET close terkonfirmasi."
                )
        if changed:
            await self._save_active_state()
            await self._sync_ws_symbols()

    async def _h1_trend(self, pair: str) -> tuple[str | None, int]:
        """H1 Volumatic line colour (trend) on the last closed H1 candle: LONG=blue, SHORT=orange/red."""
        rows = await self.rest.get_klines(
            pair, "1h", self._kline_history_limit(self.trend_length, volumatic.SUPERTREND_ATR_LENGTH),
            H1_MS, force_refresh=True,
        )
        if rows is None or len(rows) < 5:
            return None, 0
        closed = rows[rows["t"] + H1_MS <= int(time.time() * 1000)]
        state = volumatic.prepare_bubble_trace_state(closed, trend_length=self.trend_length)
        if not state:
            return None, 0
        return ("LONG" if state["trend"] > 0 else "SHORT"), int(closed["t"][-1]) + H1_MS

    def _h1_tick(self, pair: str) -> None:
        """Once per H1 close, re-check managed pairs for an opposite H1 bubble (piggybacks on the H4 stream)."""
        boundary = (int(time.time() * 1000) // H1_MS) * H1_MS
        if self._h1_checked.get(pair) == boundary or not any(
            t.pair == pair and t.timeframe == SIGNAL_TF and t.status in {"PENDING", "FILLED"}
            for t in self.active_trades.values()
        ):
            return
        self._h1_checked[pair] = boundary
        task = asyncio.create_task(self._check_h1_opposite_bubble(pair, boundary), name=f"h1-bubble-{pair}")
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    async def _check_h1_opposite_bubble(self, pair: str, boundary: int) -> None:
        try:
            trend, close_ms = await self._h1_trend(pair)
        except Exception as exc:
            self._h1_checked.pop(pair, None)  # retry on the next stream event
            log.info("[H1 BUBBLE] %s cek ditunda: %s", pair, str(exc)[:160])
            return
        if trend is None:
            return
        bubble = {
            "direction": trend, "signal": "BLUE" if trend == "LONG" else "RED", "tf": "H1",
            "bubble_time_ms": close_ms - H1_MS, "confirmation_time_ms": close_ms,
        }
        # H1 Volumatic bubbles are not exits in v2.4.0. Filled positions use
        # only the confirmed inverse EMA9/21 cross in _process_ema_exit_candle.

    async def _on_kline(self, symbol: str, kline: dict[str, Any]) -> None:
        """Route M15 pending-trace, M5 fixed-protection, and H1 EMA-exit candles."""
        if not isinstance(kline, dict):
            return
        self.rest.update_kline_from_ws(symbol, kline)
        interval = str(kline.get("i") or "").lower()
        pair = normalize_symbol(symbol)
        if interval == SIGNAL_API:
            await self._handle_closed_m15_bubble(pair, kline)
        elif interval == "5m":
            await self._process_m5_position_candle(pair, kline)
        elif interval == "1h":
            await self._process_ema_exit_candle(pair, kline)

    async def _on_price(self, symbol: str, price: Decimal, event_time_ms: int, aggregate_trade_id: int = -1) -> None:
        """Update live price and trigger M15 close-level retests immediately."""
        symbol = normalize_symbol(symbol)
        key = (int(event_time_ms), int(aggregate_trade_id))
        previous_key = self._last_market_event_key.get(symbol)
        if previous_key is not None and key <= previous_key:
            return
        self._last_market_event_key[symbol] = key
        self.prices[symbol] = PriceSnapshot(symbol, price, int(event_time_ms), now_utc())
        self._check_loss_cut(symbol, price)
        if aggregate_trade_id >= 0:
            self._check_paper_sltp(symbol, price, int(event_time_ms))
        await self._check_signal_trace_touch(symbol, price)

    def _check_paper_sltp(self, symbol: str, price: Decimal, event_time_ms: int) -> None:
        """SL/TP paper dipicu harga transaksi live; fill di harga tick pemicu."""
        for trade in list(self.active_trades.values()):
            if trade.pair != symbol or trade.status != "FILLED" or trade.real_enabled or trade.trade_id in self._paper_closing:
                continue
            if event_time_ms < int((trade.filled_at or trade.created_at).timestamp() * 1000):
                continue
            reason = self._exit_by_levels(trade.direction, price, trade.stop_loss or trade.reference_sl, trade.take_profit)
            if reason is None:
                continue
            self._paper_closing.add(trade.trade_id)
            task = asyncio.create_task(self._finalize_trade(trade, "CLOSED", price, reason))
            self._paper_close_tasks.add(task)
            task.add_done_callback(self._paper_close_tasks.discard)

    async def _check_signal_trace_touch(self, symbol: str, price: Decimal) -> None:
        """Watch target retests independently while new-entry scanning is armed."""
        if not self.scan_enabled:
            return
        now = now_utc()
        for trade in list(self.active_trades.values()):
            if (
                trade.pair == symbol and self._is_resting_limit(trade)
                and not trade.pending_cancel_reason and trade.take_profit is not None
                and (price >= trade.take_profit if trade.direction == "LONG" else price <= trade.take_profit)
            ):
                await self._cancel_resting_limit(trade, "TP_REACHED_BEFORE_LIMIT_FILL")
                continue
            if (
                trade.pair != symbol or trade.status != "PENDING"
                or trade.entry_inflight or trade.real_enabled or trade.entry_touch_missed
                or trade.pending_cancel_reason == "SCANNER_OFF"
                or trade.strategy_version != volumatic.STRATEGY_VERSION
            ):
                continue
            if now >= trade.expires_at:
                await self._cancel_pending_trade(trade, "SIGNAL_TRACE_EXPIRED_4_M15_CANDLES")
                continue
            target = trade.entry
            touched = False
            if trade.mirror_trade:
                stop_level = trade.stop_loss or trade.reference_sl
                take_level = trade.take_profit
                crossed = (
                    stop_level is not None and take_level is not None and (
                        (trade.direction == "LONG" and (price <= stop_level or price >= take_level))
                        or (trade.direction == "SHORT" and (price >= stop_level or price <= take_level))
                    )
                )
                if crossed:
                    await self._cancel_pending_trade(trade, "MIRROR_INVALIDATED_BEFORE_ENTRY_LEVEL_CROSSED")
                    await self._record_event(
                        "MIRROR_PENDING_CANCELED_LEVEL_CROSSED", None,
                        pair=trade.pair, direction=trade.direction, live_price=decimal_to_str(price),
                        entry=decimal_to_str(trade.entry), stop_loss=decimal_to_str(stop_level),
                        take_profit=decimal_to_str(take_level),
                    )
                    continue
            if trade.mirror_trade and MIRROR_ENTRY_AT_LEVEL:
                if not trade.entry_cross_from:
                    if price == target:
                        touched = True
                    else:
                        trade.entry_cross_from = "ABOVE" if price > target else "BELOW"
                        await self._record_event(
                            "M15_SIGNAL_TRACE_ARMED", trade,
                            side_of_entry=trade.entry_cross_from, live_price=decimal_to_str(price),
                        )
                        await self._save_active_state()
                elif trade.entry_cross_from == "ABOVE":
                    touched = price <= target
                else:
                    touched = price >= target
            elif not trade.entry_touch_armed:
                if trade.direction == "LONG":
                    if price > target:
                        trade.entry_touch_armed = True
                        await self._record_event(
                            "M15_SIGNAL_TRACE_ARMED", trade,
                            side_of_entry="ABOVE", live_price=decimal_to_str(price),
                        )
                        await self._save_active_state()
                    else:
                        touched = True  # price at/below target: better LONG entry
                else:
                    if price < target:
                        trade.entry_touch_armed = True
                        await self._record_event(
                            "M15_SIGNAL_TRACE_ARMED", trade,
                            side_of_entry="BELOW", live_price=decimal_to_str(price),
                        )
                        await self._save_active_state()
                    else:
                        touched = True  # price at/above target: better SHORT entry
            elif trade.direction == "LONG":
                touched = price <= target
            else:
                touched = price >= target

            if not touched:
                continue
            await self._record_event(
                "M15_SIGNAL_TRACE_TOUCHED", trade,
                entry_price=decimal_to_str(target), live_price=decimal_to_str(price),
                execution="LIMIT" if trade.real_intent else "PAPER_MARKET_SIM",
            )
            if trade.real_intent:
                self._schedule_market_entry(trade, price, volumatic.SIGNAL_MODE)
            else:
                self._schedule_paper_touch_entry(trade, price, volumatic.SIGNAL_MODE)

    async def _fill_paper_entry_if_capacity(self, trade: Trade, price: Decimal, source: str) -> bool:
        """Fill PAPER entry at the observed tick when a slot is free. False = blocked (trade cancelled)."""
        if trade.status != "PENDING":
            return True
        if len(self._active_slot_projection()) >= self.max_active_trades:
            await self._record_event(
                "ENTRY_BLOCKED_MAX_ACTIVE_POSITIONS", trade,
                active_positions=len(self._active_slot_projection()),
                max_active_positions=self.max_active_trades,
            )
            await self._cancel_pending_trade(trade, "MAX_ACTIVE_POSITIONS_REACHED")
            return False
        stop = trade.reference_sl or trade.stop_loss
        if stop is None or (
            trade.direction == "LONG" and price <= stop
        ) or (
            trade.direction == "SHORT" and price >= stop
        ):
            await self._cancel_pending_trade(trade, "PRICE_BEYOND_SL_BEFORE_PAPER_ENTRY")
            return False
        trade.entry_trigger_price = price
        trade.entry_triggered_at = now_utc()
        await self._mark_filled(trade, price, source, filled_at=now_utc())
        await self._record_event(
            "PAPER_MARKET_TOUCH_FILLED", trade,
            target_entry=decimal_to_str(trade.entry),
            market_trigger_price=decimal_to_str(price),
            fill_price=decimal_to_str(trade.fill_price),
        )
        return True

    def _schedule_paper_touch_entry(self, trade: Trade, price: Decimal, source: str) -> None:
        if trade.pair in self._fc_flush_pairs:
            return
        if (
            not self._running or not self.scan_enabled or trade.status != "PENDING" or trade.entry_inflight
            or trade.real_intent or trade.real_enabled or trade.pending_cancel_reason == "SCANNER_OFF"
        ):
            return
        trade.entry_inflight = True
        trade.entry_triggered_at = now_utc()
        trade.entry_trigger_price = price
        task = asyncio.create_task(
            self._execute_paper_touch_entry(trade, source),
            name=f"paper-touch-entry-{trade.pair}",
        )
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    async def _execute_paper_touch_entry(self, trade: Trade, source: str) -> None:
        try:
            async with self._entry_exec_lock:
                if trade.status != "PENDING":
                    return
                if trade.pending_cancel_reason == "SCANNER_OFF" or not self.scan_enabled:
                    await self._cancel_pending_trade(trade, "SCANNER_OFF_BEFORE_PAPER_ENTRY")
                    return
                if now_utc() >= trade.expires_at:
                    await self._cancel_pending_trade(trade, "SIGNAL_TRACE_EXPIRED_BEFORE_PAPER_FILL")
                    return
                if self._autostop_triggered:
                    await self._cancel_pending_trade(trade, "AUTOSTOP_BEFORE_ENTRY")
                    return
                if len(self._active_slot_projection()) >= self.max_active_trades:
                    await self._record_event(
                        "ENTRY_BLOCKED_MAX_ACTIVE_POSITIONS", trade,
                        active_positions=len(self._active_slot_projection()),
                        max_active_positions=self.max_active_trades,
                    )
                    await self._cancel_pending_trade(trade, "MAX_ACTIVE_POSITIONS_REACHED")
                    return
                if any(
                    other is not trade and other.pair == trade.pair
                    and other.status in {"PENDING", "FILLED"}
                    for other in self.active_trades.values()
                ):
                    await self._cancel_pending_trade(trade, "DUPLICATE_ACTIVE_SYMBOL")
                    return
                # PAPER simulates a MARKET order at the observed touch tick,
                # not a resting LIMIT fill at the theoretical target. TP is then
                # calculated from this simulated average fill and initial risk.
                if not self.scan_enabled or trade.pending_cancel_reason == "SCANNER_OFF":
                    await self._cancel_pending_trade(trade, "SCANNER_OFF_BEFORE_PAPER_COMMIT")
                    return
                market_fill = trade.entry_trigger_price or trade.entry
                stop = trade.reference_sl or trade.stop_loss
                if stop is None or (
                    trade.direction == "LONG" and market_fill <= stop
                ) or (
                    trade.direction == "SHORT" and market_fill >= stop
                ):
                    await self._cancel_pending_trade(trade, "PRICE_BEYOND_SL_BEFORE_PAPER_ENTRY")
                    return
                await self._mark_filled(trade, market_fill, source, filled_at=now_utc())
                await self._record_event(
                    "PAPER_MARKET_TOUCH_FILLED", trade,
                    target_entry=decimal_to_str(trade.entry),
                    market_trigger_price=decimal_to_str(market_fill),
                    fill_price=decimal_to_str(trade.fill_price),
                )
                await self._save_active_state()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("[PAPER ENTRY] %s gagal diproses: %s", trade.pair, exc)
        finally:
            trade.entry_inflight = False
            if (not self.scan_enabled or trade.pending_cancel_reason == "SCANNER_OFF") and trade.status == "PENDING":
                try:
                    await self._cancel_pending_trade(trade, "SCANNER_OFF")
                except Exception as exc:
                    log.warning("[SCAN OFF] deferred PAPER trace cleanup %s failed: %s", trade.pair, exc)

    @staticmethod
    def _exchange_event_time(row: dict[str, Any]) -> datetime:
        """Best available exchange timestamp, falling back to current UTC."""
        for key in ("updateTime", "time", "T", "E", "T"):
            raw = row.get(key)
            if raw in (None, "", 0, "0"):
                continue
            try:
                value = float(raw)
                if value > 10_000_000_000:
                    value /= 1000.0
                return datetime.fromtimestamp(value, tz=timezone.utc)
            except (TypeError, ValueError, OSError, OverflowError):
                continue
        return now_utc()

    @staticmethod
    def _exchange_position_direction(row: dict[str, Any], amount: Decimal | None = None) -> str | None:
        side = str(row.get("positionSide") or row.get("ps") or "BOTH").upper()
        if side == "LONG":
            return "LONG"
        if side == "SHORT":
            return "SHORT"
        if amount is None:
            raw = row.get("positionAmt", row.get("pa", "0"))
            try:
                amount = parse_signed_decimal(str(raw or "0"))
            except Exception:
                return None
        if amount > 0:
            return "LONG"
        if amount < 0:
            return "SHORT"
        return None

    def _refresh_real_position_cache(self, symbol: str) -> None:
        rows = [
            dict(row) for (pair, _side), row in self.exchange_positions.items()
            if pair == symbol
        ]
        if rows:
            self.real.last_positions[symbol] = rows
            self.real.last_positions_at[symbol] = time.monotonic()
        else:
            self.real.last_positions.pop(symbol, None)
            self.real.last_positions_at[symbol] = time.monotonic()

    def _find_real_trade(self, symbol: str, direction: str) -> Trade | None:
        return next((
            trade for trade in self.active_trades.values()
            if trade.real_enabled and trade.pair == symbol
            and trade.direction == direction and trade.status in {"PENDING", "FILLED"}
        ), None)

    def _new_exchange_adopted_trade(
        self,
        *,
        symbol: str,
        direction: str,
        entry: Decimal,
        quantity: Decimal,
        position_side: str,
        source: str,
        status: str = "FILLED",
        signal_time: datetime | None = None,
        leverage: int | None = None,
        margin: Decimal | None = None,
        client_order_id: str | None = None,
        order_id: int | None = None,
        order_status: str = "FILLED",
        executed_qty: Decimal | None = None,
        preserve_gtc: bool = False,
    ) -> Trade:
        """Create an in-memory view from live Binance state, never from old local files."""
        stamp = signal_time or now_utc()
        lev = max(1, int(leverage or self.leverage or DEFAULT_LEVERAGE))
        notional = abs(quantity) * entry if quantity > 0 and entry > 0 else Decimal("0")
        margin_value = margin if margin is not None and margin > 0 else (
            notional / Decimal(lev) if notional > 0 else self.margin_usdt
        )
        direction = direction.upper()
        order_is_still_open = status == "PENDING" or order_status in {"NEW", "PARTIALLY_FILLED"}
        order_created_at = stamp if order_is_still_open else None
        expiry_anchor = order_created_at or stamp
        try:
            current_ema_config = volumatic.normalize_ema_filter_length(self.ema_filter_length)
        except (TypeError, ValueError):
            current_ema_config = None
        adopted_h1_pair = current_ema_config if isinstance(current_ema_config, tuple) else None
        return Trade(
            trade_id=generate_trade_id(symbol),
            session_id=self.session_id,
            pair=symbol,
            direction=direction,
            # Exchange-adopted positions are shown/reconciled only. New strategy
            # rules are never retroactively attached to untracked live exposure.
            timeframe=SIGNAL_TF,
            trend_length=self.trend_length,
            signal="BLUE" if direction == "LONG" else "RED",
            signal_time=stamp,
            bubble_price=entry,
            signal_atr=None,
            reference_sl=None,
            entry=entry,
            expires_at=expiry_anchor + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS),
            signal_close_price=entry,
            entry_order_created_at=order_created_at,
            ema_filter_length=None,
            ema_filter_value=None,
            ema_filter_passed=None,
            ema_exit_fast_length=(adopted_h1_pair[0] if adopted_h1_pair else None),
            ema_exit_slow_length=(adopted_h1_pair[1] if adopted_h1_pair else None),
            ema_exit_config_source=("CURRENT_EMA_CONFIG_AT_ADOPTION" if adopted_h1_pair else "NO_DUAL_EMA_AT_ADOPTION"),
            status=status,
            created_at=stamp,
            filled_at=(stamp if status == "FILLED" else None),
            fill_price=(entry if status == "FILLED" else None),
            rr_target=Decimal("2"), rr_min=Decimal("2"), rr_max=Decimal("2"),
            take_profit_rr=Decimal("2"), take_profit_source="EXCHANGE_ADOPTED_UNKNOWN",
            quantity=quantity if quantity > 0 else None,
            margin_usdt=margin_value,
            leverage=lev,
            target_notional=notional if notional > 0 else None,
            actual_notional=notional if notional > 0 else None,
            real_enabled=True,
            real_state=("REAL_EXCHANGE_ADOPTED" if status == "FILLED" else "REAL_EXCHANGE_ADOPTED_PENDING"),
            ema_exit_state=("UNINITIALIZED" if adopted_h1_pair else "DISABLED"),
            ema_exit_last_error="Exchange-adopted position: no M15 strategy forced-exit state; review its Binance protection independently.",
            position_side=position_side or "BOTH",
            entry_order_id=order_id,
            entry_client_order_id=client_order_id,
            entry_executed_qty=executed_qty,
            entry_order_status=order_status,
            entry_order_terminal=(order_status in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}),
            preserve_gtc_after_cooldown=preserve_gtc,
            exchange_adopted=True,
            exchange_adoption_source=source,
            exchange_algo_sync_complete=False,
        )

    def _recover_terminal_local_order_trade(
        self,
        *,
        symbol: str,
        client_order_id: str,
        order_id: int | None,
        exchange_status: str,
    ) -> Trade | None:
        """Reopen a locally finalized bot trade when Binance proves its LIMIT is live.

        Exact exchange identifiers are required. This prevents a stale local
        CANCELED record from hiding an active order or losing its original SL/TP
        setup when the private WebSocket event was missed.
        """
        if exchange_status not in {"NEW", "PARTIALLY_FILLED", "FILLED"}:
            return None
        for trade in self.active_trades.values():
            if not trade.real_enabled or trade.pair != symbol:
                continue
            same_client = bool(client_order_id and trade.entry_client_order_id == client_order_id)
            same_order = bool(order_id is not None and trade.entry_order_id is not None and int(trade.entry_order_id) == int(order_id))
            if not (same_client or same_order):
                continue
            if trade.status in {"PENDING", "FILLED"}:
                return trade

            previous_status = trade.status
            trade.status = "PENDING"
            trade.result = None
            trade.result_reason = None
            trade.closed_at = None
            trade.exit_price = None
            trade.pnl_percent = None
            trade.pnl_usdt = None
            trade.realized_r = None
            trade.filled_at = None
            trade.entry_order_status = exchange_status
            trade.entry_order_terminal = False
            trade.pending_cancel_reason = None
            trade.real_submit_ambiguous = False
            trade.real_state = "REAL_PENDING"
            trade.exchange_adopted = False
            trade.exchange_adoption_source = None
            # The original local setup is retained, especially Supertrend SL and
            # RR target, so a later fill can receive the intended TP/SL protection.
            self.history_records = [
                record for record in self.history_records
                if str(record.get("trade_id") or "") != trade.trade_id
            ]
            log.warning(
                "[REAL/RECOVERY] Binance confirms live LIMIT; restored local trade %s %s %s from %s to PENDING | clientId=%s orderId=%s",
                trade.pair, trade.direction, trade.trade_id, previous_status,
                client_order_id or "-", order_id or "-",
            )
            return trade
        return None

    async def _sync_exchange_algo_protection(
        self, trade: Trade, *, force: bool = False,
    ) -> bool:
        """Adopt actual Binance closePosition SL/TP orders for an exchange position.

        This is intentionally read-only: unknown/external protective orders are
        never canceled here. A single per-symbol openAlgoOrders snapshot is reused
        for both hedge-mode sides and for subsequent position reconciliation.
        """
        if not trade.real_enabled or trade.status != "FILLED":
            return False
        if self._real_ip_permission_blocked_for_current_route():
            trade.trailing_last_reason = "WAITING_EXCHANGE_ALGO_SYNC_IP_PERMISSION"
            return False
        if self._binance_cooldown_remaining() > 0:
            trade.trailing_last_reason = "WAITING_EXCHANGE_ALGO_SYNC_REST_COOLDOWN"
            return False

        pair = normalize_symbol(trade.pair)
        now_mono = time.monotonic()
        cached_at = float(self._exchange_algo_sync_at.get(pair, 0.0))
        cached_rows = self._exchange_algo_orders_by_symbol.get(pair)
        if (
            not force and trade.exchange_algo_sync_complete
            and cached_rows is not None and now_mono - cached_at < 30.0
        ):
            return True
        if force or cached_rows is None or now_mono - cached_at >= 30.0:
            try:
                rows = await self.real.get_open_algo_orders(pair)
            except BinanceRateLimitError:
                trade.trailing_last_reason = "WAITING_EXCHANGE_ALGO_SYNC_RATE_LIMIT"
                return False
            except Exception as exc:
                trade.trailing_last_reason = f"EXCHANGE_ALGO_SYNC_ERROR: {str(exc)[:110]}"
                log.warning("[REAL/ALGO SYNC] %s openAlgoOrders failed: %s", pair, exc)
                return False
            self._exchange_algo_orders_by_symbol[pair] = rows
            self._exchange_algo_sync_at[pair] = now_mono
        else:
            rows = cached_rows

        close_side = "SELL" if trade.direction == "LONG" else "BUY"
        wanted_position_side = str(trade.position_side or "BOTH").upper()
        live = self._current_price(pair)
        if live is None or live <= 0:
            try:
                position = self.exchange_positions.get((pair, wanted_position_side))
                if position:
                    live = Decimal(str(position.get("markPrice") or "0"))
            except (InvalidOperation, ValueError, TypeError):
                live = None

        stop_candidates: list[tuple[Decimal, dict[str, Any]]] = []
        tp_candidates: list[tuple[Decimal, dict[str, Any]]] = []
        for item in rows:
            order_status = str(item.get("algoStatus") or item.get("status") or "NEW").upper()
            if order_status not in {"NEW", "WORKING"}:
                continue
            order_type = str(item.get("orderType") or item.get("type") or "").upper()
            order_side = str(item.get("side") or item.get("orderSide") or "").upper()
            order_position_side = str(item.get("positionSide") or "BOTH").upper()
            raw_close_position = item.get("closePosition")
            if raw_close_position is None:
                try:
                    raw_quantity = Decimal(str(item.get("quantity") or "0"))
                except (InvalidOperation, TypeError, ValueError):
                    raw_quantity = Decimal("-1")
                close_position = raw_quantity == 0
            else:
                close_position = str(raw_close_position).strip().lower() in {"true", "1"}
            if not close_position or order_side != close_side:
                continue
            if order_position_side not in {"BOTH", wanted_position_side}:
                continue
            try:
                trigger = Decimal(str(item.get("triggerPrice") or item.get("stopPrice") or "0"))
            except (InvalidOperation, TypeError, ValueError):
                continue
            if not trigger.is_finite() or trigger <= 0:
                continue
            normalized = dict(item)
            normalized["_trigger_decimal"] = trigger
            if order_type in {"STOP_MARKET", "STOP"}:
                stop_candidates.append((trigger, normalized))
            elif order_type in {"TAKE_PROFIT_MARKET", "TAKE_PROFIT"}:
                tp_candidates.append((trigger, normalized))

        # Choose the tightest currently protective stop/target. Any other
        # exchange orders are left untouched; Binance remains their authority.
        valid_stops = [
            pair_item for pair_item in stop_candidates
            if live is None or (
                pair_item[0] < live if trade.direction == "LONG" else pair_item[0] > live
            )
        ]
        if valid_stops:
            selected_stop = (
                max(valid_stops, key=lambda x: x[0]) if trade.direction == "LONG"
                else min(valid_stops, key=lambda x: x[0])
            )[1]
            raw_id = selected_stop.get("algoId", selected_stop.get("ai"))
            trade.sl_algo_id = int(raw_id) if raw_id not in (None, "") else None
            trade.sl_client_algo_id = str(selected_stop.get("clientAlgoId") or "").strip() or None
            trade.sl_algo_status = str(selected_stop.get("algoStatus") or "NEW").upper()
            trade.stop_loss = selected_stop["_trigger_decimal"]
            trade.reference_sl = selected_stop["_trigger_decimal"]
        else:
            # The snapshot is authoritative for open Algo Orders. If it contains
            # no protective SL, allow the next M15 close to create the first one.
            trade.sl_algo_id = None
            trade.sl_client_algo_id = None
            trade.sl_algo_status = "NOT_PLACED"
            trade.stop_loss = None
            trade.reference_sl = None

        valid_tps = [
            pair_item for pair_item in tp_candidates
            if live is None or (
                pair_item[0] > live if trade.direction == "LONG" else pair_item[0] < live
            )
        ]
        if valid_tps:
            selected_tp = (
                min(valid_tps, key=lambda x: x[0]) if trade.direction == "LONG"
                else max(valid_tps, key=lambda x: x[0])
            )[1]
            raw_id = selected_tp.get("algoId", selected_tp.get("ai"))
            trade.tp_algo_id = int(raw_id) if raw_id not in (None, "") else None
            trade.tp_client_algo_id = str(selected_tp.get("clientAlgoId") or "").strip() or None
            trade.tp_algo_status = str(selected_tp.get("algoStatus") or "NEW").upper()
            trade.take_profit = selected_tp["_trigger_decimal"]
        else:
            trade.tp_algo_id = None
            trade.tp_client_algo_id = None
            trade.tp_algo_status = "NOT_PLACED"
            trade.take_profit = None

        trade.exchange_algo_sync_complete = True
        if trade.sl_algo_id is not None and trade.tp_algo_id is not None:
            trade.protection_state = "ACTIVE"
            trade.protection_error = None
            trade.trailing_last_reason = "EXCHANGE_SL_TP_ADOPTED_FROM_OPEN_ALGO_ORDERS"
        elif trade.sl_algo_id is not None:
            trade.protection_state = "PARTIAL"
            trade.protection_error = "Exchange SL adopted; TP state is not present in openAlgoOrders."
            trade.trailing_last_reason = "EXCHANGE_SL_ADOPTED_TP_NOT_FOUND"
        else:
            trade.protection_state = "MISSING_SL"
            trade.protection_error = "No live closePosition STOP Algo Order found; first valid M15 ST close may install SL."
            trade.trailing_last_reason = "EXCHANGE_POSITION_NO_ACTIVE_SL_WAITING_M15_ST"
        await self._save_active_state()
        log.info(
            "[REAL/ALGO SYNC] %s %s adopted | SL=%s (%s) | TP=%s (%s) | rows=%s",
            pair, trade.direction, trade.stop_loss, trade.sl_algo_id,
            trade.take_profit, trade.tp_algo_id, len(rows),
        )
        return True

    async def _upsert_exchange_position(
        self, row: dict[str, Any], *, source: str, finalize_on_flat: bool = True
    ) -> Trade | None:
        """Apply one position row from /account snapshot or ACCOUNT_UPDATE."""
        symbol = normalize_symbol(str(row.get("symbol") or row.get("s") or ""))
        if not symbol:
            return None
        side = str(row.get("positionSide") or row.get("ps") or "BOTH").upper()
        amount_raw = row.get("positionAmt", row.get("pa", "0"))
        try:
            amount = parse_signed_decimal(str(amount_raw or "0"))
        except ValueError:
            return None
        key = (symbol, side)
        previous = self.exchange_positions.get(key)

        if amount == 0:
            old = self.exchange_positions.pop(key, None)
            self._refresh_real_position_cache(symbol)
            if old and finalize_on_flat:
                old_amount = old.get("_position_amount_decimal")
                try:
                    old_amount = old_amount if isinstance(old_amount, Decimal) else parse_signed_decimal(str(old.get("positionAmt") or "0"))
                except Exception:
                    old_amount = Decimal("0")
                old_direction = self._exchange_position_direction(old, old_amount)
                if old_direction:
                    trade = self._find_real_trade(symbol, old_direction)
                    if trade and trade.exchange_adopted and trade.status == "FILLED":
                        close_price = self._current_price(symbol)
                        if close_price is None:
                            try:
                                close_price = Decimal(str(old.get("markPrice") or old.get("entryPrice") or trade.fill_price or trade.entry))
                            except Exception:
                                close_price = trade.fill_price or trade.entry
                        await self._finalize_trade(
                            trade, "CLOSED", close_price,
                            f"ACCOUNT_UPDATE_POSITION_FLAT:{source}",
                        )
            return None

        normalized = dict(previous or {})
        normalized.update(row)
        normalized["symbol"] = symbol
        normalized["positionSide"] = side
        normalized["positionAmt"] = str(amount)
        normalized["_position_amount_decimal"] = amount
        normalized["_abs_position_amt"] = abs(amount)
        if row.get("ep") not in (None, ""):
            normalized["entryPrice"] = str(row.get("ep"))
        if row.get("mp") not in (None, ""):
            normalized["markPrice"] = str(row.get("mp"))
        if row.get("up") not in (None, ""):
            normalized["unRealizedProfit"] = str(row.get("up"))
        self.exchange_positions[key] = normalized
        self._refresh_real_position_cache(symbol)

        direction = self._exchange_position_direction(normalized, amount)
        if direction is None:
            return None
        try:
            entry = Decimal(str(normalized.get("entryPrice") or "0"))
        except (InvalidOperation, ValueError):
            entry = Decimal("0")
        if entry <= 0:
            existing = self._find_real_trade(symbol, direction)
            entry = (existing.fill_price or existing.entry) if existing else Decimal("0")
        quantity = abs(amount)
        try:
            leverage = max(1, int(normalized.get("leverage") or self.leverage or DEFAULT_LEVERAGE))
        except (TypeError, ValueError):
            leverage = self.leverage
        margin = None
        for margin_key in ("initialMargin", "isolatedMargin", "positionInitialMargin"):
            try:
                candidate = Decimal(str(normalized.get(margin_key) or "0"))
                if candidate > 0:
                    margin = candidate
                    break
            except (InvalidOperation, ValueError):
                pass
        stamp = self._exchange_event_time(normalized)
        trade = self._find_real_trade(symbol, direction)
        if trade is None:
            trade = self._new_exchange_adopted_trade(
                symbol=symbol, direction=direction, entry=entry, quantity=quantity,
                position_side=side, source=source, status="FILLED", signal_time=stamp,
                leverage=leverage, margin=margin, order_status="FILLED",
                executed_qty=quantity,
            )
            self.active_trades[trade.trade_id] = trade
            log.info("[REAL/WS] exchange position adopted | %s %s qty=%s entry=%s source=%s", symbol, direction, quantity, entry, source)
        else:
            was_pending = trade.status == "PENDING"
            trade.quantity = quantity
            trade.entry_executed_qty = quantity
            trade.fill_price = entry if entry > 0 else (trade.fill_price or trade.entry)
            trade.actual_notional = quantity * trade.fill_price
            trade.margin_usdt = margin if margin is not None else trade.actual_notional / Decimal(max(1, trade.leverage))
            trade.position_side = side
            if was_pending:
                await self._mark_filled(
                    trade, trade.fill_price, f"BINANCE_ACCOUNT_UPDATE_{source}", filled_at=stamp
                )
            elif trade.exchange_adopted:
                trade.real_state = "REAL_EXCHANGE_ADOPTED"
        await self.ws.add_symbol(symbol)
        if trade.status == "FILLED":
            if trade.exchange_adopted:
                # Inventory Binance's existing STOP/TP Algo Orders before
                # starting the M15 trailing monitor for an adopted position.
                await self._sync_exchange_algo_protection(trade)
            else:
                self._schedule_ema_exit_initialization(trade)
            await self._sync_ws_symbols()
        return trade

    async def _upsert_exchange_order_snapshot(self, row: dict[str, Any], *, source: str) -> Trade | None:
        """Adopt one live open LIMIT order from Binance's account-wide openOrders snapshot."""
        symbol = normalize_symbol(str(row.get("symbol") or row.get("s") or ""))
        if not symbol:
            return None
        client_id = str(row.get("clientOrderId") or row.get("origClientOrderId") or row.get("c") or "")
        order_id_raw = row.get("orderId", row.get("i"))
        try:
            order_id = int(order_id_raw) if order_id_raw not in (None, "") else None
        except (TypeError, ValueError):
            order_id = None
        key = client_id or (f"{symbol}:{order_id}" if order_id is not None else "")
        if not key:
            return None
        normalized = dict(row)
        normalized["symbol"] = symbol
        normalized["clientOrderId"] = client_id
        normalized["orderId"] = order_id
        self.exchange_open_orders[key] = normalized

        side = str(row.get("side") or row.get("S") or "").upper()
        direction = "LONG" if side == "BUY" else "SHORT" if side == "SELL" else None
        if direction is None:
            return None
        try:
            price = Decimal(str(row.get("price") or row.get("p") or "0"))
            orig_qty = Decimal(str(row.get("origQty") or row.get("q") or "0"))
            executed = Decimal(str(row.get("executedQty") or row.get("z") or "0"))
        except (InvalidOperation, ValueError):
            return None
        if price <= 0:
            return None
        status = str(row.get("status") or row.get("X") or "NEW").upper()
        stamp = self._exchange_event_time(row)
        trade = next((
            item for item in self.active_trades.values()
            if item.real_enabled and item.pair == symbol and item.direction == direction
            and item.status in {"PENDING", "FILLED"}
            and (
                (client_id and item.entry_client_order_id == client_id)
                or (order_id is not None and item.entry_order_id == order_id)
            )
        ), None)
        if trade is None:
            trade = self._recover_terminal_local_order_trade(
                symbol=symbol, client_order_id=client_id, order_id=order_id,
                exchange_status=status,
            )
        if trade is None:
            trade = next((
                item for item in self.active_trades.values()
                if item.real_enabled and item.pair == symbol and item.direction == direction
                and item.status in {"PENDING", "FILLED"} and item.exchange_adopted
            ), None)
        if trade is None:
            trade_status = "FILLED" if executed > 0 else "PENDING"
            trade = self._new_exchange_adopted_trade(
                symbol=symbol, direction=direction, entry=price,
                quantity=(executed if executed > 0 else orig_qty),
                position_side=str(row.get("positionSide") or row.get("ps") or "BOTH"),
                source=source, status=trade_status, signal_time=stamp,
                leverage=self.leverage,
                client_order_id=client_id or None, order_id=order_id,
                order_status=status, executed_qty=executed,
                preserve_gtc=(self._binance_cooldown_remaining() > 0),
            )
            if executed > 0:
                try:
                    avg = Decimal(str(row.get("avgPrice") or row.get("ap") or price))
                    if avg > 0:
                        trade.fill_price = avg
                except (InvalidOperation, ValueError):
                    pass
            self.active_trades[trade.trade_id] = trade
            log.info("[REAL/WS] open order adopted | %s %s clientId=%s status=%s", symbol, direction, client_id, status)
        else:
            trade.entry_order_id = order_id or trade.entry_order_id
            trade.entry_client_order_id = client_id or trade.entry_client_order_id
            trade.entry_order_status = status
            trade.entry_order_terminal = False
            trade.entry_executed_qty = executed
            if trade.entry_order_created_at is None:
                trade.entry_order_created_at = stamp
                trade.expires_at = stamp + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS)
            trade.preserve_gtc_after_cooldown = (self._binance_cooldown_remaining() > 0)
            if executed > 0:
                trade.quantity = executed
                try:
                    avg = Decimal(str(row.get("avgPrice") or row.get("ap") or price))
                    if avg > 0:
                        trade.fill_price = avg
                except (InvalidOperation, ValueError):
                    pass
                if trade.status == "PENDING":
                    await self._mark_filled(
                        trade, trade.fill_price or price, f"BINANCE_OPEN_ORDER_SNAPSHOT_{source}",
                        filled_at=stamp,
                    )
        await self.ws.add_symbol(symbol)
        return trade

    async def _adopt_exchange_snapshot(
        self,
        account_snapshot: dict[str, Any],
        open_orders: list[dict[str, Any]],
        *,
        source: str,
    ) -> tuple[int, int]:
        """Seed current live exchange exposure; deliberately does not read old local/GitHub state."""
        self.exchange_positions.clear()
        self.exchange_open_orders.clear()
        position_rows = account_snapshot.get("positions") if isinstance(account_snapshot, dict) else []
        for row in position_rows or []:
            if not isinstance(row, dict):
                continue
            try:
                amount = parse_signed_decimal(str(row.get("positionAmt") or "0"))
            except Exception:
                continue
            if amount == 0:
                continue
            await self._upsert_exchange_position(row, source=source, finalize_on_flat=False)
        for row in open_orders or []:
            if not isinstance(row, dict):
                continue
            status = str(row.get("status") or "NEW").upper()
            if status in {"NEW", "PARTIALLY_FILLED"}:
                await self._upsert_exchange_order_snapshot(row, source=source)
        self.exchange_snapshot_at = now_utc()
        await self._sync_ws_symbols()
        await self._save_active_state()
        positions_count = len(self.exchange_positions)
        orders_count = len(self.exchange_open_orders)
        log.info(
            "[REAL/WS] account snapshot seeded | positions=%s open_orders=%s source=%s",
            positions_count, orders_count, source,
        )
        return positions_count, orders_count

    async def _apply_account_update_position(self, row: dict[str, Any]) -> None:
        """Update Binance position projection and finalize bot trades on a WS flat event."""
        symbol = normalize_symbol(str(row.get("s") or row.get("symbol") or ""))
        if not symbol:
            return
        side = str(row.get("ps") or row.get("positionSide") or "BOTH").upper()
        try:
            amount = parse_signed_decimal(str(row.get("pa", row.get("positionAmt", "0")) or "0"))
        except ValueError:
            return
        key = (symbol, side)
        old = self.exchange_positions.get(key)
        if amount == 0:
            old_direction = self._exchange_position_direction(old, old.get("_position_amount_decimal") if old else None) if old else None
            self.exchange_positions.pop(key, None)
            self._refresh_real_position_cache(symbol)
            if old_direction is None:
                matching = [t for t in self.active_trades.values()
                            if t.real_enabled and t.status == "FILLED" and t.pair == symbol
                            and (t.position_side in {None, "BOTH", side} or side == "BOTH")]
                if len(matching) == 1:
                    old_direction = matching[0].direction
            if old_direction:
                trade = self._find_real_trade(symbol, old_direction)
                if trade and trade.status == "FILLED" and trade.exchange_adopted:
                    # Adopted exchange positions have no bot-created entry remainder
                    # or Algo exits; keep them as a read-only exchange ledger row.
                    close_price = self._current_price(symbol)
                    if close_price is None:
                        close_price = Decimal(str((old or {}).get("markPrice") or (old or {}).get("entryPrice") or trade.fill_price or trade.entry))
                    await self._finalize_trade(trade, "CLOSED", close_price, "EXCHANGE_POSITION_FLAT_WS")
                    return
                if trade and trade.status == "FILLED":
                    # A partial entry remainder must be confirmed canceled before releasing the slot.
                    if not trade.entry_order_terminal:
                        try:
                            await self._cancel_real_entry_remainder(trade, "PROTECTION_EXIT_CANCEL_ENTRY_REMAINDER")
                        except (BinanceRateLimitError, Exception) as exc:
                            trade.pending_cancel_reason = "PROTECTION_EXIT_CANCEL_ENTRY_REMAINDER"
                            trade.real_error = f"Position sudah flat; entry remainder menunggu cancel: {str(exc)[:250]}"
                            await self._save_active_state()
                            return
                        if not trade.entry_order_terminal:
                            return
                    close_price = self._current_price(symbol)
                    if close_price is None:
                        close_price = Decimal(str((old or {}).get("markPrice") or (old or {}).get("entryPrice") or trade.fill_price or trade.entry))
                    reason = trade.protection_exit_reason or "EXCHANGE_POSITION_FLAT_WS"
                    if not await self._cancel_real_protections(trade, keep_triggered=("SL" if reason == "STOP_LOSS" else "TP" if reason == "TAKE_PROFIT" else None)):
                        trade.protection_exit_reason = reason
                        return
                    await self._finalize_trade(trade, "CLOSED", close_price, reason)
            return
        await self._upsert_exchange_position(row, source="USER_DATA_WS", finalize_on_flat=False)

    async def _upsert_exchange_order_event(self, order: dict[str, Any]) -> Trade | None:
        """Update order cache from ORDER_TRADE_UPDATE and adopt bot-tagged orders if needed."""
        symbol = normalize_symbol(str(order.get("s") or order.get("symbol") or ""))
        if not symbol:
            return None
        client_id = str(order.get("c") or order.get("clientOrderId") or "")
        order_id_raw = order.get("i", order.get("orderId"))
        try:
            order_id = int(order_id_raw) if order_id_raw not in (None, "") else None
        except (TypeError, ValueError):
            order_id = None
        status = str(order.get("X") or order.get("status") or "UNKNOWN").upper()
        execution = str(order.get("x") or "UNKNOWN").upper()
        cache_key = client_id or (f"{symbol}:{order_id}" if order_id is not None else "")
        if status in {"NEW", "PARTIALLY_FILLED"} and cache_key:
            cached = dict(order)
            cached.update({"symbol": symbol, "clientOrderId": client_id, "orderId": order_id, "status": status})
            self.exchange_open_orders[cache_key] = cached
        elif cache_key:
            self.exchange_open_orders.pop(cache_key, None)

        trade = next((
            item for item in self.active_trades.values()
            if item.real_enabled and item.pair == symbol and (
                (client_id and item.entry_client_order_id == client_id)
                or (order_id is not None and item.entry_order_id == order_id)
            ) and item.status in {"PENDING", "FILLED"}
        ), None)
        if trade is None and client_id.startswith("VT") and status in {"NEW", "PARTIALLY_FILLED", "FILLED"}:
            trade = self._recover_terminal_local_order_trade(
                symbol=symbol, client_order_id=client_id, order_id=order_id,
                exchange_status=status,
            )
        if trade is None and client_id.startswith("VT") and status in {"NEW", "PARTIALLY_FILLED"}:
            try:
                price = Decimal(str(order.get("p") or "0"))
                qty = Decimal(str(order.get("q") or "0"))
                executed = Decimal(str(order.get("z") or "0"))
            except (InvalidOperation, ValueError):
                return None
            side = str(order.get("S") or "").upper()
            direction = "LONG" if side == "BUY" else "SHORT" if side == "SELL" else None
            if direction and price > 0:
                trade = self._new_exchange_adopted_trade(
                    symbol=symbol, direction=direction, entry=price,
                    quantity=(executed if executed > 0 else qty),
                    position_side=str(order.get("ps") or "BOTH"),
                    source="USER_DATA_WS_ORDER_TRADE_UPDATE",
                    status=("FILLED" if executed > 0 else "PENDING"),
                    signal_time=self._exchange_event_time(order),
                    client_order_id=client_id, order_id=order_id,
                    order_status=status, executed_qty=executed,
                    preserve_gtc=(self._binance_cooldown_remaining() > 0),
                )
                self.active_trades[trade.trade_id] = trade
        elif trade is None and client_id.startswith("VT") and status in {"FILLED", "PARTIALLY_FILLED"}:
            # A fill event may arrive after the order snapshot was missed. Use the
            # account projection from ACCOUNT_UPDATE when it follows; retain a
            # temporary in-memory trade view meanwhile.
            try:
                price = Decimal(str(order.get("ap") or order.get("L") or order.get("p") or "0"))
                executed = Decimal(str(order.get("z") or "0"))
            except (InvalidOperation, ValueError):
                return None
            side = str(order.get("S") or "").upper()
            direction = "LONG" if side == "BUY" else "SHORT" if side == "SELL" else None
            if direction and price > 0 and executed > 0:
                trade = self._new_exchange_adopted_trade(
                    symbol=symbol, direction=direction, entry=price, quantity=executed,
                    position_side=str(order.get("ps") or "BOTH"),
                    source="USER_DATA_WS_ORDER_TRADE_UPDATE",
                    status="FILLED", signal_time=self._exchange_event_time(order),
                    client_order_id=client_id, order_id=order_id,
                    order_status=status, executed_qty=executed,
                )
                self.active_trades[trade.trade_id] = trade
        return trade

    async def _on_user_data_event(self, event: dict[str, Any]) -> None:
        """Apply Binance user-stream events to the in-memory exchange ledger."""
        event_name = str(event.get("e") or "")
        if event_name == "ACCOUNT_UPDATE":
            account = event.get("a") if isinstance(event.get("a"), dict) else {}
            balances = account.get("B") if isinstance(account.get("B"), list) else []
            for item in balances:
                if not isinstance(item, dict) or str(item.get("a") or "").upper() != "USDT":
                    continue
                cached = self.real.cached_usdt_balance() or {"asset": "USDT"}
                if item.get("wb") not in (None, ""):
                    cached["balance"] = str(item.get("wb"))
                if item.get("cw") not in (None, ""):
                    cached["crossWalletBalance"] = str(item.get("cw"))
                self.real.last_balance = cached
                self.real.last_balance_at = time.monotonic()
                break

            # ACCOUNT_UPDATE contains only changed position rows (P); an empty P
            # means there was no position change. Never clear other cached symbols.
            positions = account.get("P") if isinstance(account.get("P"), list) else []
            changed_symbols: set[str] = set()
            for row in positions:
                if not isinstance(row, dict):
                    continue
                symbol = normalize_symbol(str(row.get("s") or row.get("symbol") or ""))
                if symbol:
                    changed_symbols.add(symbol)
                await self._apply_account_update_position(row)
            for symbol in changed_symbols:
                self._refresh_real_position_cache(symbol)
            await self._sync_ws_symbols()
            await self._autostop_check()
            await self._save_active_state()
            return

        if event_name == "ALGO_UPDATE":
            payload = event.get("o") if isinstance(event.get("o"), dict) else (event.get("a") if isinstance(event.get("a"), dict) else event)
            symbol = normalize_symbol(str(payload.get("s") or payload.get("symbol") or ""))
            algo_id = payload.get("aid", payload.get("algoId"))
            if algo_id is None:
                # Legacy payload fallback; `ai` in the current schema is the
                # triggered matching-engine order ID, not the Algo ID.
                algo_id = payload.get("legacyAlgoId")
            client_id = str(payload.get("caid", payload.get("clientAlgoId", "")) or "")
            status = str(payload.get("X") or payload.get("algoStatus") or payload.get("status") or "UNKNOWN").upper()
            for trade in list(self.active_trades.values()):
                if trade.pair != symbol or not trade.real_enabled:
                    continue
                matched_kind = None
                if (client_id and client_id == trade.sl_client_algo_id) or (algo_id is not None and trade.sl_algo_id is not None and str(algo_id) == str(trade.sl_algo_id)):
                    trade.sl_algo_status = status
                    matched_kind = "SL"
                    if status in {"TRIGGERED", "FINISHED"}: trade.protection_exit_reason = "STOP_LOSS"
                if (client_id and client_id == trade.tp_client_algo_id) or (algo_id is not None and trade.tp_algo_id is not None and str(algo_id) == str(trade.tp_algo_id)):
                    trade.tp_algo_status = status
                    matched_kind = "TP"
                    if status in {"TRIGGERED", "FINISHED"}: trade.protection_exit_reason = "TAKE_PROFIT"
                if status == "REJECTED" and matched_kind:
                    reject_message = str(payload.get("rm") or payload.get("rejectReason") or "Binance rejected conditional Algo Order")
                    trade.protection_state = "ERROR_REJECTED"
                    trade.protection_error = f"{matched_kind} rejected: {reject_message}"[:500]
                    await self.reply(
                        f"🚨 BINANCE {matched_kind} DITOLAK • {trade.pair} {trade.direction}\n"
                        f"Detail: {reject_message[:300]}\n"
                        "Posisi masih terbuka tanpa proteksi lengkap. Periksa posisi dan tutup manual bila perlu."
                    )
                await self._save_active_state()
            return

        if event_name != "ORDER_TRADE_UPDATE":
            if event_name == "MARGIN_CALL":
                await self.reply("🚨 BINANCE MARGIN_CALL diterima. Periksa posisi dan risiko akun LIVE segera.")
            return

        order = event.get("o") if isinstance(event.get("o"), dict) else {}
        symbol = normalize_symbol(str(order.get("s") or ""))
        client_id = str(order.get("c") or "")
        if not symbol:
            return

        # Always maintain the exchange open-order projection first. The event is
        # useful even if the current /try session has no matching local trade row.
        trade = await self._upsert_exchange_order_event(order)
        if trade is None:
            await self._sync_ws_symbols()
            return

        if trade.entry_order_created_at is None:
            trade.entry_order_created_at = self._exchange_event_time(order)
            trade.expires_at = trade.entry_order_created_at + timedelta(seconds=ENTRY_ORDER_TTL_SECONDS)

        status = str(order.get("X") or "UNKNOWN").upper()
        execution = str(order.get("x") or "UNKNOWN").upper()
        order_id = order.get("i")
        try:
            order_id = int(order_id) if order_id not in (None, "") else None
        except (TypeError, ValueError):
            order_id = None
        try:
            cumulative = Decimal(str(order.get("z") or "0"))
        except (InvalidOperation, ValueError):
            cumulative = Decimal("0")
        try:
            average = Decimal(str(order.get("ap") or "0"))
            last_price = Decimal(str(order.get("L") or "0"))
        except (InvalidOperation, ValueError):
            average = Decimal("0")
            last_price = Decimal("0")
        fill_price = average if average > 0 else (last_price if last_price > 0 else trade.fill_price or trade.entry)
        event_key = f"{order_id}:{execution}:{status}:{cumulative}:{order.get('t', '')}"
        if trade.last_ws_event_key == event_key:
            return
        trade.last_ws_event_key = event_key
        trade.entry_order_status = status
        if order_id is not None:
            trade.entry_order_id = order_id
        if client_id:
            trade.entry_client_order_id = client_id

        terminal = status in {"FILLED", "CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}
        trade.entry_order_terminal = terminal
        if cumulative > 0:
            if trade.expires_at <= now_utc() and self._binance_cooldown_remaining() > 0 and not trade.late_fill_during_api_cooldown:
                trade.late_fill_during_api_cooldown = True
                await self._record_event(
                    "LATE_FILL_DURING_API_COOLDOWN", trade,
                    order_status=status, executed_qty=decimal_to_str(cumulative),
                    note="GTC order dibiarkan berjalan ketika REST banned; fill diterima melalui User Data WS setelah batas waktu satu jam.",
                )
            trade.entry_executed_qty = cumulative
            trade.quantity = cumulative
            trade.fill_price = fill_price
            trade.actual_notional = cumulative * fill_price
            trade.margin_usdt = trade.actual_notional / Decimal(max(1, trade.leverage))
            if trade.status == "PENDING":
                await self._mark_filled(
                    trade, fill_price, f"BINANCE_USER_WS_{status}",
                    filled_at=self._exchange_event_time(order),
                )
            else:
                trade.status = "FILLED"
                await self._mark_filled(
                    trade, fill_price, f"BINANCE_USER_WS_PARTIAL_{status}",
                    filled_at=self._exchange_event_time(order),
                )
                await self._record_event(
                    "ORDER_CUMULATIVE_FILL_UPDATE", trade,
                    order_status=status, execution_type=execution,
                    executed_qty=decimal_to_str(cumulative), average_price=decimal_to_str(fill_price),
                )
            trade.real_state = (
                "REAL_FILLED" if status == "FILLED" else
                "REAL_PARTIAL_TERMINAL" if terminal else
                ("REAL_EXCHANGE_ADOPTED_PARTIAL" if trade.exchange_adopted else "REAL_PARTIALLY_FILLED")
            )
            if not trade.exchange_adopted and trade.status == "FILLED":
                task = asyncio.create_task(self._install_protection_now(trade), name=f"protect-{trade.pair}")
                self._entry_tasks.add(task)
                task.add_done_callback(self._entry_tasks.discard)
            if terminal:
                trade.pending_cancel_reason = None
            elif trade.expires_at <= now_utc() and not trade.preserve_gtc_after_cooldown:
                trade.pending_cancel_reason = trade.pending_cancel_reason or "ENTRY_LIMIT_TIMEOUT_1H"
            await self._save_active_state()
            log.info("[USER WS] %s %s order=%s status=%s cumQty=%s avg=%s", symbol, trade.direction, order_id, status, cumulative, fill_price)
            return

        if terminal and trade.status == "PENDING":
            trade.pending_cancel_reason = None
            result = "EXPIRED" if status in {"EXPIRED", "EXPIRED_IN_MATCH"} else "CANCELED"
            await self._finalize_trade(trade, result, None, f"BINANCE_USER_WS_{status}")
        else:
            await self._save_active_state()

    async def _sync_ws_symbols(self) -> None:
        trade_symbols = {
            t.pair for t in self.active_trades.values()
            if t.status in {"PENDING", "FILLED"}
        }
        trade_symbols.update(symbol for symbol, _side in self.exchange_positions)
        trade_symbols.update(
            normalize_symbol(str(order.get("symbol") or ""))
            for order in self.exchange_open_orders.values()
            if order.get("symbol")
        )
        scanner_symbols = set(self._scanner_symbols) if self.scan_enabled else set()
        # Only waiting signal traces need M15 bubble-cancellation candles.
        scanner_symbols.update(
            t.pair for t in self.active_trades.values()
            if t.status == "PENDING" and t.timeframe == SIGNAL_TF
        )
        # M5 OHLC protects filled positions using their fixed absolute SL/TP.
        protection_symbols = {
            t.pair for t in self.active_trades.values()
            if t.status == "FILLED" and t.timeframe == SIGNAL_TF and t.protection_state != NO_SLTP
        }
        # H1 candles are required for v2.4.0's confirmed inverse EMA9/21 exit.
        h1_symbols = {
            t.pair for t in self.active_trades.values()
            if t.status == "FILLED" and t.timeframe == SIGNAL_TF
            and not t.exchange_adopted and self._ema_exit_periods(t) is not None
            and t.ema_exit_state not in {"DISABLED", "UNAVAILABLE"}
        }
        desired = trade_symbols | scanner_symbols | protection_symbols | h1_symbols
        await self.ws.set_symbols(
            trade_symbols, scanner_symbols=scanner_symbols,
            protection_symbols=protection_symbols, h1_symbols=h1_symbols,
        )
        for key in list(self._live_signal_candles):
            _tf, pair = key.split(":", 1)
            if pair not in desired:
                self._live_signal_candles.pop(key, None)
                self._live_signal_last_eval.pop(key, None)
                self._live_signal_seen.pop(key, None)

    # ------------------------- Telegram commands -------------------------
    async def _set_real(self, command: str) -> None:
        arg = command.split(maxsplit=1)[1].strip().lower() if len(command.split(maxsplit=1)) > 1 else ""
        if arg == "on":
            if not REAL_EXECUTION_ENABLED:
                await self.reply("❌ REAL dikunci oleh REAL_EXECUTION_ENABLED=0.")
                return
            if not self.real.configured:
                await self.reply("❌ BINANCE_API_KEY / BINANCE_API_SECRET belum lengkap.")
                return
            # The route is tested with public Binance endpoints before the user
            # whitelists it. Never send a signed/private request during startup or
            # immediately after an egress change. If this command has to initiate
            # the public test, return so the user can whitelist the reported IP.
            egress_identity, egress_ip, egress_route = self._real_permission_route_identity()
            egress_status = self._real_egress_preflight_status.get(egress_identity)
            if egress_status != "PUBLIC_READY" or not egress_ip:
                if egress_status != "PUBLIC_TESTING":
                    await self._run_real_egress_preflight(
                        "manual /real on", force=True, notify_user=False
                    )
                    egress_identity, egress_ip, egress_route = self._real_permission_route_identity()
                    egress_status = self._real_egress_preflight_status.get(egress_identity)
                if egress_status == "PUBLIC_READY" and egress_ip:
                    await self.reply(
                        "✅ TES PUBLIC BERHASIL. REAL BELUM DIAKTIFKAN.\n"
                        f"WHITELIST IP : {egress_ip}\n"
                        f"ROUTE : {egress_route}\n"
                        "Tes ini hanya memakai Binance public API; belum menguji API key.\n"
                        "Masukkan IP di atas ke Binance API Management, lalu kirim /real on sekali lagi."
                    )
                    return
                if egress_status == "RATE_LIMITED":
                    next_step = "Binance public API sedang rate-limit; tunggu cooldown selesai sebelum menguji ulang."
                elif egress_status in {"PUBLIC_REJECTED", "PUBLIC_ERROR", "IP_UNKNOWN"}:
                    next_step = "Route belum lolos tes publik atau IP keluar belum terdeteksi. Tunggu pergantian route atau jalankan /IP untuk melihat IP."
                else:
                    next_step = "Tes public route belum selesai. Tunggu hasil tes sebelum mengaktifkan REAL."
                await self.reply(
                    "⛔ REAL BELUM DIAKTIFKAN.\n"
                    f"ROUTE : {egress_route}\n"
                    f"PUBLIC TEST : {egress_status or 'BELUM DIUJI'}\n"
                    f"{next_step}"
                )
                return
            # Restore only the REAL equity ledger, never scanner/trade state. The
            # first /real on takes one wallet-balance baseline; later process starts
            # retain that baseline and the locally accumulated realized PnL.
            await self._load_real_guard_checkpoint()
            # Synchronize against Binance immediately before the first signed
            # account calls. REST timestamp generation also refreshes
            # this offset periodically and retries one -1021 after resync.
            await self.real.sync_server_time(force=True, samples=3)
            account_snapshot = await self.real.get_account_info()
            all_open_orders = await self.real.get_open_orders(None)
            await self.real.get_account_config()
            known_ids = {t.entry_client_order_id for t in self.active_trades.values() if t.entry_client_order_id}
            for row in list(all_open_orders):
                client_id = str(row.get("clientOrderId") or "")
                if not client_id.startswith("VT") or client_id in known_ids or str(row.get("type")) != "LIMIT":
                    continue
                await self.real.cancel_order(normalize_symbol(str(row.get("symbol"))), client_order_id=client_id)
                all_open_orders.remove(row)
                log.warning("[REAL ON] limit entry yatim dibatalkan: %s", row.get("symbol"))
            balance_baseline_created = False
            if self._real_equity_baseline is None:
                balance_rows = await self.real.get_futures_balance()
                usdt_row = next((x for x in balance_rows if str(x.get("asset") or "").upper() == "USDT"), None)
                try:
                    wallet = Decimal(str((usdt_row or {}).get("balance") or "0"))
                except (InvalidOperation, TypeError, ValueError):
                    wallet = Decimal("0")
                if not wallet.is_finite() or wallet <= 0:
                    raise RuntimeError("Baseline USDT Futures balance tidak valid; REAL tidak diaktifkan.")
                self._real_equity_baseline = wallet
                self._realized_since_baseline = Decimal("0")
                self._equity_peak = wallet
                self._equity_last = wallet
                self._autostop_source = "REAL"
                self._autostop_data_hold = False
                balance_baseline_created = True
            adopted_positions, adopted_orders = await self._adopt_exchange_snapshot(
                account_snapshot, all_open_orders, source="REAL_ON_ACCOUNT_SNAPSHOT"
            )
            # Even with the entry scanner OFF, adopted live exposure/orders still
            # need market prices for floating-PnL guard and position monitoring.
            if adopted_positions or adopted_orders:
                await self.ws.start()
                await self._sync_ws_symbols()
            # Private stream becomes the live source of incremental order/position
            # updates. No REST request is made by /trade after this point.
            await self.user_ws.start()
            self._last_user_ws_reconnect_count = self.user_ws.reconnect_count
            self.real_mode = True
            await self._reconnect_market_ws_for_mode("/real on")
            self._real_route_waiting_user = False
            self._clear_real_ip_permission_block_for_current_route()
            if self.autostop_percent is not None:
                await self._autostop_check(force=True)
            await self._save_runtime_settings()
            await self._save_real_guard_checkpoint()
            await self.reply(
                "🟢 REAL ON. Entry baru: LIMIT GTC di level entry M15. Bila harga masih di sisi seberang, LIMIT dikirim saat level tersentuh.\n"
                f"Live snapshot : {adopted_positions} posisi · {adopted_orders} open order dimuat dari Binance.\n"
                f"Equity baseline: {'baru diambil dari Binance' if balance_baseline_created else 'checkpoint lokal dipertahankan'}; selanjutnya dihitung lokal dari PnL + floating.\n"
                f"Private User Data WS: {self.user_ws.status}. ORDER_TRADE_UPDATE + ACCOUNT_UPDATE menjaga /trade realtime; /trade tidak memanggil REST.\n"
                "Posisi/order yang sudah ada tetap dikelola walaupun /real off."
            )
        elif arg == "off":
            self.real_mode = False
            await self._reconnect_market_ws_for_mode("/real off → PAPER")
            for trade in list(self.active_trades.values()):
                await self._cancel_resting_limit(trade, "REAL_OFF")
            await self.reply("🟡 REAL OFF untuk entry baru. PAPER dan REAL public market data sama-sama tetap memakai IP publik VPS secara DIRECT (tanpa proxy). Posisi REAL yang sudah ada tetap dikelola melalui REST/private WebSocket Binance.")
        else:
            await self.reply(f"REAL: {'ON' if self.real_mode else 'OFF'}\nGunakan /real on atau /real off.")

    @staticmethod
    def _symbols_from_command(text: str) -> list[str]:
        parts = str(text or "").strip().split(maxsplit=1)
        if len(parts) < 2:
            return []
        raw = parts[1].strip()
        # Accept space-, comma-, semicolon-, or newline-separated names.
        # normalize_symbol deliberately preserves non-ASCII letters (e.g. Chinese).
        return sorted({
            normalize_symbol(token)
            for token in re.split(r"[,;\s]+", raw)
            if normalize_symbol(token)
        })

    async def _handle_banned(self, text: str) -> None:
        symbols = self._symbols_from_command(text)
        if not symbols:
            if self.banned_symbols:
                await self.reply(
                    f"PERMANENT BANNED SYMBOLS • {len(self.banned_symbols)}\n"
                    + "\n".join(sorted(self.banned_symbols))
                    + "\n\nTambah: /banned BTCUSDT ETHUSDT 我踏马来了USDT"
                )
            else:
                await self.reply(
                    "Belum ada koin yang dibanned.\n"
                    "Gunakan: /banned BTCUSDT ETHUSDT 我踏马来了USDT\n"
                    "Pisahkan beberapa koin dengan spasi, koma, atau titik koma."
                )
            return

        before = set(self.banned_symbols)
        # Set the in-memory ban before the first await so queued entry tasks
        # cannot pass their final pre-submit check while this command waits.
        self.banned_symbols.update(symbols)
        added = sorted(self.banned_symbols - before)
        async with self._entry_exec_lock:
            await self._save_banned_symbols()

        # Invalidate any not-yet-submitted signal work for these symbols.
        self._signal_retries = {
            key: item for key, item in self._signal_retries.items()
            if normalize_symbol(str((item.get("signal") or {}).get("symbol") or "")) not in self.banned_symbols
        }
        for symbol in symbols:
            self._bubble_trace_states.pop(symbol, None)
            self._live_signal_candles.pop(f"M15:{symbol}", None)
            self._live_signal_last_eval.pop(f"M15:{symbol}", None)
            self._live_signal_seen.pop(f"M15:{symbol}", None)
            self.last_processed_candles.pop(symbol, None)
            self._scanner_symbols.discard(symbol)

        cancelled = 0
        cancellation_pending: list[str] = []
        for trade in list(self.active_trades.values()):
            if trade.pair not in self.banned_symbols or trade.status != "PENDING":
                continue
            try:
                await self._cancel_pending_trade(trade, "PERMANENT_SYMBOL_BAN")
                if trade.status != "PENDING":
                    cancelled += 1
                else:
                    cancellation_pending.append(trade.pair)
            except BinanceRateLimitError:
                cancellation_pending.append(trade.pair)
            except Exception as exc:
                cancellation_pending.append(trade.pair)
                log.warning("[BAN] pending order cancellation failed | %s | %s", trade.pair, exc)

        self._scan_resume_cursor = 0
        self._scan_resume_boundary_ms = 0
        self._scan_trigger_now = bool(self.scan_enabled and not self._autostop_triggered)
        if cancelled:
            await self._save_active_state()
        await self._sync_ws_symbols()
        added_text = ", ".join(added) if added else "(semua simbol sudah dibanned sebelumnya)"
        extra = (
            f"\nPending cancellation masih perlu rekonsiliasi: {', '.join(sorted(set(cancellation_pending)))}"
            if cancellation_pending else ""
        )
        await self.reply(
            f"✅ PERMANENT BAN SAVED\nAdded: {added_text}\nTotal banned: {len(self.banned_symbols)}"
            f"\nPending entries cancelled: {cancelled}{extra}\n"
            "Perintah ban hanya memblokir entry baru. Posisi FILLED tetap dikelola oleh fixed TP/SL dan forced exit inverse H1 EMA9/21."
        )
        log.info("[BAN] permanent symbols updated | added=%s | total=%s", added, len(self.banned_symbols))

    async def _handle_unbanned(self, text: str) -> None:
        symbols = self._symbols_from_command(text)
        if not symbols:
            await self.reply("Gunakan: /unbanned BTCUSDT ETHUSDT 我踏马来了USDT")
            return
        removed = sorted(symbol for symbol in symbols if symbol in self.banned_symbols)
        self.banned_symbols.difference_update(symbols)
        if removed:
            await self._save_banned_symbols()
        self._scan_resume_cursor = 0
        self._scan_resume_boundary_ms = 0
        self._scan_trigger_now = bool(self.scan_enabled and not self._autostop_triggered)
        await self._sync_ws_symbols()
        await self.reply(
            f"✅ UNBANNED\nRemoved: {', '.join(removed) if removed else '(tidak ada yang cocok)'}"
            f"\nRemaining banned: {len(self.banned_symbols)}\n"
            "Simbol yang dilepas kembali eligible pada siklus scanner berikutnya."
        )
        log.info("[BAN] symbols unbanned | removed=%s | total=%s", removed, len(self.banned_symbols))

    async def _handle_timeframe(self, text: str) -> None:
        await self.reply(
            "Timeframe strategi tetap: sinyal M15; filter BTC+ALT H4 EMA9/21; entry gate dan forced exit H1 EMA9/21.\n"
            f"Volumatic LEN{self.trend_length}; M15 Supertrend ATR{self.supertrend_atr_length} Factor{self.supertrend_factor:g}; TP awal 3R dan ekstensi liquidity sampai 4R sebelum mirror.\n"
            "Arah transaksi di-mirror, SL/TP ditukar dan dipertahankan pada harga absolut setelah fill; tidak ada ST trailing."
        )

    async def _handle_scan(self, text: str) -> None:
        parts = text.split()
        action = parts[1].lower() if len(parts) > 1 else "status"

        if action == "status":
            positions, pending_setups, filled, live_limits = self._active_slot_counts()
            state = self._scanner_state_label()
            schedule_status = (
                f"WAITING ({', '.join(self.scan_schedule_slots)} WIB)"
                if self.scan_schedule_waiting else
                (f"ACTIVATED {self.scan_schedule_activated_at}" if self.scan_schedule_activated_at else "OFF")
            )
            await self.reply(
                "VOLUMATIC SCAN STATUS\n\n"
                f"State: {state}\n"
                f"Strategy: M15 Volumatic LEN{self.trend_length} + BTC+ALT H4 EMA9/21 + H1 EMA9/21\n"
                "Entry: confirmed M15 bubble → mirror direction, SL/TP swap, market-on-touch\n"
                "Exit: fixed SL/TP atau inverse H1 EMA9/21 cross; no ST trailing / M15 forced close\n"
                f"Active positions: {positions}/{self.max_active_trades}\n"
                f"Pending retest traces: {pending_setups} · Legacy live LIMIT orders: {live_limits}\n"
                "Rule: pending setup/order tidak memakai slot; scanner tetap mencari sinyal saat MAX penuh, tetapi entry baru diblokir.\n"
                f"Schedule: {schedule_status}"
            )
            return

        if action == "schedule":
            if len(parts) == 2:
                lines = [
                    "╔════ VOLUMATIC / SCAN SCHEDULE ════╗",
                    "TIMEZONE : ASIA/JAKARTA (WIB)",
                    "MODE     : scheduled /scan on → continuous ON",
                    "──────────────────────────────────",
                ]
                for number, hhmm in SCAN_SCHEDULE_SLOTS:
                    selected = " ✓" if hhmm in self.scan_schedule_slots else ""
                    lines.append(f"{number}. {hhmm} WIB{selected}")
                lines += [
                    "──────────────────────────────────",
                    f"SCANNER  : {self._scanner_state_label()}",
                    f"SELECTED : {', '.join(self.scan_schedule_slots) if self.scan_schedule_slots else '-'}",
                    "PILIH    : /scan schedule 1,3,6",
                    "CANCEL   : /scan schedule off",
                    "INFO     : jadwal tetap aktif meski scanner sedang ON; saat slot tercapai bot menjalankan /scan on.",
                    "INFO     : scanner yang sudah ON tidak dihentikan saat jadwal dipasang.",
                    "INFO     : slot 12:00 adalah slot tambahan; enam slot lainnya mengikuti close H4 WIB.",
                ]
                await self.reply("\n".join(lines))
                return

            selection = " ".join(parts[2:]).strip().lower()
            if selection in {"off", "clear", "none"}:
                self.scan_schedule_slots = ()
                self.scan_schedule_waiting = False
                self.scan_schedule_armed_at = None
                self.scan_schedule_activated_at = None
                self._scan_schedule_last_fired_minute = None
                await self.reply(
                    "🟡 SCAN SCHEDULE CLEARED\n"
                    f"Scanner saat ini: {'ON' if self.scan_enabled else 'OFF'}. "
                    "Jika scanner sudah ON, gunakan /scan off untuk menghentikannya."
                )
                return

            raw_numbers = [x for x in re.split(r"[,;\s]+", selection) if x]
            if not raw_numbers:
                await self.reply("Gunakan /scan schedule 1,3,6 atau /scan schedule off.")
                return
            invalid = [x for x in raw_numbers if x not in SCAN_SCHEDULE_BY_NUMBER]
            if invalid:
                await self.reply(
                    "❌ Nomor jadwal tidak valid: " + ", ".join(invalid) +
                    "\nPilihan hanya 1 sampai 7. Kirim /scan schedule untuk melihat daftar."
                )
                return

            selected_numbers = sorted(set(raw_numbers), key=lambda x: int(x))
            selected_slots = tuple(SCAN_SCHEDULE_BY_NUMBER[x] for x in selected_numbers)
            if self._autostop_triggered:
                await self.reply("⛔ AUTOSTOP sedang TRIGGERED. Reset pengaman sebelum memasang jadwal scanner.")
                return

            # Schedule is a separate trigger, not an alternative scanner mode.
            # Keep an already-running scanner untouched; if OFF, it will turn ON
            # when the first selected WIB slot is reached.
            self.scan_schedule_slots = selected_slots
            self.scan_schedule_waiting = True
            self.scan_schedule_armed_at = datetime.now(TZ)
            self.scan_schedule_activated_at = None
            self._scan_schedule_last_fired_minute = None
            scanner_state = "ON — tetap berjalan" if self.scan_enabled else "OFF — menunggu slot terpilih"
            await self.reply(
                "⏳ VOLUMATIC / SCAN SCHEDULE ARMED\n\n"
                f"SELECTED  : {', '.join(selected_slots)} WIB\n"
                f"SIGNAL TF : M15 • TREND TF: H4\n"
                f"SCANNER   : {scanner_state}\n"
                "TRIGGER   : pada slot terpilih bot menjalankan /scan on\n"
                "AFTER     : scanner ON terus menerus\n"
                "STOP      : /scan off (menghentikan scanner + menghapus jadwal)"
            )
            log.info("[SCAN SCHEDULE] armed | selected=%s | tf=%s", selected_slots, self.timeframe)
            return

        if action == "status":
            schedule_state = (
                f"WAITING ({', '.join(self.scan_schedule_slots)} WIB)"
                if self.scan_schedule_waiting else
                (f"ACTIVATED {self.scan_schedule_activated_at}" if self.scan_schedule_activated_at else "OFF")
            )
            await self.reply(
                f"Scanner: {'ON' if self.scan_enabled else 'OFF'}\n"
                f"Schedule: {schedule_state}\n"
                "Gunakan /scan on, /scan off, atau /scan schedule."
            )
            return

        if action not in {"on", "off"}:
            await self.reply("Gunakan /scan on, /scan off, atau /scan schedule.")
            return

        enable = action == "on"
        if enable and self._autostop_triggered:
            await self.reply(
                "⛔ Scanner masih dikunci oleh AUTOSTOP. Periksa equity/posisi, "
                "jalankan /autostop reset, lalu /scan on untuk mengaktifkan kembali."
            )
            return
        if enable and self.autostop_percent is not None and self._equity_peak is None:
            await self.reply(
                "⏳ AUTOSTOP belum memiliki baseline equity yang valid. Tunggu balance/mark price "
                "tersedia, lalu cek /autostop sebelum mengaktifkan scanner."
            )
            return

        if enable:
            self.scan_enabled = True
            # Manual /scan on and a pending schedule can coexist. The schedule
            # remains armed and will execute /scan on again at its selected slot.
            await self.ws.start()
            self._scan_trigger_now = True
            log.info(
                "[SCAN] explicitly armed by Telegram /scan on | tf=%s | batch=%s | pending_schedule=%s",
                self.timeframe, SCAN_MAX_PAIRS_PER_CYCLE,
                ",".join(self.scan_schedule_slots) if self.scan_schedule_waiting else "none",
            )
            await self.reply(
                f"🟢 Scanner ON • batch {SCAN_MAX_PAIRS_PER_CYCLE}\n"
                f"M15 Volumatic LEN{self.trend_length} mirror · BTC+ALT H4 EMA9/21 · H1 EMA9/21 · fixed swapped SL/TP. "
                "Forced exit: inverse H1 EMA9/21; bubble lawan hanya membatalkan pending. Pending tidak memakai slot."
            )
        else:
            # Acquire the same lock used by _handle_signal so no new trace can be
            # inserted after OFF has been committed and pending cleanup begins.
            async with self._trade_lock:
                self.scan_enabled = False
                self._scanner_symbols.clear()
                self._scan_trigger_now = False
                self._signal_retries.clear()
                self.scan_schedule_waiting = False
                self.scan_schedule_slots = ()
                self.scan_schedule_armed_at = None
                self.scan_schedule_activated_at = None
                self._scan_schedule_last_fired_minute = None
                pending_to_cancel = [
                    trade for trade in self.active_trades.values()
                    if trade.status == "PENDING"
                ]
                for pending_trade in pending_to_cancel:
                    pending_trade.pending_cancel_reason = "SCANNER_OFF"

            canceled = 0
            in_flight = 0
            failed: list[str] = []
            for pending_trade in pending_to_cancel:
                if pending_trade.status != "PENDING":
                    continue
                if pending_trade.entry_inflight:
                    # A MARKET POST already past its synchronous commit point
                    # cannot be recalled. The task is gated before any not-yet-
                    # submitted POST; a committed order remains exchange-managed.
                    in_flight += 1
                    continue
                try:
                    await self._cancel_pending_trade(pending_trade, "SCANNER_OFF")
                    if pending_trade.status != "PENDING":
                        canceled += 1
                    else:
                        failed.append(pending_trade.pair)
                except BinanceRateLimitError:
                    failed.append(pending_trade.pair)
                except Exception as exc:
                    failed.append(pending_trade.pair)
                    log.warning("[SCAN OFF] pending %s cancellation not confirmed: %s", pending_trade.pair, exc)
            await self._save_active_state()
            details = (
                f"Pending setup/order dibatalkan: {canceled}."
                + (f" In-flight execution: {in_flight} (sedang direkonsiliasi; order yang sudah dikirim tidak bisa ditarik dari sisi lokal)." if in_flight else "")
                + (f" Belum terkonfirmasi dibatalkan: {', '.join(sorted(set(failed)))}." if failed else "")
            )
            await self.reply(
                "🟡 SCANNER OFF — ENTRY BARU DIKUNCI\n"
                f"{details}\n"
                "Posisi FILLED tetap dikelola: WebSocket, fixed TP/SL Binance/PAPER, dan forced exit inverse H1 EMA9/21. "
                "Tidak ada ST trailing atau M15 opposite-bubble force close. Jadwal dan retry signal dibersihkan."
            )
        await self._sync_ws_symbols()
        await self._save_runtime_settings()

    async def _apply_analysis_setting(self, name: str, value: Any) -> None:
        setattr(self, name, value)
        self._bubble_trace_states.clear()
        self._signal_retries.clear()
        self._scan_resume_cursor = 0
        self._scan_resume_boundary_ms = 0
        self._scan_trigger_now = self.scan_enabled
        await self._save_runtime_settings()

    async def _handle_len(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            await self.reply(f"LEN Volumatic M15: {self.trend_length}\nUbah: /len 40")
            return
        try:
            value = volumatic.normalize_trend_length(parts[1])
            if value > 370:
                raise ValueError("LEN maksimal 370 (batas history 1.500 candle).")
        except ValueError as exc:
            await self.reply(f"❌ {exc}")
            return
        await self._apply_analysis_setting("trend_length", value)
        await self.reply(f"✅ LEN = {value}. Berlaku untuk sinyal baru.")

    async def _handle_atr(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            await self.reply(f"Supertrend ATR M15: {self.supertrend_atr_length}\nUbah: /atr 10")
            return
        try:
            value = volumatic.normalize_supertrend_atr_length(parts[1])
        except ValueError as exc:
            await self.reply(f"❌ {exc}")
            return
        await self._apply_analysis_setting("supertrend_atr_length", value)
        await self.reply(f"✅ ATR = {value}. Berlaku untuk sinyal baru.")

    async def _handle_factor(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            await self.reply(f"Supertrend Factor M15: {self.supertrend_factor:g}\nUbah: /factor 3")
            return
        try:
            value = volumatic.normalize_supertrend_factor(parts[1])
        except ValueError as exc:
            await self.reply(f"❌ {exc}")
            return
        await self._apply_analysis_setting("supertrend_factor", value)
        await self.reply(f"✅ Factor = {value:g}. Berlaku untuk sinyal baru.")

    async def _handle_rr(self, text: str) -> None:
        """RR is fixed: 3R base, with Volume Liquidity extension up to 4R."""
        await self.reply(
            "RR dikunci permanen: TP dasar 3R, ekstensi Volume Liquidity Trend sampai 4R. "
            "Pada transaksi mirror, SL/TP ditukar dan level absolut dipertahankan; /RR tidak mengubahnya."
        )

    async def _handle_max(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            total, pending_only, filled, live_limits = self._active_slot_counts()
            await self.reply(
                f"Max active positions: {self.max_active_trades}\n"
                f"Active positions: {total}/{self.max_active_trades}\n"
                f"Pending setups (not counted): {pending_only} | Positions: {filled} | Live LIMIT orders: {live_limits}"
            )
            return
        try: value = int(parts[1])
        except ValueError:
            await self.reply("Gunakan /max angka. Contoh: /max 50")
            return
        if value < 1 or value > 1000:
            await self.reply("/max harus antara 1 sampai 1000.")
            return
        self.max_active_trades = value
        await self._save_runtime_settings()
        await self.reply(f"✅ MAX active positions menjadi {value}. Pending setup/order tidak memakai slot; posisi yang sudah ada tidak ditutup otomatis.")

    async def _handle_margin(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            await self.reply(f"Margin target: {self.margin_usdt} USDT")
            return
        value = parse_decimal(parts[1])
        if value < Decimal("0.1"):
            raise ValueError("Margin minimal 0.1 USDT.")
        self.margin_usdt = value
        await self._save_runtime_settings()
        if self.min_margin_enabled:
            await self.reply(
                f"✅ Margin tetap disimpan: {value} USDT. Saat /min ON nilai ini tidak dipakai; "
                "margin dihitung dari minimum order Binance dan leverage."
            )
        else:
            await self.reply(f"✅ Margin entry baru: {value} USDT.")

    async def _handle_leverage(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            await self.reply(f"Leverage target: {self.leverage}x")
            return
        value = int(parts[1])
        if not 1 <= value <= 125:
            raise ValueError("Leverage harus 1–125x; batas pair diverifikasi Binance saat entry REAL.")
        self.leverage = value
        await self._save_runtime_settings()
        await self.reply(f"✅ Leverage untuk entry baru: {value}x.")

    async def _handle_min(self, text: str) -> None:
        parts = text.split()
        if len(parts) == 1:
            state = "ON" if self.min_margin_enabled else "OFF"
            mode = (
                "margin minimum otomatis berdasarkan filter quantity/notional Binance"
                if self.min_margin_enabled else f"margin tetap {self.margin_usdt} USDT"
            )
            await self.reply(
                f"Minimum Margin: {state}\nMode: {mode}\nLeverage: {self.leverage}x\n\n"
                "Gunakan /min on atau /min off. Pengaturan berlaku untuk order baru; "
                "order dan posisi yang sudah ada tidak diubah."
            )
            return
        if len(parts) != 2 or parts[1].lower() not in {"on", "off"}:
            await self.reply("Gunakan /min on atau /min off.")
            return
        enabled = parts[1].lower() == "on"
        self.min_margin_enabled = enabled
        await self._save_runtime_settings()
        if enabled:
            await self.reply(
                "✅ Minimum Margin ON. Setiap order baru akan memakai quantity terkecil "
                "yang memenuhi LOT_SIZE dan MIN_NOTIONAL Binance pada harga saat eksekusi, "
                f"dengan leverage {self.leverage}x. /margin disimpan tetapi tidak dipakai "
                "sampai /min off. Order aktif tidak berubah."
            )
        else:
            await self.reply(
                f"✅ Minimum Margin OFF. Order baru kembali memakai margin target "
                f"/margin {self.margin_usdt} USDT dengan leverage {self.leverage}x. "
                "Order aktif tidak berubah."
            )

    async def _handle_del(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            await self.reply("Gunakan /del PAIR atau /del all untuk membatalkan pending order. Posisi FILLED tidak ditutup oleh /del.")
            return
        target = parts[1].strip().upper()
        pending = [t for t in self.active_trades.values() if t.status == "PENDING" and (target == "ALL" or t.pair == normalize_symbol(target))]
        if not pending:
            await self.reply("Tidak ada pending order yang cocok. Gunakan /close untuk menutup posisi FILLED.")
            return
        for trade in pending:
            await self._cancel_pending_trade(trade, "MANUAL_CANCEL")
        unresolved = sum(t.trade_id in self.active_trades for t in pending)
        confirmed = len(pending) - unresolved
        if unresolved:
            await self.reply(
                f"Cancel diproses: {confirmed}/{len(pending)}. {unresolved} order masih berstatus belum pasti di Binance; "
                "slot tetap ditahan dan bot akan mencoba rekonsiliasi ulang. Periksa tab Orders Binance."
            )
        else:
            await self.reply(f"✅ {confirmed} pending order berhasil dibatalkan.")

    # ============================================================
    # FORCED CLOSE PER KOIN
    # ============================================================
    def _fc_reset_state(self) -> None:
        self._fc_pairs: dict[str, _FcPair] = {}
        self._fc_retry_at: dict[str, float] = {}
        self._fc_flush_pairs: set[str] = set()
        self._fc_inflight: set[str] = set()
        self._losscut_last: dict[str, float] = {}
        self._losscut_retry: dict[str, float] = {}
        self._fc_last_flush: datetime | None = None
        self._fc_flush_total = 0
        self._fc_last_event = 0.0

    async def _fc_bootstrap_pair(self, pair: str, st: _FcPair) -> None:
        now_ms = int(time.time() * 1000)
        rows = await self.rest._get("/fapi/v1/klines", {"symbol": pair, "interval": "1m", "limit": 120})
        m1 = BinanceREST._pack_kline_rows(rows, 60_000, now_ms)
        if len(m1) < FC_ATR_PERIOD + FC_ATR_BASE_CANDLES:
            raise RuntimeError("candle M1 belum cukup")
        atr = volumatic._backtest_atr(m1["h"], m1["l"], m1["c"], FC_ATR_PERIOD)
        valid = atr[np.isfinite(atr)]
        for r in m1:
            st.m1.append((int(r["t"]), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"])))
        for v in valid[-(FC_ATR_BASE_CANDLES + 1):]:
            st.atr_hist.append(float(v))
        st.atr_closed = float(valid[-1])

    @staticmethod
    def _fc_atr_ratio(st: _FcPair, high: float, low: float) -> float | None:
        hist = list(st.atr_hist)
        if st.atr_closed is None or not st.m1 or len(hist) < 20:
            return None
        baseline = sum(hist) / len(hist)
        if baseline <= 0:
            return None
        prev_close = st.m1[-1][4]
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        return ((st.atr_closed * (FC_ATR_PERIOD - 1) + tr) / FC_ATR_PERIOD) / baseline

    async def _fc_on_kline(self, pair: str, k: dict[str, Any]) -> None:
        st = self._fc_pairs.get(pair)
        if st is None:
            return
        try:
            interval = str(k.get("i") or "")
            t = int(k["t"]); o = float(k["o"]); h = float(k["h"]); l = float(k["l"]); c = float(k["c"])
            closed = bool(k.get("x"))
        except (KeyError, TypeError, ValueError):
            return
        self._fc_last_event = time.monotonic()
        if interval == "1m":
            self._fc_on_m1(pair, st, t, o, h, l, c, closed)
        elif interval == "5m":
            await self._fc_on_m5(pair, st, t, o, c, closed)

    def _fc_on_m1(self, pair: str, st: _FcPair, t: int, o: float, h: float, l: float, c: float, closed: bool) -> None:
        if not st.m1 or st.atr_closed is None:
            return
        last_t = st.m1[-1][0]
        if t <= last_t:
            return
        if t - last_t > 60_000:
            self._fc_pairs.pop(pair, None)  # gap: bootstrap ulang oleh sync loop
            return
        ratio = self._fc_atr_ratio(st, h, l)
        if closed:
            prev_close = st.m1[-1][4]
            tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
            st.atr_closed = (st.atr_closed * (FC_ATR_PERIOD - 1) + tr) / FC_ATR_PERIOD
            st.atr_hist.append(st.atr_closed)
            st.m1.append((t, o, h, l, c))
        if ratio is None:
            return
        st.last_ratio = ratio
        if st.need_calm:
            if ratio < FC_ATR_MULTIPLIER:
                st.need_calm = False
            return
        if st.alert:
            st.peak_ratio = max(st.peak_ratio, ratio)
            return
        if ratio >= FC_ATR_MULTIPLIER and self.fc_enabled and any(x.pair == pair for x in self.active_trades.values()):
            m5 = st.m5_open
            st.alert = True
            st.ref = float(m5[1]) if m5 else float(o)
            st.m5_t = int(m5[0]) if m5 else (t // 300_000) * 300_000
            st.checks = FC_ALERT_M5_CHECKS
            st.peak_ratio = ratio
            log.warning("[FC] WASPADA %s | ATR14 M1 %.2fx rata-rata | ref M5 open=%s | menunggu close M5", pair, ratio, st.ref)

    async def _fc_on_m5(self, pair: str, st: _FcPair, t: int, open_: float, close: float, closed: bool) -> None:
        if not closed:
            st.m5_open = (t, open_)
            return
        if not st.alert or t < st.m5_t or st.ref <= 0:
            return
        st.checks -= 1
        ref = st.ref
        down = (ref - close) / ref * 100.0
        up = (close - ref) / ref * 100.0
        victims = [
            x for x in self.active_trades.values() if x.pair == pair and (
                (x.direction == "LONG" and down >= FC_ADVERSE_MOVE_PCT) or (x.direction == "SHORT" and up >= FC_ADVERSE_MOVE_PCT)
            )
        ]
        log.info("[FC] close M5 %s=%s | turun=%.3f%% naik=%.3f%% (batas %.2f%%) | sisa cek=%s",
                 pair, close, down, up, FC_ADVERSE_MOVE_PCT, st.checks)
        if victims and self.fc_enabled:
            st.alert = False
            st.need_calm = True
            move = down if victims[0].direction == "LONG" else up
            self._fc_launch(
                "FORCED_CLOSE_ALT_SPIKE", victims,
                f"{pair} {move:.2f}% melawan posisi (ATR M1 {st.peak_ratio:.2f}x)",
            )
            return
        if st.checks <= 0 or not self.active_trades:
            st.alert = False

    def _check_loss_cut(self, symbol: str, price: Decimal) -> None:
        if not self.loss_cut_enabled or price <= 0:
            return
        now = time.monotonic()
        if now - self._losscut_last.get(symbol, 0.0) < 1.0:
            return
        self._losscut_last[symbol] = now
        for trade in list(self.active_trades.values()):
            if trade.pair != symbol or trade.status != "FILLED" or trade.trade_id in self._fc_inflight:
                continue
            if now < self._losscut_retry.get(trade.trade_id, 0.0):
                continue
            entry = trade.fill_price or trade.entry
            if trade.real_enabled:
                row = self.real.cached_position(trade.pair, trade.entry_side)
                row_entry = self._safe_decimal(row.get("entryPrice")) if isinstance(row, dict) else Decimal("0")
                if row_entry > 0:
                    entry = row_entry
            if not entry or entry <= 0:
                continue
            adverse = (entry - price) / entry * Decimal("100") if trade.direction == "LONG" else (price - entry) / entry * Decimal("100")
            if adverse < self.loss_cut_pct:
                continue
            if trade.real_enabled and self._binance_cooldown_remaining() > 0:
                continue
            self._losscut_retry[trade.trade_id] = now + 30.0
            log.warning("[LOSS CUT] %s %s %s floating -%.2f%% >= -%s%% | cut market", "REAL" if trade.real_enabled else "PAPER", trade.pair, trade.direction, adverse, self.loss_cut_pct)
            self._fc_launch(LOSS_CUT_REASON, [trade], f"{trade.pair} floating -{adverse:.2f}%")

    def _fc_launch(self, reason: str, victims: list[Trade], detail: str) -> None:
        task = asyncio.create_task(
            self._forced_close_all(reason, trades=victims, detail=detail),
            name=f"forced-close-{victims[0].pair}",
        )
        self._entry_tasks.add(task)
        task.add_done_callback(self._entry_tasks.discard)

    def _fc_desired_pairs(self) -> list[str]:
        if not self.fc_enabled:
            return []
        trades = list(self.active_trades.values())
        ordered = [t.pair for t in trades if t.status == "FILLED"] + [t.pair for t in trades if t.status == "PENDING"]
        return list(dict.fromkeys(ordered))

    async def _fc_sync_loop(self, ws: Any) -> None:
        def msg(method: str, pair: str) -> str:
            p = pair.lower()
            return json.dumps({"method": method, "params": [f"{p}@kline_1m", f"{p}@kline_5m"], "id": int(time.time() * 1000) % 1_000_000_000})

        subscribed: set[str] = set()
        while self._running:
            desired = self._fc_desired_pairs()
            now = time.monotonic()
            for pair in desired:
                st = self._fc_pairs.get(pair)
                if st is not None:
                    st.idle_since = None
            for pair in desired:
                if pair in self._fc_pairs or self._fc_retry_at.get(pair, 0.0) > now:
                    continue
                st = _FcPair()
                try:
                    await self._fc_bootstrap_pair(pair, st)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._fc_retry_at[pair] = time.monotonic() + 20.0
                    log.warning("[FC] bootstrap %s gagal: %s", pair, exc)
                    continue
                self._fc_pairs[pair] = st
                if pair not in subscribed:
                    subscribed.add(pair)
                    await ws.send(msg("SUBSCRIBE", pair))
            for pair, st in list(self._fc_pairs.items()):
                if pair in desired:
                    continue
                if st.idle_since is None:
                    st.idle_since = now
                elif now - st.idle_since > FC_IDLE_KEEP_SECONDS:
                    self._fc_pairs.pop(pair, None)
                    if pair in subscribed:
                        subscribed.discard(pair)
                        await ws.send(msg("UNSUBSCRIBE", pair))
            await asyncio.sleep(2.0)

    async def _fc_guard_loop(self) -> None:
        backoff = WS_RECONNECT_MIN
        while self._running:
            sync_task: asyncio.Task | None = None
            fc_proxy_manager = self._market_data_proxy_manager()
            fc_proxy_generation = int(fc_proxy_manager.generation)
            try:
                if self._binance_cooldown_remaining() > 0:
                    await asyncio.sleep(5.0)
                    continue
                self._fc_pairs.clear()
                if getattr(fc_proxy_manager, "paper_only", False):
                    await fc_proxy_manager.wait_until_ready()
                    fc_proxy_generation = int(fc_proxy_manager.generation)
                async with ws_connect(
                    BINANCE_WS_BASE, **fc_proxy_manager.ws_kwargs(),
                    ping_interval=None, ping_timeout=None, close_timeout=3, max_queue=512,
                ) as ws:
                    self._fc_ws = ws
                    if (
                        self._market_data_proxy_manager() is not fc_proxy_manager
                        or int(fc_proxy_manager.generation) != fc_proxy_generation
                    ):
                        self._fc_expected_route_disconnect = True
                        raise ConnectionError("FC route berubah saat connect; reconnect pada lane terbaru.")
                    backoff = WS_RECONNECT_MIN
                    sync_task = asyncio.create_task(self._fc_sync_loop(ws), name="fc-sync")
                    while self._running:
                        if (
                            self._market_data_proxy_manager() is not fc_proxy_manager
                            or int(fc_proxy_manager.generation) != fc_proxy_generation
                        ):
                            self._fc_expected_route_disconnect = True
                            raise ConnectionError("FC proxy route berubah; reconnect pada egress terbaru.")
                        if sync_task.done():
                            sync_task.result()
                            raise ConnectionError("FC sync berhenti.")
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                        except asyncio.TimeoutError:
                            pong = await ws.ping()
                            await asyncio.wait_for(pong, timeout=10.0)
                            continue
                        if raw is None:
                            raise ConnectionError("WebSocket FC menerima close.")
                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        data = payload.get("data", payload) if isinstance(payload, dict) else None
                        if isinstance(data, dict) and data.get("e") == "kline" and isinstance(data.get("k"), dict):
                            await self._fc_on_kline(normalize_symbol(str(data.get("s") or "")), data["k"])
            except asyncio.CancelledError:
                break
            except BinanceRateLimitError:
                await asyncio.sleep(5.0)
                continue
            except Exception as exc:
                if not self._running:
                    break
                if self._fc_expected_route_disconnect:
                    self._fc_expected_route_disconnect = False
                    log.info("[FC] koneksi lama ditutup karena route berubah; reconnect otomatis.")
                else:
                    if getattr(fc_proxy_manager, "paper_only", False):
                        try:
                            fc_proxy_manager.observe_transport_error(f"WS forced-close: {exc}")
                        except Exception:
                            pass
                    log.warning("[FC] guard terputus; reconnect: %s", exc)
            finally:
                if self._fc_ws is not None:
                    self._fc_ws = None
                if sync_task is not None:
                    sync_task.cancel()
            if not self._running:
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, WS_RECONNECT_MAX)

    async def _fc_exposure_off(self, trade: Trade, reason: str, cancel_reason: str, summary: dict[str, Any]) -> Decimal | None:
        if trade.status == "PENDING":
            for _ in range(50):
                if not trade.entry_inflight:
                    break
                await asyncio.sleep(0.1)
            if trade.status == "PENDING" and not trade.entry_inflight:
                await self._cancel_pending_trade(trade, cancel_reason)
                if trade.status != "PENDING":
                    summary["canceled"] += 1
                return None
        if trade.status != "FILLED":
            return None
        price = self._current_price(trade.pair)
        if not trade.real_enabled:
            return price if price is not None else await self.rest.get_price(trade.pair)
        previous_reason = trade.protection_exit_reason
        trade.protection_exit_reason = reason
        try:
            position = self.real.cached_position(trade.pair, trade.entry_side)
            from_cache = position is not None
            response: dict[str, Any] | None = None
            for _attempt in range(2):
                if position is None:
                    position = await self.real.get_position(trade.pair, trade.entry_side)
                if position is None:
                    trade.protection_exit_reason = previous_reason
                    return None  # sudah flat (SL/TP/manual); rekonsiliasi biasa yang mencatat
                try:
                    response = await self.real.place_market_close(
                        symbol=trade.pair, position=position, entry_direction=trade.entry_side,
                    )
                    break
                except BinanceRateLimitError:
                    raise
                except BinanceAPIError:
                    if from_cache:
                        position, from_cache = None, False
                        continue
                    raise
            if response is None:
                raise RuntimeError("Market close tidak terkirim.")
            avg = self._safe_decimal(response.get("avgPrice"))
            if avg <= 0:
                executed = self._safe_decimal(response.get("executedQty"))
                quote = self._safe_decimal(response.get("cumQuote"))
                avg = quote / executed if executed > 0 and quote > 0 else Decimal("0")
            if avg > 0:
                return avg
            return price if price is not None else (trade.fill_price or trade.entry)
        except Exception:
            trade.protection_exit_reason = previous_reason
            raise

    async def _fc_settle(self, trade: Trade, exit_price: Decimal, reason: str, summary: dict[str, Any]) -> None:
        if trade.status != "FILLED":
            return
        if trade.real_enabled:
            if await self.real.get_position(trade.pair, trade.entry_side) is not None:
                summary["failed"].append(f"{trade.pair} belum flat")
                return
            try:
                await self._cancel_real_protections(trade)
            except Exception as exc:
                log.warning("[FC] cleanup SL/TP %s tertunda: %s", trade.pair, exc)
        await self._finalize_trade(trade, "CLOSED", exit_price, reason)
        if trade.status == "CLOSED":
            summary["closed"].append((trade.pair, trade.direction, trade.pnl_percent))

    async def _forced_close_all(
        self, reason: str = "FORCED_CLOSE_ALT_SPIKE", *, trades: list[Trade] | None = None, detail: str = "",
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"closed": [], "canceled": 0, "failed": [], "busy": False}
        pool = list(trades) if trades is not None else list(self.active_trades.values())
        pool = [t for t in pool if t.trade_id not in self._fc_inflight]
        if not pool:
            summary["busy"] = trades is not None
            return summary
        ids = {t.trade_id for t in pool}
        pairs = {t.pair for t in pool}
        cancel_reason = "MANUAL_CANCEL" if reason == "MANUAL_CLOSE" else reason
        started = time.monotonic()
        self._fc_inflight |= ids
        self._fc_flush_pairs |= pairs
        tokens = (FORCED_CLOSE_PRIORITY.set(True), REAL_PRIORITY.set(True))
        try:
            for _pass in range(FC_MAX_PASSES):
                targets = [t for t in self.active_trades.values() if t.trade_id in ids]
                if not targets:
                    break
                summary["failed"].clear()
                exits: dict[str, Decimal] = {}

                async def phase_a(trade: Trade) -> None:
                    try:
                        px = await self._fc_exposure_off(trade, reason, cancel_reason, summary)
                        if px is not None:
                            exits[trade.trade_id] = px
                    except Exception as exc:
                        summary["failed"].append(f"{trade.pair}: {str(exc)[:80]}")

                await asyncio.gather(*(phase_a(t) for t in targets))
                by_id = {t.trade_id: t for t in targets}

                async def phase_b(trade_id: str) -> None:
                    try:
                        await self._fc_settle(by_id[trade_id], exits[trade_id], reason, summary)
                    except Exception as exc:
                        summary["failed"].append(f"{by_id[trade_id].pair}: {str(exc)[:80]}")

                await asyncio.gather(*(phase_b(i) for i in exits))
                if not any(t.trade_id in self.active_trades for t in targets):
                    summary["failed"].clear()
                    break
                await asyncio.sleep(0.3)
        finally:
            FORCED_CLOSE_PRIORITY.reset(tokens[0])
            REAL_PRIORITY.reset(tokens[1])
            self._fc_inflight -= ids
            self._fc_flush_pairs -= pairs
        elapsed = time.monotonic() - started
        remaining = [t.pair for t in self.active_trades.values() if t.trade_id in ids]
        if remaining and not summary["failed"]:
            summary["failed"].append("masih aktif: " + ", ".join(remaining[:10]))
        if reason.startswith("FORCED_CLOSE_ALT"):
            self._fc_last_flush = now_utc()
            self._fc_flush_total += 1
        await self._record_event(
            "FORCED_CLOSE", None, reason=reason, closed=len(summary["closed"]),
            canceled=summary["canceled"], failed=len(summary["failed"]), seconds=round(elapsed, 2),
        )
        if reason.startswith("FORCED_CLOSE") and reason != LOSS_CUT_REASON and (summary["closed"] or summary["canceled"] or summary["failed"]):
            lines = [f"{pair} {direction} {fmt_num(pnl, 2)}%" for pair, direction, pnl in summary["closed"][:15]]
            if len(summary["closed"]) > 15:
                lines.append(f"... +{len(summary['closed']) - 15} lainnya")
            await self.reply(
                f"⚡ FORCED CLOSE • {detail or reason}\n"
                f"Ditutup: {len(summary['closed'])} | Trace/pending dibatalkan: {summary['canceled']} | Gagal: {len(summary['failed'])}\n"
                + ("\n".join(lines) + "\n" if lines else "")
                + (f"Gagal: {'; '.join(summary['failed'][:5])}\n" if summary["failed"] else "")
                + f"Durasi: {elapsed:.1f}s • Scanner tetap {'ON' if self.scan_enabled else 'OFF'}"
            )
        elif summary["failed"]:
            await self.reply("⚠️ Close gagal sebagian: " + "; ".join(summary["failed"][:5]))
        return summary

    async def _handle_forced(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else "status"
        if arg in {"on", "off"}:
            self.fc_enabled = arg == "on"
            if not self.fc_enabled:
                for st in self._fc_pairs.values():
                    st.alert = False
            await self._save_runtime_settings()
            await self.reply(f"Forced Close: {'ON' if self.fc_enabled else 'OFF'}")
            return
        alerts = [p for p, st in self._fc_pairs.items() if st.alert]
        await self.reply(
            f"FORCED CLOSE: {'ON' if self.fc_enabled else 'OFF'} (per koin)\n"
            f"Waspada: ATR14 M1 ≥ {FC_ATR_MULTIPLIER}x rata-rata\n"
            f"Trigger: close M5 ≥ {FC_ADVERSE_MOVE_PCT}% melawan arah posisi\n"
            f"Dipantau: {len(self._fc_pairs)} koin | Mode waspada: {', '.join(alerts) if alerts else '-'}\n"
            f"Forced close terjadi: {self._fc_flush_total}x"
        )

    async def _handle_mirror(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else "status"
        if arg in {"on", "off"}:
            self.mirror_enabled = arg == "on"
            await self._save_runtime_settings()
            await self.reply(
                f"MODE: {'MIRROR' if self.mirror_enabled else 'NORMAL'}\n"
                "Berlaku untuk sinyal baru; posisi/pending yang sudah ada tidak berubah"
            )
            return
        await self.reply(
            f"MODE: {'MIRROR' if self.mirror_enabled else 'NORMAL'}\n"
            + ("Arah dibalik, SL/TP ditukar (absolut)" if self.mirror_enabled
               else "Arah sesuai sinyal bubble, SL Supertrend, TP RR/liquidity")
        )

    async def _handle_h1(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else "status"
        if arg in {"on", "off"}:
            self.h1_exit_enabled = arg == "on"
            self._h1_toggle_generation += 1
            await self._save_runtime_settings()
            await self.reply(f"H1 EMA Forced Close: {'ON' if self.h1_exit_enabled else 'OFF'}")
            return
        n = sum(1 for t in self.active_trades.values() if t.status == "FILLED")
        await self.reply(
            f"H1 EMA FORCED CLOSE: {'ON' if self.h1_exit_enabled else 'OFF'}\n"
            "Exit saat H1 EMA9/21 cross berlawanan arah posisi (close market)\n"
            f"Filter entry H1 tidak terpengaruh • posisi dipantau: {n}"
        )

    async def _handle_close(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            await self.reply("Gunakan /close PAIR atau /close all untuk menutup posisi FILLED dan membatalkan pending pada pair tersebut.")
            return
        target = parts[1].strip().upper()
        matches = [t for t in self.active_trades.values() if target == "ALL" or t.pair == normalize_symbol(target)]
        if not matches:
            await self.reply("Tidak ada trade aktif untuk pair tersebut.")
            return
        result = await self._forced_close_all(
            "FORCED_CLOSE_MANUAL" if target == "ALL" else "MANUAL_CLOSE", trades=matches,
            detail="/close all" if target == "ALL" else "",
        )
        if result["busy"]:
            await self.reply("Forced close sedang berjalan; coba lagi sebentar.")

    async def _handle_remove(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        if len(parts) < 2:
            await self.reply("Gunakan /remove TRADE_ID atau /remove PAIR untuk menghapus satu record trade dari statistik. Event audit tidak dihapus.")
            return
        key = parts[1].strip().upper()
        index = next((i for i, r in enumerate(self.history_records) if str(r.get("trade_id", "")).upper() == key), None)
        if index is None:
            index = next((i for i in range(len(self.history_records)-1, -1, -1) if str(self.history_records[i].get("pair", "")).upper() == normalize_symbol(key)), None)
        if index is None:
            await self.reply("Record trade tidak ditemukan.")
            return
        removed = self.history_records.pop(index)
        await self._persist_history()
        await self._record_event("HISTORY_RECORD_REMOVED", None, pair=removed.get("pair"), removed_trade_id=removed.get("trade_id"))
        await self.reply(f"✅ Record {removed.get('trade_id')} dihapus dari trade history. Event audit dipertahankan.")

    async def _handle_resetstats(self) -> None:
        stamp = now_local().strftime("%Y%m%d-%H%M%S")
        archive_path = f"{self.session_data_dir}/archive/trades-{stamp}.json"
        archive = json.dumps(self.history_records, ensure_ascii=False, indent=2).encode()
        await self._persist_bytes(archive_path, archive, "volumatic: archive stats")
        count = len(self.history_records)
        self.history_records = []
        await self._persist_history()
        await self.reply(f"✅ Statistik trade direset. {count} record diarsipkan ke {archive_path}. Posisi aktif dan event log tidak dihapus.")

    async def _handle_reset(self, text: str) -> None:
        if len(text.split()) < 2 or text.split()[1].upper() != "CONFIRM":
            await self.reply("⚠️ Reset hanya pencatatan (bukan posisi Binance). Pastikan semua pending/posisi sudah selesai, lalu gunakan /reset CONFIRM.")
            return
        if any(t.status in {"PENDING", "FILLED"} for t in self.active_trades.values()):
            await self.reply("❌ Reset diblokir karena masih ada pending order/posisi aktif. Selesaikan terlebih dahulu.")
            return
        self.history_records = []
        self.history_events = []
        self.notes = []
        await self._persist_history()
        await self._persist_bytes(self.session_notes_path, b"[]", "volumatic: reset session notes")
        await self.reply("✅ Riwayat, event, dan catatan dikosongkan. Snapshot runtime tetap dipertahankan.")

    async def _show_balance(self) -> None:
        if self.real_mode or any(t.real_enabled for t in self.active_trades.values()):
            rows = await self.real.get_futures_balance()
            usdt = next((r for r in rows if str(r.get("asset", "")).upper() == "USDT"), {})
            await self.reply("BINANCE USD-M BALANCE\n\n" + f"Balance: {usdt.get('balance', '-')} USDT\nAvailable: {usdt.get('availableBalance', '-')} USDT\nUnrealized PnL: {usdt.get('crossUnPnl', '-')} USDT")
        else:
            realized = sum((
                Decimal(str(r.get("pnl_usdt") or "0"))
                for r in self.history_records
                if r.get("strategy_name") == volumatic.STRATEGY_NAME and not r.get("real_enabled")
            ), Decimal("0"))
            await self.reply(f"PAPER BALANCE\n\nInitial: {SIM_START_BALANCE} USDT\nRealized PnL: {realized:.4f} USDT\nEquity estimate: {(SIM_START_BALANCE + realized):.4f} USDT")

    async def _api_report(self) -> str:
        calls = API_STATS.window(60.0)
        weight = API_STATS.window_weight(60.0)
        header_age = (
            max(0.0, time.monotonic() - API_STATS.used_weight_at)
            if API_STATS.used_weight_at is not None else None
        )
        if API_STATS.used_weight is None or header_age is None:
            header_text = "-"
            gap_text = "n/a"
        elif header_age <= 60.0:
            header_text = f"{API_STATS.used_weight}/{BINANCE_IP_WEIGHT_LIMIT} ({header_age:.0f}s ago)"
            gap_text = f"~{max(0, API_STATS.used_weight - weight)} weight not explained by this process estimate"
        else:
            header_text = f"STALE {API_STATS.used_weight} ({header_age:.0f}s ago)"
            gap_text = "n/a (header older than 60s)"
        return (
            "BINANCE API (60s)\n"
            f"Requests: {sum(calls.values())}\nEstimated weight: {weight}/{BINANCE_IP_WEIGHT_LIMIT}\n"
            f"Header weight: {header_text}\nIP vs local estimate: {gap_text}\n"
            f"Lifetime requests: {API_STATS.total}\nRate-limit hits: {API_STATS.limit_hits}\n"
            f"Cooldown remaining: {BINANCE_COOLDOWN.remaining():.0f}s\n"
            f"Cooldown reason: {BINANCE_COOLDOWN.reason() or '-'}\n"
        )

    async def _refresh_exchange_open_orders_for_trade_view(self) -> str | None:
        """Refresh live Binance open orders only when the user explicitly asks /trade.

        The User Data WS remains the realtime path. This one-shot REST snapshot is
        a recovery path for missed ORDER_TRADE_UPDATE events or WS reconnect gaps.
        It deliberately skips requests during the global Binance cooldown.
        """
        if not getattr(self.real, "configured", False):
            return "Binance snapshot: API belum dikonfigurasi; menampilkan cache lokal."
        cooldown = self._binance_cooldown_remaining()
        if cooldown > 0:
            return f"Binance snapshot: REST cooldown {cooldown:.0f}s; menampilkan cache WebSocket/lokal."
        try:
            rows = await self.real.get_open_orders(None)
        except BinanceRateLimitError as exc:
            await self._notify_binance_cooldown(exc, source="TRADE VIEW OPEN-ORDER SYNC")
            return f"Binance snapshot gagal karena rate limit; cache WebSocket/lokal dipakai. {str(exc)[:180]}"
        except Exception as exc:
            log.warning("[TRADE VIEW] openOrders snapshot gagal; fallback ke cache | %s", exc)
            return f"Binance snapshot gagal; cache WebSocket/lokal dipakai. {str(exc)[:180]}"

        live_rows = [
            row for row in rows
            if str(row.get("status") or row.get("X") or "NEW").upper()
            in {"NEW", "PARTIALLY_FILLED"}
        ]
        # openOrders is an account-wide snapshot. Replace only the open-order
        # projection, then reconcile/adopt each current exchange order. Existing
        # local pending trades are retained if an order is temporarily absent.
        self.exchange_open_orders.clear()
        for row in live_rows:
            await self._upsert_exchange_order_snapshot(row, source="TRADE_COMMAND_SYNC")
        self.exchange_snapshot_at = now_utc()
        await self._sync_ws_symbols()
        log.info(
            "[TRADE VIEW] Binance openOrders snapshot refreshed | active_orders=%s | adopted_cache=%s",
            len(live_rows), len(self.exchange_open_orders),
        )
        return f"Binance snapshot: {len(live_rows)} open order aktif berhasil disinkronkan."

    def _trade_h1_ema_status_line(self, trade: Trade) -> str:
        """Render H1 EMA9/21 inverse-cross state for v2.4.0 positions."""
        if trade.strategy_version != volumatic.STRATEGY_VERSION:
            state = str(trade.ema_exit_state or "UNKNOWN").upper()
            reason = str(trade.ema_exit_reason or "-")
            return f"LEGACY M15 FORCED EXIT: {state} • reason: {reason}"
        state = str(trade.ema_exit_state or "UNKNOWN").upper()
        reason = str(trade.ema_exit_reason or "-")
        last = (
            format_wib(datetime.fromtimestamp(trade.ema_exit_last_open_ms / 1000.0, tz=timezone.utc))
            if trade.ema_exit_last_open_ms else "menunggu warm-up H1"
        )
        return f"H1 EMA9/21 inverse-cross: {state} • last close: {last} • trigger: {reason}"

    async def show_trades(self) -> None:
        snapshot_note = await self._refresh_exchange_open_orders_for_trade_view()
        raw_active = [t for t in self.active_trades.values() if t.status in {"PENDING", "FILLED"}]
        # Build per-pair exchange-order projection from WS/snapshot cache. This
        # is deliberately memory-only: /trade never makes a REST request.
        orders_by_pair_direction: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for raw_order in self.exchange_open_orders.values():
            fields = self._exchange_order_fields(raw_order)
            if not fields or fields["status"] not in {"NEW", "PARTIALLY_FILLED"}:
                continue
            orders_by_pair_direction.setdefault((fields["symbol"], fields["direction"]), []).append(fields)

        # Deduplicate races between ORDER_TRADE_UPDATE and ACCOUNT_UPDATE while
        # keeping a single canonical trade row per pair/direction/status.
        deduped: dict[tuple[str, str, str], Trade] = {}
        for trade in raw_active:
            key = (trade.pair, trade.direction, trade.status)
            current = deduped.get(key)
            score = lambda item: (
                int(bool(item.real_enabled)),
                int(bool(item.entry_order_id or item.entry_client_order_id)),
                int(bool(item.exchange_adopted)),
                item.filled_at.timestamp() if item.filled_at else item.created_at.timestamp(),
            )
            if current is None or score(trade) > score(current):
                deduped[key] = trade
        active = list(deduped.values())
        represented_directions = {(t.pair, t.direction) for t in active}
        represented_filled_directions = {
            (t.pair, t.direction) for t in active if t.status == "FILLED"
        }
        slot_count, pending_slots, filled_slots, live_limits = self._active_slot_counts()
        lines = [
            f"ACTIVE POSITIONS • {slot_count}/{self.max_active_trades}\n"
            f"PENDING SETUPS (NOT COUNTED): {pending_slots} • LIVE LIMITS (NOT COUNTED): {live_limits}\n"
            f"Strategy: M15 Volumatic LEN{self.trend_length} mirror + BTC+ALT H4 EMA9/21 + H1 EMA9/21\n"
            "Entry: confirmed bubble → mirrored side; absolute switched SL/TP\n"
            "Exit: fixed SL/TP atau inverse H1 EMA9/21; M15 opposite bubble cancels pending only\n"
            f"Permanent bans: {len(self.banned_symbols)}\n"
            + (f"{snapshot_note}\n" if snapshot_note else "")
        ]

        for t in sorted(active, key=lambda x: (x.status, x.pair)):
            price = self._current_price(t.pair)
            matching_orders = orders_by_pair_direction.get((t.pair, t.direction), [])
            matching_order = next((
                item for item in matching_orders
                if (t.entry_client_order_id and item["client_id"] == t.entry_client_order_id)
                or (t.entry_order_id is not None and str(item["order_id"]) == str(t.entry_order_id))
            ), None)
            # If exchange sends an order update before the local IDs are
            # reconciled, pair+direction is still enough to display its live
            # remainder without generating a duplicate trade row.
            if matching_order is None and matching_orders and t.real_enabled:
                matching_order = matching_orders[0]

            if t.status == "PENDING":
                order_detail = ""
                if matching_order:
                    order_detail = (
                        f"\nBinance: {matching_order['status']} • Order ID: {matching_order['order_id'] or '-'}"
                        f"\nClient ID: {matching_order['client_id'] or '-'}"
                        f"\nExecuted: {format_qty(matching_order['executed_qty'])} / {format_qty(matching_order['original_qty'])}"
                        f" • Remaining: {format_qty(matching_order['remaining_qty'])}"
                    )
                elif t.real_intent and not t.real_enabled:
                    order_detail = "\nStatus: " + ("MARKET sedang diproses" if t.entry_inflight else "menunggu retest level bubble")
                elif t.real_enabled:
                    order_detail = f"\nBinance: {t.entry_order_status} • {t.real_state}"
                lines.append(
                    f"⏳ {t.pair} • PENDING {t.direction} ({t.timeframe} • LEN {t.trend_length})\n"
                    f"Entry reference (next M15 open): {fmt_price(t.entry)}\n"
                    f"Trace status: {('WAIT TOUCH dari ' + (t.entry_cross_from or '?')) if (t.mirror_trade and MIRROR_ENTRY_AT_LEVEL) else ('ARMED' if t.entry_touch_armed else 'WAITING APPROACH')} | expires: {format_wib(t.expires_at)}\n"
                    f"SL absolut: {fmt_price(t.stop_loss or t.reference_sl)} | TP absolut: {fmt_price(t.take_profit)} | effective RR: 1:{decimal_to_str(t.take_profit_rr)}\n"
                    f"Qty: {format_qty(t.quantity or Decimal('0'))} | Margin: {t.margin_usdt} USDT | Lev: {t.leverage}x\n"
                    f"Sizing: {'MINIMUM AUTO' if t.min_margin_mode else 'FIXED TARGET'}\n"
                    + (
                        "EXCHANGE ACK UNKNOWN: verifikasi clientOrderId; POST tidak akan dikirim ulang\n"
                        if t.real_enabled and t.real_submit_ambiguous
                        else (
                            "Legacy GTC state: hanya untuk rekonsiliasi order dari versi sebelumnya\n"
                            if t.real_enabled and t.preserve_gtc_after_cooldown
                            else (
                                f"Expires: {format_wib(t.expires_at)}\n"
                                if t.entry_order_created_at else
                                f"Valid sampai: {format_wib(t.expires_at)} · batal jika bubble berlawanan\n"
                            )
                        )
                    )
                    + f"Mode: {'REAL' if (t.real_enabled or t.real_intent) else 'PAPER'}"
                    + order_detail
                    + (f"\nCancel/expiry ditunda: {t.pending_cancel_reason}" if t.pending_cancel_reason else "")
                    + ("\n⚠️ Late fill saat Binance REST cooldown; segera direkonsiliasi." if t.late_fill_during_api_cooldown else "")
                )
            else:
                entry = t.fill_price or t.entry
                pnl_pct = None
                pnl_usdt = None
                if price is not None and entry > 0:
                    move = price - entry if t.direction == "LONG" else entry - price
                    pnl_pct = move / entry * Decimal("100")
                    pnl_usdt = move * (t.quantity or Decimal("0"))
                remainder_note = ""
                if matching_order:
                    order_label = "LIMIT"
                    remainder_note = (
                        f"\nENTRY {order_label} REMAINDER: {matching_order['status']}"
                        f" • Remaining {format_qty(matching_order['remaining_qty'])}"
                        f" • Order ID {matching_order['order_id'] or '-'}"
                    )
                elif t.real_enabled and not t.entry_order_terminal:
                    order_label = "LIMIT"
                    remainder_note = f"\nEntry {order_label} remainder: status menunggu konfirmasi exchange"
                lines.append(
                    f"{'🟢' if t.direction == 'LONG' else '🔴'} {t.pair} • {t.direction} FILLED ({t.timeframe} • LEN {t.trend_length})\n"
                    f"Entry: {fmt_price(entry)} | Live: {fmt_price(price)}\n"
                    + (
                        f"Tanpa SL/TP · tidak ada proteksi lokal yang terpasang\n"
                        if t.protection_state == NO_SLTP else
                        f"Fixed SL: {fmt_price(t.stop_loss or t.reference_sl)} | "
                        f"Fixed TP: {fmt_price(t.take_profit)} | effective RR 1:{decimal_to_str(t.take_profit_rr)}\n"
                        f"{'Mirror source' if t.mirror_trade else 'Signal'}: {t.signal_direction or '-'} | M15 Supertrend ATR{t.supertrend_atr_length} • Factor {t.supertrend_factor:g} | Strategy v{t.strategy_version}\n"
                        f"Protection: {t.protection_state} (SL {t.sl_algo_status} / TP {t.tp_algo_status})\n"
                        f"Algo IDs: SL {t.sl_algo_id or '-'} / TP {t.tp_algo_id or '-'}\n"
                        f"{self._trade_h1_ema_status_line(t)}\n"
                    )
                    + f"Strategy v{t.strategy_version}\n"
                    f"Floating: {fmt_num(pnl_pct, 2)}% | {fmt_num(pnl_usdt, 4)} USDT\n"
                    f"Qty: {format_qty(t.quantity or Decimal('0'))} | Margin est.: {t.margin_usdt} USDT | Lev: {t.leverage}x\n"
                    f"Sizing: {'MINIMUM AUTO' if t.min_margin_mode else 'FIXED TARGET'}\n"
                    + remainder_note
                    + f"\nHolding: {duration_text((now_utc() - (t.filled_at or t.created_at)).total_seconds())} | Mode: {'REAL' if t.real_enabled else 'PAPER'}"
                )

        # Crucial: open LIMIT orders in Binance's WS/snapshot cache remain
        # visible even without a local Trade object. They are monitored but do
        # not consume max-position capacity until Binance reports a non-zero position.
        for (symbol, direction), orders in sorted(orders_by_pair_direction.items()):
            if (symbol, direction) in represented_directions:
                continue
            for order in orders:
                lines.append(
                    f"⏳ {symbol} • PENDING {direction} (EXCHANGE ORDER)\n"
                    f"Binance: {order['status']} • Order ID: {order['order_id'] or '-'}\n"
                    f"Client ID: {order['client_id'] or '-'}\n"
                    f"LIMIT: {fmt_price(order['price'])}\n"
                    f"Executed: {format_qty(order['executed_qty'])} / {format_qty(order['original_qty'])}"
                    f" • Remaining: {format_qty(order['remaining_qty'])}\n"
                    "Capacity: NOT COUNTED until a non-zero position exists • Mode: REAL"
                )
                represented_directions.add((symbol, direction))

        # Fallback: show Binance positions directly from ACCOUNT_UPDATE/snapshot
        # cache when an exchange position has not yet been paired to a Trade row.
        # This is cache-only and prevents a real position from disappearing from
        # /trade during an order/position event race.
        exchange_position_rows = 0
        for (symbol, position_side), position in sorted(self.exchange_positions.items()):
            if not isinstance(position, dict):
                continue
            raw_amount = position.get("_position_amount_decimal", position.get("positionAmt", "0"))
            try:
                amount = parse_signed_decimal(str(raw_amount or "0"))
            except Exception:
                continue
            if amount == 0:
                continue
            direction = "LONG" if amount > 0 else "SHORT"
            if (symbol, direction) in represented_filled_directions:
                continue
            try:
                entry = Decimal(str(position.get("entryPrice") or position.get("ep") or "0"))
                mark = Decimal(str(position.get("markPrice") or position.get("mp") or "0"))
                upnl = Decimal(str(position.get("unRealizedProfit") or position.get("up") or "0"))
                leverage = int(position.get("leverage") or self.leverage or DEFAULT_LEVERAGE)
            except (InvalidOperation, ValueError, TypeError):
                entry, mark, upnl, leverage = Decimal("0"), Decimal("0"), Decimal("0"), self.leverage
            pnl_pct = None
            if entry > 0 and mark > 0:
                move = mark - entry if direction == "LONG" else entry - mark
                pnl_pct = move / entry * Decimal("100")
            lines.append(
                f"{'🟢' if direction == 'LONG' else '🔴'} {symbol} • {direction} FILLED (EXCHANGE POSITION)\n"
                f"Position side: {position_side}\n"
                f"Entry: {fmt_price(entry if entry > 0 else None)} | Mark: {fmt_price(mark if mark > 0 else None)}\n"
                f"Floating: {fmt_num(pnl_pct, 2)}% | {fmt_num(upnl, 4)} USDT\n"
                f"Qty: {format_qty(abs(amount))} | Lev: {leverage}x\n"
                "Source: ACCOUNT_UPDATE / exchange snapshot • Capacity: COUNTED as active position"
            )
            exchange_position_rows += 1
            represented_filled_directions.add((symbol, direction))

        if not active and not orders_by_pair_direction and exchange_position_rows == 0:
            await self.reply("Tidak ada pending order atau posisi aktif.")
            return
        await self.reply(
            "\n\n".join(lines)
            + "\n\nExit v2.4.0: fixed SL/TP atau inverse H1 EMA9/21 cross; opposite M15 bubble hanya membatalkan pending setup."
        )

    async def _handle_losscut(self, text: str) -> None:
        parts = text.split()
        arg = parts[1].strip().lower().rstrip("%").replace(",", ".") if len(parts) > 1 else ""
        if arg in ("on", "off"):
            self.loss_cut_enabled = arg == "on"
        elif arg:
            try:
                value = Decimal(arg)
            except InvalidOperation:
                value = Decimal("0")
            if not value.is_finite() or not 0 < value < 100:
                await self.reply("Gunakan /losscut on, /losscut off, atau /losscut 8 (persen gerak harga).")
                return
            self.loss_cut_pct, self.loss_cut_enabled = value, True
        if arg:
            await self._save_runtime_settings()
        state = "ON" if self.loss_cut_enabled else "OFF"
        await self.reply(f"LOSS CUT: {state} · -{self.loss_cut_pct}% gerak harga dari entry")

    async def _handle_stop(self, text: str) -> None:
        parts = text.split()
        equity = self._autostop_equity()
        now_text = fmt_num(equity, 4) if equity is not None else "—"
        if len(parts) < 2:
            current = f"{fmt_num(self.stop_balance, 2)} USDT" if self.stop_balance is not None else "OFF"
            await self.reply(f"STOP SALDO: {current} · equity {now_text} USDT\nGunakan /stop 90, /stop 120, atau /stop off.")
            return
        value = parts[1].strip().lstrip("$").replace(",", ".")
        if value.lower() == "off":
            self.stop_balance = None
            await self.reply("STOP SALDO: OFF")
            return
        try:
            target = Decimal(value)
        except InvalidOperation:
            target = Decimal("0")
        if not target.is_finite() or target <= 0:
            await self.reply("Gunakan /stop <saldo dalam $>, contoh /stop 90.")
            return
        if equity is None:
            await self.reply("Equity belum bisa dihitung (harga belum lengkap). Coba lagi sebentar.")
            return
        self.stop_balance, self.stop_above = target, target > equity
        arrow = "naik ke" if self.stop_above else "turun ke"
        await self.reply(f"STOP SALDO aktif: scan berhenti saat equity {arrow} {fmt_num(target, 2)} USDT (sekarang {now_text}).")

    async def _check_stop_balance(self) -> None:
        target = self.stop_balance
        if target is None:
            return
        equity = self._autostop_equity()
        if equity is None or (equity < target if self.stop_above else equity > target):
            return
        self.stop_balance = None
        if self.scan_enabled:
            await self._handle_scan("/scan off")
        await self.reply(
            f"🛑 STOP SALDO tercapai: equity {fmt_num(equity, 4)} USDT (batas {fmt_num(target, 2)}). "
            "Scanner OFF; posisi terbuka tetap dijaga SL/TP."
        )

    def _autostop_source_name(self) -> str:
        """Select the equity account the guard must monitor.

        Existing REAL exposure remains REAL even after `/real off`; PAPER is
        used only when no live REAL entry mode or exchange position is present.
        """
        if self.real_mode:
            return "REAL"
        if any(
            trade.real_enabled and trade.status in {"PENDING", "FILLED"}
            for trade in self.active_trades.values()
        ):
            return "REAL"
        for position in self.exchange_positions.values():
            if not isinstance(position, dict):
                continue
            raw_amount = position.get("_position_amount_decimal", position.get("positionAmt", "0"))
            try:
                if parse_signed_decimal(str(raw_amount or "0")) != 0:
                    return "REAL"
            except (InvalidOperation, ValueError, TypeError):
                # An unreadable non-empty exchange position must not silently
                # switch the guard to PAPER while live risk may still exist.
                if raw_amount not in (None, "", "0", 0):
                    return "REAL"
        return "PAPER"

    def _real_wallet_balance(self) -> Decimal | None:
        cached = self.real.cached_usdt_balance()
        if not cached:
            return None
        try:
            wallet = Decimal(str(cached.get("balance") or "0"))
        except (InvalidOperation, TypeError, ValueError):
            return None
        return wallet if wallet.is_finite() and wallet > 0 else None

    async def _autostop_refresh_wallet(self) -> bool:
        if self._autostop_source_name() != "REAL":
            return False
        try:
            await self.real.get_futures_balance()
        except Exception as exc:
            log.warning("[AUTOSTOP] refresh wallet Binance gagal: %s", exc)
            return False
        wallet = self._real_wallet_balance()
        if wallet is not None and self._real_equity_baseline is not None:
            self._real_equity_baseline = wallet
            self._realized_since_baseline = Decimal("0")
        return wallet is not None

    def _autostop_equity(self) -> Decimal | None:
        """Return current account equity from cached data only; never calls REST.

        REAL equity = cached USDT wallet balance + unrealized PnL recomputed
        from fresh WebSocket prices for every known exchange position. If an
        exposed position cannot be priced, return None so the scanner remains
        held instead of evaluating an incomplete equity snapshot.

        PAPER equity = configured starting balance + closed PAPER PnL + live
        floating PnL for filled PAPER trades.
        """
        source = self._autostop_source_name()
        equity: Decimal
        if source == "REAL":
            # Binance wallet balance (REST + ACCOUNT_UPDATE) already includes realized PnL,
            # fees, funding and transfers; add only floating PnL below. The local ledger
            # (baseline + realized) is a fallback when no wallet snapshot exists yet.
            wallet = self._real_wallet_balance()
            if wallet is not None:
                equity = wallet
            else:
                if self._real_equity_baseline is None or not self._real_equity_baseline.is_finite() or self._real_equity_baseline <= 0:
                    return None
                if not self._realized_since_baseline.is_finite():
                    return None
                equity = self._real_equity_baseline + self._realized_since_baseline
            represented: set[tuple[str, str]] = set()

            for position in self.exchange_positions.values():
                if not isinstance(position, dict):
                    continue
                symbol = normalize_symbol(str(position.get("symbol") or ""))
                raw_amount = position.get("_position_amount_decimal", position.get("positionAmt", "0"))
                try:
                    amount = raw_amount if isinstance(raw_amount, Decimal) else parse_signed_decimal(str(raw_amount or "0"))
                except (InvalidOperation, TypeError, ValueError):
                    return None
                if amount == 0:
                    continue
                try:
                    entry = Decimal(str(position.get("entryPrice") or position.get("ep") or "0"))
                except (InvalidOperation, TypeError, ValueError):
                    return None
                if not symbol or not entry.is_finite() or entry <= 0:
                    return None
                mark = self._current_price(symbol)
                if mark is None or not mark.is_finite() or mark <= 0:
                    return None
                direction = self._exchange_position_direction(position, amount)
                if direction not in {"LONG", "SHORT"}:
                    return None
                signed_amount = abs(amount) if direction == "LONG" else -abs(amount)
                equity += (mark - entry) * signed_amount
                represented.add((symbol, direction))

            # Bridge the short WS ordering window: a fill can enter the trade
            # ledger before ACCOUNT_UPDATE has populated exchange_positions.
            for trade in self.active_trades.values():
                if not trade.real_enabled or trade.status not in {"PENDING", "FILLED"}:
                    continue
                qty = trade.entry_executed_qty or (trade.quantity if trade.status == "FILLED" else None)
                if qty is None or qty <= 0 or (trade.pair, trade.direction) in represented:
                    continue
                entry = trade.fill_price or trade.entry
                mark = self._current_price(trade.pair)
                if entry is None or entry <= 0 or mark is None or mark <= 0:
                    return None
                signed_qty = qty if trade.direction == "LONG" else -qty
                equity += (mark - entry) * signed_qty

        else:
            realized = Decimal("0")
            for row in self.history_records:
                if not isinstance(row, dict):
                    continue
                if row.get("strategy_name") != volumatic.STRATEGY_NAME or bool(row.get("real_enabled")):
                    continue
                try:
                    pnl = Decimal(str(row.get("pnl_usdt") or "0"))
                except (InvalidOperation, TypeError, ValueError):
                    continue
                if pnl.is_finite():
                    realized += pnl
            equity = SIM_START_BALANCE + realized
            for trade in self.active_trades.values():
                if trade.real_enabled or trade.status not in {"PENDING", "FILLED"}:
                    continue
                qty = trade.entry_executed_qty or (trade.quantity if trade.status == "FILLED" else None)
                if qty is None or qty <= 0:
                    continue
                entry = trade.fill_price or trade.entry
                mark = self._current_price(trade.pair)
                if entry is None or entry <= 0 or mark is None or mark <= 0:
                    return None
                signed_qty = qty if trade.direction == "LONG" else -qty
                equity += (mark - entry) * signed_qty

        return equity if equity.is_finite() and equity > 0 else None

    def _autostop_floor(self) -> Decimal | None:
        """Calculate the trailing equity floor from the high-water mark."""
        if self.autostop_percent is None or self._equity_peak is None:
            return None
        if not self.autostop_percent.is_finite() or not self._equity_peak.is_finite():
            return None
        if self.autostop_percent <= 0 or self._equity_peak <= 0:
            return None
        return self._equity_peak * (Decimal("1") - self.autostop_percent / Decimal("100"))

    def _autostop_status_text(self) -> str:
        """Human-readable `/autostop` status with no exchange/network calls."""
        if self.autostop_percent is None:
            state = "OFF"
            source = "—"
        elif self._autostop_triggered:
            state = "TRIGGERED"
            source = self._autostop_source or self._autostop_source_name()
        elif self._autostop_data_hold:
            state = "ARMED · WAITING DATA"
            source = self._autostop_source or self._autostop_source_name()
        else:
            state = f"ARMED · {decimal_to_str(self.autostop_percent)}%"
            source = self._autostop_source or self._autostop_source_name()
        floor = self._autostop_floor()
        scanner = (
            "LOCKED BY AUTOSTOP" if self._autostop_triggered else
            "PAUSED — WAITING EQUITY DATA" if self.autostop_percent is not None and self._autostop_data_hold else
            "ON" if self.scan_enabled else "OFF"
        )
        return (
            "╔══ ACCOUNT DRAWDOWN GUARD ══╗\n"
            f"STATE   : {state}\n"
            f"SOURCE  : {source}\n"
            f"WALLET  : {fmt_num(self._real_wallet_balance(), 4) if self._real_wallet_balance() is not None else '—'} USDT (Binance)\n"
            f"EQUITY  : {fmt_num(self._equity_last, 4) if self._equity_last is not None else '—'} USDT\n"
            f"PEAK    : {fmt_num(self._equity_peak, 4) if self._equity_peak is not None else '—'} USDT\n"
            f"FLOOR   : {fmt_num(floor, 4) if floor is not None else '—'} USDT\n"
            f"SCANNER : {scanner}\n\n"
            "Guard hanya menghentikan entry/scanner baru. Posisi dan order yang sudah ada tidak ditutup otomatis.\n"
            "Perintah: /autostop <persen> | /autostop reset | /autostop off"
        )

    async def _track_mtm_drawdown(self) -> None:
        """Max drawdown dari equity mark-to-market (saldo + PnL closed + floating)."""
        now = time.monotonic()
        if now - self._mtm_last_check < AUTOSTOP_CHECK_SECONDS:
            return
        self._mtm_last_check = now
        equity = self._autostop_equity()
        if equity is None or not equity.is_finite() or equity <= 0:
            return
        source = self._autostop_source_name()
        if self._mtm_source != source or self._mtm_peak is None:
            self._mtm_source = source
            self._mtm_peak = max(equity, SIM_START_BALANCE) if source != "REAL" else equity
            self._mtm_max_dd = Decimal("0")
            self._mtm_dirty = True
        if equity > self._mtm_peak:
            self._mtm_peak = equity
            self._mtm_dirty = True
        dd = self._mtm_peak - equity
        if dd > self._mtm_max_dd:
            self._mtm_max_dd = dd
            self._mtm_dirty = True
        if self._mtm_dirty and now - self._mtm_last_persist >= 60.0:
            self._mtm_last_persist = now
            self._mtm_dirty = False
            await self._save_runtime_settings()

    async def _autostop_check(self, force: bool = False) -> None:
        await self._track_mtm_drawdown()
        if self.autostop_percent is None or self._autostop_triggered:
            return
        now_mono = time.monotonic()
        if not force and now_mono - self._autostop_last_check < AUTOSTOP_CHECK_SECONDS:
            return
        self._autostop_last_check = now_mono
        balance_at = getattr(self.real, "last_balance_at", None)
        if (
            now_mono >= getattr(self, "_autostop_balance_next", 0.0)
            and (balance_at is None or now_mono - balance_at > 300.0)
            and self._autostop_source_name() == "REAL"
        ):
            self._autostop_balance_next = now_mono + 60.0
            await self._autostop_refresh_wallet()
        equity = self._autostop_equity()
        if equity is None or not equity.is_finite() or equity <= 0:
            self._autostop_data_hold = True
            if (self._autostop_notice_state != "WAITING"
                    and now_mono - self._autostop_last_state_notice_at >= 900.0):
                self._autostop_missing_price_notice_at = now_mono
                self._autostop_last_state_notice_at = now_mono
                self._autostop_notice_state = "WAITING"
                source = self._autostop_source_name()
                if source == "REAL" and self.real.cached_usdt_balance() is None:
                    detail = "wallet balance belum tersedia dari REST atau ACCOUNT_UPDATE"
                else:
                    missing = [
                        t.pair for t in self.active_trades.values()
                        if t.status == "FILLED" and t.real_enabled == (source == "REAL")
                        and (self.prices.get(t.pair) is None or not self.prices[t.pair].live)
                    ]
                    detail = "mark price belum fresh: " + ", ".join(missing[:6]) if missing else "snapshot equity belum lengkap"
                log.info("[AUTOSTOP] snapshot WAIT; guard remains ARMED | source=%s | %s", source, detail)
                await self.reply(
                    "╔══ ACCOUNT GUARD / SNAPSHOT ══╗\n"
                    "STATE   : ARMED · WAITING DATA\n"
                    f"SOURCE  : {source}\n"
                    f"DETAIL  : {detail}\n"
                    "ACTION  : tidak mengubah peak/floor dan tidak membuka entry baru dari guard\n"
                    "GUARD   : tetap aktif; evaluasi dilanjutkan otomatis ketika data fresh"
                )
            return

        if self._autostop_data_hold:
            self._autostop_data_hold = False
            self._scan_trigger_now = bool(self.scan_enabled and not self._autostop_triggered)
            was_waiting_notice = self._autostop_notice_state == "WAITING"
            can_notify = now_mono - self._autostop_last_state_notice_at >= 900.0
            self._autostop_notice_state = "RESTORED"
            if was_waiting_notice and can_notify:
                self._autostop_last_state_notice_at = now_mono
                await self.reply(
                    "╔══ ACCOUNT GUARD / DATA RESTORED ══╗\n"
                    "STATE   : ARMED · EQUITY FRESH\n"
                    "ACTION  : pemantauan drawdown aktif kembali\n"
                    f"SCANNER : {'RESUME QUEUED' if self._scan_trigger_now else 'UNCHANGED'}"
                )
            log.info("[AUTOSTOP] equity data fresh; entry scanner hold released.")

        current_source = self._autostop_source_name()
        source_changed = self._autostop_source is not None and self._autostop_source != current_source
        if source_changed and not self._autostop_triggered:
            # PAPER and REAL accounts have different equity bases. Never compare
            # the first REAL snapshot against a previous PAPER high-water mark.
            self._equity_peak = equity
            log.info("[AUTOSTOP] equity source changed %s -> %s; baseline re-established.", self._autostop_source, current_source)
        self._autostop_source = current_source
        self._equity_last = equity
        peak_changed = source_changed or self._equity_peak is None or equity > self._equity_peak
        if peak_changed:
            self._equity_peak = equity
            self._autostop_dirty = True

        floor = self._autostop_floor()
        triggered_now = bool(
            floor is not None and not self._autostop_triggered and equity <= floor
        )
        if triggered_now:
            self._autostop_triggered = True
            self.scan_enabled = False
            self._scan_trigger_now = False
            drawdown = (
                (self._equity_peak - equity) / self._equity_peak * Decimal("100")
                if self._equity_peak and self._equity_peak > 0 else Decimal("0")
            )
            log.critical(
                "[AUTOSTOP] TRIGGERED | equity=%s peak=%s floor=%s dd=%s%%",
                decimal_to_str(equity), decimal_to_str(self._equity_peak),
                decimal_to_str(floor), decimal_to_str(drawdown),
            )
            await self._save_runtime_settings()
            await self._save_real_guard_checkpoint()
            self._autostop_dirty = False
            self._autostop_last_persist = now_mono
            await self._record_event(
                "AUTOSTOP_TRIGGERED", None,
                equity=decimal_to_str(equity), peak_equity=decimal_to_str(self._equity_peak),
                floor_equity=decimal_to_str(floor), drawdown_percent=decimal_to_str(drawdown),
                threshold_percent=decimal_to_str(self.autostop_percent),
            )
            await self.reply(
                "🛑 AUTOSTOP TRIGGERED\n\n"
                f"Drawdown dari peak: {drawdown.quantize(Decimal('0.01'))}% "
                f"(limit {self.autostop_percent}%).\n"
                f"Peak: {fmt_num(self._equity_peak, 4)} USDT\n"
                f"Equity: {fmt_num(equity, 4)} USDT\n"
                f"Floor: {fmt_num(floor, 4)} USDT\n\n"
                "SCANNER dikunci OFF untuk mencegah entry baru. Pending order dan posisi "
                "yang sudah ada TIDAK ditutup otomatis; manajemen reversal/close tetap berjalan.\n\n"
                "Setelah memeriksa akun: /autostop reset, lalu /scan on."
            )
            return

        if self._autostop_dirty and (now_mono - self._autostop_last_persist >= AUTOSTOP_PERSIST_SECONDS):
            self._autostop_last_persist = now_mono
            await self._save_runtime_settings()
            await self._save_real_guard_checkpoint()
            self._autostop_dirty = False

    async def _handle_autostop_command(self, text: str) -> None:
        # Preserve the prior REAL checkpoint when /autostop is used after /try
        # but before /real on; this reads only the guard ledger, not trades/scanner.
        await self._load_real_guard_checkpoint()
        parts = text.split()
        if len(parts) == 1:
            if await self._autostop_refresh_wallet():
                await self._autostop_check(force=True)
            await self.reply(self._autostop_status_text())
            return
        if len(parts) != 2:
            raise ValueError("Gunakan /autostop [persen], /autostop off, atau /autostop reset.")

        arg = parts[1].lower()
        if arg == "off":
            self.autostop_percent = None
            self._autostop_data_hold = False
            self._autostop_triggered = False
            self._equity_peak = None
            self._equity_last = None
            self._autostop_source = None
            self._autostop_dirty = False
            await self._save_runtime_settings()
            await self._save_real_guard_checkpoint()
            await self.reply(
                "🛡 AUTOSTOP OFF. Scanner tidak otomatis dinyalakan kembali; "
                "gunakan /scan on setelah meninjau risiko akun."
            )
            return

        if arg == "reset":
            await self._autostop_refresh_wallet()
            equity = self._autostop_equity()
            self._equity_peak = equity if equity is not None and equity > 0 else None
            self._equity_last = equity if equity is not None and equity > 0 else None
            self._autostop_source = self._autostop_source_name() if equity is not None else None
            self._autostop_data_hold = bool(equity is None or equity <= 0)
            self._autostop_triggered = False
            self._autostop_last_persist = 0.0
            self._autostop_dirty = False
            await self._save_runtime_settings()
            await self._save_real_guard_checkpoint()
            await self.reply(
                "♻ AUTOSTOP RE-ARMED. Peak equity diambil dari snapshot saat ini "
                "(atau akan diinisialisasi saat snapshot valid tersedia). Scanner tetap OFF; "
                "nyalakan kembali secara manual setelah memeriksa akun.\n\n"
                + self._autostop_status_text()
            )
            return

        try:
            value = Decimal(arg.replace(",", "."))
        except (InvalidOperation, ValueError):
            raise ValueError("Gunakan /autostop [persen], /autostop off, atau /autostop reset.")
        if not value.is_finite() or value <= 0 or value >= 100:
            raise ValueError("Persentase autostop harus lebih dari 0 dan kurang dari 100.")

        was_off = self.autostop_percent is None
        self.autostop_percent = value
        if was_off or self._autostop_triggered or self._equity_peak is None:
            await self._autostop_refresh_wallet()
            equity = self._autostop_equity()
            self._equity_peak = equity if equity is not None and equity > 0 else None
            self._equity_last = equity if equity is not None and equity > 0 else None
            self._autostop_source = self._autostop_source_name() if equity is not None else None
            self._autostop_data_hold = bool(self._equity_peak is None)
        self._autostop_triggered = False
        self._autostop_last_persist = 0.0
        self._autostop_dirty = False
        await self._save_runtime_settings()
        await self._save_real_guard_checkpoint()
        await self.reply(
            f"🛡 AUTOSTOP ARMED • {decimal_to_str(value)}% dari peak equity\n\n"
            + self._autostop_status_text()
            + "\n\nAutostop akan menghentikan scanner saat batas tercapai; "
              "posisi/order yang sudah ada tetap dikelola."
        )

    @staticmethod
    def _max_drawdown(values: list[float]) -> float:
        peak = 0.0
        equity = 0.0
        max_dd = 0.0
        for pnl in values:
            equity += pnl
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)
        return max_dd

    @staticmethod
    def _stats_bar(value: float, width: int = 12) -> str:
        try:
            ratio = max(0.0, min(1.0, float(value) / 100.0))
        except (TypeError, ValueError):
            ratio = 0.0
        filled = int(round(ratio * width))
        return "▰" * filled + "▱" * (width - filled)

    @staticmethod
    def _stats_age_text(moment: datetime | None) -> str:
        if moment is None:
            return "N/A"
        try:
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            age = max(0.0, (now_utc() - moment.astimezone(timezone.utc)).total_seconds())
            if age < 60:
                return f"{age:.0f}s"
            if age < 3600:
                return f"{age / 60:.1f}m"
            return f"{age / 3600:.1f}h"
        except Exception:
            return "N/A"

    @staticmethod
    def _stats_decimal(value: Any, default: float = 0.0) -> float:
        try:
            result = float(Decimal(str(value if value not in (None, "") else default)))
            return result if math.isfinite(result) else default
        except (InvalidOperation, ValueError, TypeError, OverflowError):
            return default

    @classmethod
    def _stats_exit_category(cls, row: dict[str, Any]) -> str:
        reason = str(row.get("result_reason") or "").upper()
        if reason == LOSS_CUT_REASON:
            return "LOSSCUT"
        if reason.startswith("EMA_H1_"):
            return "EMA"
        if "TAKE_PROFIT" in reason:
            return "TP"
        if "STOP_LOSS" in reason:
            return "SL"
        if reason.startswith("FORCED_CLOSE_ALT"):
            return "WASPADA"
        if "BUBBLE_EXIT" in reason or reason.startswith("OPPOSITE_BUBBLE"):
            return "BUBBLE"
        if reason in {"MANUAL_CLOSE", "FORCED_CLOSE_MANUAL", "MANUAL_CLOSE_EXCHANGE"}:
            return "MANUAL"
        if reason in cls._AMBIGUOUS_EXIT_REASONS:
            hit = cls._exit_by_levels(
                str(row.get("direction") or "").upper(), row.get("exit_price"),
                row.get("stop_loss"), row.get("take_profit"),
            )
            return "TP" if hit == "TAKE_PROFIT" else "SL" if hit == "STOP_LOSS" else "MANUAL"
        return "LAIN"

    def _build_stats_dashboard(self, *, auto_refresh: bool = True) -> str:
        """Render a live telemetry snapshot using in-memory caches only.

        This method deliberately performs no Binance REST request. Prices come
        from aggTrade WebSocket snapshots; account balance, positions, orders,
        API weight and event history are read from their existing local caches.
        """
        now = now_local()
        now_mono = time.monotonic()
        mode = "REAL" if self.real_mode else "PAPER"
        system_state = "ONLINE" if self._running else "OFFLINE"
        uptime = duration_text(now_mono - self._started_monotonic) if self._started_monotonic else "N/A"

        # Historical performance: include every closed ledger record so older
        # trades remain visible after a strategy revision or process migration.
        closed = [
            row for row in self.history_records
            if isinstance(row, dict) and str(row.get("result") or "").upper() == "CLOSED"
        ]
        realized_values = [self._stats_decimal(row.get("pnl_usdt")) for row in closed]
        wins = [value for value in realized_values if value > 0]
        losses = [value for value in realized_values if value < 0]
        breakeven = len(realized_values) - len(wins) - len(losses)
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        total_realized = sum(realized_values)
        win_rate = (len(wins) / len(realized_values) * 100.0) if realized_values else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (math.inf if gross_profit > 0 else 0.0)
        expectancy = total_realized / len(realized_values) if realized_values else 0.0
        avg_win = gross_profit / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        total_r = sum(self._stats_decimal(row.get("realized_r")) for row in closed)
        chronological = sorted(closed, key=lambda row: str(row.get("closed_at") or ""))
        max_dd = self._max_drawdown([self._stats_decimal(row.get("pnl_usdt")) for row in chronological])
        day_cutoff = now_utc() - timedelta(hours=24)
        closed_24h = []
        for row in closed:
            stamp = parse_iso(row.get("closed_at"))
            if stamp is not None and stamp >= day_cutoff:
                closed_24h.append(row)
        pnl_24h = sum(self._stats_decimal(row.get("pnl_usdt")) for row in closed_24h)
        v4_closed = sum(1 for row in closed if str(row.get("strategy_version") or "") == volumatic.STRATEGY_VERSION)
        exit_stats: dict[str, list[float]] = {key: [0, 0.0] for key in ("TP", "SL", "EMA", "LOSSCUT", "WASPADA", "BUBBLE", "MANUAL", "LAIN")}
        for row in closed:
            bucket = exit_stats[self._stats_exit_category(row)]
            bucket[0] += 1
            bucket[1] += self._stats_decimal(row.get("pnl_usdt"))
        exit_labels = (
            ("TP", "Kena TP", "harga tembus take profit"),
            ("SL", "Kena SL", "harga tembus stop loss"),
            ("EMA", "EMA H1 Cross", "H1 EMA9/21 cross berlawanan posisi, ditutup market"),
            ("LOSSCUT", "Loss Cut", f"floating <= -{self.loss_cut_pct}% dipotong otomatis"),
            ("WASPADA", "Forced waspada", "ATR M1 melonjak, close M5 melawan posisi"),
            ("BUBBLE", "Bubble lawan", "bubble M15 arah lawan memicu exit"),
            ("MANUAL", "Close manual", "/close manual / posisi flat di exchange tanpa TP/SL"),
            ("LAIN", "Lainnya", "alasan lain / format lama (M15 forced exit dll)"),
        )
        exit_lines = []
        for key, label, note in exit_labels:
            if key in ("LOSSCUT", "LAIN") and not exit_stats[key][0]:
                continue
            exit_lines.append(f"{label:<15}{int(exit_stats[key][0]):>4}x  {exit_stats[key][1]:+.4f} USDT")
            if exit_stats[key][0]:
                exit_lines.append(f"  ↳ {note}")

        # Active exposure is projected by symbol+direction to avoid double
        # counting the local trade ledger and its corresponding exchange row.
        slots = self._active_slot_projection()
        pending_trades = [trade for trade in self.active_trades.values() if trade.status == "PENDING"]
        positions_view: list[dict[str, Any]] = []
        floating_total = 0.0
        stale_position_prices = 0
        for (pair, direction), slot in slots.items():
            trade = next((item for item in slot.get("trades", []) if item.status == "FILLED"), None)
            exchange_rows = slot.get("positions", [])
            exchange_row = exchange_rows[0] if exchange_rows else None
            snapshot = self.prices.get(pair)
            price = self._current_price(pair)
            if price is None and isinstance(exchange_row, dict):
                mark = self._stats_decimal(exchange_row.get("markPrice"), 0.0)
                price = Decimal(str(mark)) if mark > 0 else None
            if snapshot is None or not snapshot.live:
                stale_position_prices += 1

            entry = None
            quantity = None
            if trade is not None:
                entry = trade.fill_price or trade.entry
                quantity = trade.quantity
            if isinstance(exchange_row, dict):
                row_entry = self._stats_decimal(exchange_row.get("entryPrice"), 0.0)
                if row_entry > 0:
                    entry = Decimal(str(row_entry))
                row_qty = abs(self._stats_decimal(
                    exchange_row.get("positionAmt", exchange_row.get("pa", "0")), 0.0
                ))
                if row_qty > 0:
                    quantity = Decimal(str(row_qty))

            pnl = None
            if isinstance(exchange_row, dict):
                raw_unrealized = exchange_row.get("unRealizedProfit", exchange_row.get("unrealizedProfit"))
                if raw_unrealized not in (None, ""):
                    pnl = self._stats_decimal(raw_unrealized)
            if pnl is None and price is not None and entry is not None and quantity is not None:
                move = price - entry if direction == "LONG" else entry - price
                pnl = float(move * quantity)
            if pnl is not None:
                floating_total += pnl

            pnl_pct = 0.0
            if price is not None and entry is not None and entry > 0:
                move_pct = (price - entry) / entry * Decimal("100")
                pnl_pct = float(move_pct if direction == "LONG" else -move_pct)
            positions_view.append({
                "pair": pair, "direction": direction, "price": price,
                "pnl": pnl, "pnl_pct": pnl_pct, "trade": trade,
                "stale": snapshot is None or not snapshot.live,
            })
        positions_view.sort(key=lambda item: (item["pnl"] is None, -(item["pnl"] or 0.0)))

        active_count = len(slots)
        pending_count = len(pending_trades)
        live_limits = sum(
            1 for item in self.exchange_open_orders.values()
            if isinstance(item, dict)
            and str(item.get("status") or item.get("X") or "NEW").upper() in {"NEW", "PARTIALLY_FILLED"}
        )
        remaining_slots = max(0, self.max_active_trades - active_count)
        capacity_pct = (active_count / self.max_active_trades * 100.0) if self.max_active_trades else 0.0

        # Balance is intentionally cache-only. /stats must never add REST weight
        # or interrupt the scanner merely to make a dashboard look current.
        balance = self.real.cached_usdt_balance() if hasattr(self.real, "cached_usdt_balance") else None
        balance_age = (
            max(0.0, now_mono - self.real.last_balance_at)
            if getattr(self.real, "last_balance_at", None) is not None else None
        )
        if self.real_mode and balance:
            wallet = self._stats_decimal(balance.get("balance"), 0.0)
            available = self._stats_decimal(balance.get("availableBalance"), 0.0)
            cross_unrealized = self._stats_decimal(balance.get("crossUnPnl"), 0.0)
            balance_line = f"WALLET {wallet:.4f}  FREE {available:.4f}  CROSS uPnL {cross_unrealized:+.4f} USDT"
            balance_freshness = f"cache {balance_age:.0f}s" if balance_age is not None else "cache age N/A"
        elif self.real_mode:
            balance_line = "WALLET N/A  •  menunggu snapshot Futures balance"
            balance_freshness = "no cached snapshot"
        else:
            paper_realized = sum(
                self._stats_decimal(row.get("pnl_usdt"))
                for row in closed
                if not bool(row.get("real_enabled"))
            )
            paper_equity = float(SIM_START_BALANCE) + paper_realized
            mtm_equity = self._autostop_equity()
            if mtm_equity is not None and mtm_equity.is_finite() and mtm_equity > 0:
                balance_line = f"PAPER EQUITY {float(mtm_equity):.4f} USDT (incl. floating)  •  START {float(SIM_START_BALANCE):.2f}"
                balance_freshness = "mark-to-market"
            else:
                balance_line = f"PAPER EQUITY EST. {paper_equity:.4f} USDT  •  START {float(SIM_START_BALANCE):.2f}"
                balance_freshness = "ledger estimate"

        fresh_prices = sum(1 for item in self.prices.values() if item.live)
        market_age = self._stats_age_text(getattr(self.ws, "last_message_at", None))
        user_age = self._stats_age_text(getattr(self.user_ws, "last_message_at", None))
        market_symbols = len(self.ws.symbols()) if hasattr(self.ws, "symbols") else 0
        api_calls = API_STATS.window(60.0)
        api_count_60 = sum(api_calls.values())
        api_weight_60 = API_STATS.window_weight(60.0)
        weight_header = "N/A"
        if API_STATS.used_weight is not None and API_STATS.used_weight_at is not None:
            header_age = max(0.0, now_mono - API_STATS.used_weight_at)
            if header_age <= 60.0:
                weight_header = f"{API_STATS.used_weight}/{BINANCE_IP_WEIGHT_LIMIT}"
            else:
                weight_header = f"STALE {API_STATS.used_weight}"
        cooldown = self._binance_cooldown_remaining()

        scanner_state = self._scanner_state_label()
        universe_count = len(self.symbols)
        cursor = max(0, int(self._scan_resume_cursor))
        if self.scan_enabled and universe_count:
            scan_progress = min(100.0, cursor / universe_count * 100.0)
            scan_line = f"{scanner_state}  [{cursor}/{universe_count}] {self._stats_bar(scan_progress, 10)}"
        else:
            scan_line = scanner_state
        autostop_state = (
            "TRIGGERED" if self._autostop_triggered else
            (f"ARMED {decimal_to_str(self.autostop_percent)}%" if self.autostop_percent is not None else "OFF")
        )
        equity_peak = fmt_num(self._equity_peak, 4) if self._equity_peak is not None else "—"
        equity_floor = fmt_num(self._autostop_floor(), 4) if self._autostop_floor() is not None else "—"
        github_sync = self._github_outbox_summary()
        github_sync_line = (
            f"GITHUB OUTBOX {github_sync['pending']} pending · {github_sync['blocked']} blocked"
            + (f" · {github_sync['pending_bytes']:,} bytes" if github_sync["pending"] else " · synced")
        )
        latest_event = self.history_events[-1] if self.history_events else None
        if isinstance(latest_event, dict):
            last_event_text = str(latest_event.get("event") or "EVENT")
            if latest_event.get("pair"):
                last_event_text += f" · {latest_event.get('pair')}"
            event_time = str(latest_event.get("timestamp_wib") or "")
            if event_time:
                last_event_text += f" · {event_time.rsplit(' ', 2)[-2]} WIB" if " " in event_time else f" · {event_time}"
        else:
            last_event_text = "NO EVENT RECORDED"

        lines = [
            "╔════════ NEW WORLD // LIVE TELEMETRY ════════╗",
            f"◆ CORE {system_state}   ◆ MODE {mode}   ◆ UP {uptime}",
            (f"⏱ {now.strftime('%d-%m-%Y %H:%M:%S WIB')}   REFRESH {int(STATS_REFRESH_SECONDS)}s"
             if auto_refresh else f"⏱ {now.strftime('%d-%m-%Y %H:%M:%S WIB')}   SNAPSHOT"),
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ ACCOUNT / EQUITY ]",
            balance_line,
            f"BALANCE DATA {balance_freshness}   •   AUTOSTOP {autostop_state}",
            f"EQUITY GUARD PEAK {equity_peak}  /  FLOOR {equity_floor} USDT",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ PERFORMANCE / LEDGER ]",
            f"CLOSED {len(closed)}  •  W {len(wins)} / L {len(losses)} / BE {breakeven}  •  V2.4.0 {v4_closed}",
            f"WIN RATE {win_rate:5.1f}% {self._stats_bar(win_rate)}   PF {('∞' if math.isinf(profit_factor) else f'{profit_factor:.2f}' if profit_factor > 0 else '—')}",
            f"REALIZED {total_realized:+.4f} USDT   •   FLOATING {floating_total:+.4f} USDT",
            f"24H PNL {pnl_24h:+.4f} USDT ({len(closed_24h)} closes)   •   EXP {expectancy:+.4f}/trade",
            f"AVG WIN {avg_win:+.4f}   •   AVG LOSS {avg_loss:+.4f}   •   MAX DD closed {max_dd:.4f} USDT",
            (lambda eq: f"MAX DD incl. floating {float(self._mtm_max_dd):.4f}  •  DD SEKARANG "
                        f"{(float(max(self._mtm_peak - eq, Decimal('0'))) if (eq is not None and self._mtm_peak is not None) else 0.0):.4f} USDT")(self._autostop_equity()),
            f"TOTAL R {total_r:+.3f}R",
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ EXIT BREAKDOWN / PNL ]",
            *exit_lines,
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ EXPOSURE / EXECUTION ]",
            f"POSITIONS {active_count}/{self.max_active_trades} {self._stats_bar(capacity_pct, 10)}   FREE SLOTS {remaining_slots}",
            f"PENDING TRACE {pending_count}   •   LIVE ENTRY ORDERS {live_limits}   •   PRICE STALE {stale_position_prices}",
            f"SCANNER {scan_line}",
            f"MODE {'MIRROR' if self.mirror_enabled else 'NORMAL'}  •  H1 EMA EXIT {'ON' if self.h1_exit_enabled else 'OFF'}  •  FORCED WASPADA {'ON' if self.fc_enabled else 'OFF'}",
            (f"LOSS CUT ON -{self.loss_cut_pct}%  •  TERPOTONG {int(exit_stats['LOSSCUT'][0])}x ({exit_stats['LOSSCUT'][1]:+.4f}U)  •  TERBURUK {min((i['pnl_pct'] for i in positions_view), default=0.0):+.2f}%"
             if self.loss_cut_enabled else "LOSS CUT OFF"),
            f"M15 Volumatic LEN{self.trend_length} {'mirror' if self.mirror_enabled else 'normal'} · BTC+ALT H4 EMA9/21 · H1 EMA9/21",
            ("Fixed swapped SL/TP" if self.mirror_enabled else "Fixed SL ST / TP RR-liquidity") + " · inverse H1 EMA9/21 exit (/h1) · opposite bubble cancels pending only",
        ]
        if positions_view:
            lines.append("── LIVE POSITIONS ───────────────────────────")
            for item in positions_view[:6]:
                arrow = "▲" if item["direction"] == "LONG" else "▼"
                pnl = "uPnL N/A" if item["pnl"] is None else f"{item['pnl']:+.4f}U ({item['pnl_pct']:+.2f}%)"
                px = fmt_price(item["price"]) if item["price"] is not None else "PRICE STALE"
                trade = item["trade"]
                trail = ""
                if trade is not None and trade.trailing_last_reason:
                    trail = f"  · {str(trade.trailing_last_reason)[:34]}"
                lines.append(f"{arrow} {item['pair']} {item['direction']}  {pnl}  PX {px}{trail}")
            if len(positions_view) > 6:
                lines.append(f"… +{len(positions_view) - 6} posisi lainnya")
        if pending_trades:
            lines.append("── PENDING RETEST ───────────────────────────")
            for trade in pending_trades[:4]:
                remaining = max(0.0, (trade.expires_at - now_utc()).total_seconds())
                remain_text = duration_text(remaining)
                lines.append(f"◌ {trade.pair} {trade.direction}  TARGET {fmt_price(trade.entry)}  TTL {remain_text}")
            if len(pending_trades) > 4:
                lines.append(f"… +{len(pending_trades) - 4} setup lainnya")
        lines += [
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ NETWORK / ENGINE ]",
            f"MARKET WS {self.ws.status} ({market_age})  •  USER WS {self.user_ws.status} ({user_age})",
            f"PRICES FRESH {fresh_prices}/{len(self.prices)}  •  WS SYMBOLS {market_symbols}  •  BANNED {len(self.banned_symbols)}",
            f"BINANCE API 60s {api_count_60} req  •  WEIGHT {api_weight_60}/{BINANCE_IP_WEIGHT_LIMIT} (header {weight_header})",
            f"RATE LIMIT HITS {API_STATS.limit_hits} lifetime  •  REST COOLDOWN {cooldown:.0f}s",
            f"LAST EVENT {last_event_text[:110]}",
            github_sync_line,
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            "[ CONTROL ] /stats off = freeze  •  /stats refresh = update now",
            "[ DATA ] Harga/uPnL dari cache; balance dari REST snapshot terakhir. PnL ledger dapat berbeda dari fee/funding aktual.",
            "╚══════════════════════════════════════════╝",
        ]
        output = "\n".join(lines)
        # Leave a safety margin beneath Telegram's 4,096-character limit.
        return output[:3900]

    async def _stats_live_refresh_loop(self, chat_id: int, message_id: int) -> None:
        """Edit one Telegram dashboard periodically without sending new messages."""
        try:
            while self._running and self._stats_live_message_id == message_id:
                await asyncio.sleep(STATS_REFRESH_SECONDS)
                if not self._running or self._stats_live_message_id != message_id:
                    break
                editor = self.edit_message_text
                if not callable(editor):
                    break
                dashboard = self._build_stats_dashboard(auto_refresh=True)
                try:
                    await asyncio.to_thread(editor, chat_id, message_id, dashboard)
                    self._stats_last_update_monotonic = time.monotonic()
                except Exception as exc:
                    # A deleted Telegram message cannot be edited; stop the loop
                    # instead of retrying every 15 seconds forever.
                    log.warning("[STATS] live dashboard update stopped: %s", str(exc)[:240])
                    self._stats_live_message_id = None
                    break
        except asyncio.CancelledError:
            raise
        finally:
            if self._stats_live_task is asyncio.current_task():
                self._stats_live_task = None

    async def _stop_live_stats(self, *, freeze_message: bool = True) -> None:
        task = self._stats_live_task
        self._stats_live_task = None
        message_id = self._stats_live_message_id
        self._stats_live_message_id = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if freeze_message and message_id is not None and callable(self.edit_message_text):
            try:
                dashboard = self._build_stats_dashboard(auto_refresh=False)
                await asyncio.to_thread(self.edit_message_text, self._stats_live_chat_id, message_id, dashboard)
            except Exception as exc:
                log.debug("[STATS] could not freeze Telegram dashboard: %s", exc)

    @staticmethod
    def _telegram_message_id(result: Any) -> int | None:
        if isinstance(result, bool):
            return None
        if isinstance(result, int):
            return result
        if isinstance(result, dict):
            value = result.get("message_id")
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None
        return None

    async def show_stats(self, command_text: str = "/stats") -> None:
        parts = str(command_text or "/stats").split()
        action = parts[1].lower() if len(parts) > 1 else "on"
        if len(parts) > 2:
            raise ValueError("Gunakan /stats, /stats on, /stats refresh, /stats once, atau /stats off.")

        if action == "off":
            had_dashboard = self._stats_live_message_id is not None
            await self._stop_live_stats(freeze_message=True)
            await self.reply(
                "◼ LIVE TELEMETRY PAUSED. Dashboard terakhir dibekukan; tidak ada background refresh."
                if had_dashboard else "LIVE TELEMETRY sudah OFF. Gunakan /stats untuk membuka dashboard."
            )
            return

        if action == "once":
            await self.reply(self._build_stats_dashboard(auto_refresh=False))
            return

        if action not in {"on", "refresh"}:
            raise ValueError("Gunakan /stats, /stats on, /stats refresh, /stats once, atau /stats off.")

        editor = self.edit_message_text
        if not callable(editor):
            await self.reply(self._build_stats_dashboard(auto_refresh=False))
            await self.reply("ℹ️ Runner ini belum menyediakan editMessageText; dashboard dikirim sebagai snapshot. Gunakan /stats once untuk snapshot berikutnya.")
            return

        if self._stats_live_message_id is not None and self._stats_live_task is not None and not self._stats_live_task.done():
            dashboard = self._build_stats_dashboard(auto_refresh=True)
            await asyncio.to_thread(editor, self._stats_live_chat_id, self._stats_live_message_id, dashboard)
            self._stats_last_update_monotonic = time.monotonic()
            if action == "on":
                await self.reply(f"◈ LIVE TELEMETRY sudah berjalan. Auto-refresh setiap {int(STATS_REFRESH_SECONDS)} detik. /stats off untuk membekukan.")
            return

        dashboard = self._build_stats_dashboard(auto_refresh=True)
        result = await asyncio.to_thread(self.send_message, self.chat_id, dashboard)
        message_id = self._telegram_message_id(result)
        if message_id is None:
            await self.reply("⚠️ Dashboard terkirim sebagai snapshot, tetapi Telegram adapter tidak mengembalikan message_id sehingga auto-refresh tidak dapat dimulai.")
            return

        self._stats_live_chat_id = self.chat_id
        self._stats_live_message_id = message_id
        self._stats_last_update_monotonic = time.monotonic()
        self._stats_live_task = asyncio.create_task(
            self._stats_live_refresh_loop(self._stats_live_chat_id, message_id),
            name="telegram-live-stats-dashboard",
        )

    async def show_status(self) -> None:
        _slots, pending, filled, live_limits = self._active_slot_counts()
        fresh = sum(x.live for x in self.prices.values())
        await self.reply(
            "VOLUMATIC STATUS\n\n"
            f"Main: {'ONLINE' if self._running else 'OFFLINE'}\n"
            f"Strategy: {volumatic.STRATEGY_NAME} {volumatic.STRATEGY_VERSION}\n"
            f"M15 Volumatic LEN{self.trend_length} {'mirror' if self.mirror_enabled else 'normal'} · BTC+ALT H4 EMA9/21 · H1 EMA9/21\n"
            f"Entry: confirmed M15 bubble; {'arah mirror; SL/TP absolut ditukar' if self.mirror_enabled else 'arah sesuai sinyal; SL ST, TP RR/liquidity'}\nExit: fixed SL/TP{' atau inverse H1 EMA9/21' if self.h1_exit_enabled else ' (H1 exit OFF)'}; opposite bubble hanya membatalkan pending\nScanner: " + ('ON' if self.scan_enabled else ('WAITING' if self.scan_schedule_waiting else 'OFF')) + "\n"
            f"Scan schedule: {', '.join(self.scan_schedule_slots) + ' WIB' if self.scan_schedule_slots else ('ACTIVATED ' + self.scan_schedule_activated_at if self.scan_schedule_activated_at else 'OFF')}\n"
            f"Universe: {len(self.symbols)} | Market WS: {self.ws.status} | User WS: {self.user_ws.status} | Fresh prices: {fresh}\n"
            f"Pending setups (not counted): {pending} | Active positions: {filled}/{self.max_active_trades} | Live LIMITs: {live_limits}\n"
            f"Binance REST cooldown: {self._binance_cooldown_remaining():.0f}s | Deferred commands: {len(self.deferred_commands)}\n"
            f"REAL entry: {'ON' if self.real_mode else 'OFF'} | Margin mode: {'MINIMUM AUTO' if self.min_margin_enabled else 'FIXED'} | Fixed margin: {self.margin_usdt} USDT | Leverage: {self.leverage}x\n"
            f"Fixed margin guard: {'MINIMUM AUTO (not fixed)' if self.min_margin_enabled else '95%–105% of target (REAL sizing)'}\n"
            f"AUTOSTOP: {'TRIGGERED' if self._autostop_triggered else (decimal_to_str(self.autostop_percent) + '%' if self.autostop_percent is not None else 'OFF')} | Peak: {fmt_num(self._equity_peak, 4) if self._equity_peak is not None else '-'} USDT\n"
            f"History: {len(self.history_records)} | Events: {len(self.history_events)} | Session: {self.session_id}"
        )

    async def _handle_ip(self) -> None:
        """Refresh and report the public egress IP used by Binance REST/WS.

        The lookup runs in a worker thread so it cannot block Telegram polling,
        the market WebSocket, or the trading engine event loop. If the proxy
        route changes during lookup, retry once against the new active route.
        Only the IP in the final route snapshot is reported as whitelist-ready.
        """
        def route_signature(snapshot: dict[str, Any]) -> tuple[str, str, str]:
            return (
                str(snapshot.get("mode") or ""),
                str(snapshot.get("route") or ""),
                str(snapshot.get("egress_id") or ""),
            )

        stable = False
        snapshot: dict[str, Any] = PROXY_MANAGER.snapshot()
        for attempt in range(2):
            before = PROXY_MANAGER.snapshot()
            await asyncio.to_thread(
                PROXY_MANAGER.refresh_exit_ip,
                "Telegram /IP" if attempt == 0 else "Telegram /IP after route change",
            )
            snapshot = PROXY_MANAGER.snapshot()
            if route_signature(before) == route_signature(snapshot):
                stable = True
                break
            log.warning(
                "[PROXY] route changed while /IP lookup was running; %s refresh will target current route.",
                "retrying" if attempt == 0 else "final",
            )

        ip = str(snapshot.get("exit_ip") or "").strip()
        mode = str(snapshot.get("mode") or "UNKNOWN").upper()
        route = str(snapshot.get("route") or "UNKNOWN")
        egress_id = str(snapshot.get("egress_id") or "UNKNOWN")
        checked_at = datetime.now(TZ).strftime("%d-%m-%Y %H:%M:%S WIB")

        if not ip:
            if PROXY_MANAGER.enabled:
                PROXY_MANAGER.reject_active_route(
                    "Telegram /IP: public egress IP tidak dapat dideteksi melalui route aktif",
                    ttl_seconds=600.0,
                )
                await self.reply(
                    "⚠️ IP PUBLIK ROUTE INI TIDAK TERDETEKSI\n\n"
                    f"ROUTE     : {mode} · {route}\n"
                    f"CHECKED   : {checked_at}\n\n"
                    "Bot sedang mengarantina route ini dan mencari proxy pengganti. "
                    "Tidak ada request private Binance/API-key yang dikirim. "
                    "Tunggu satu pesan ketika IP publik yang valid sudah ditemukan."
                )
            else:
                await self.reply(
                    "⚠️ BINANCE OUTBOUND IP BELUM TERDETEKSI\n\n"
                    f"ROUTE     : {mode} · {route}\n"
                    f"EGRESS ID : {egress_id}\n"
                    f"CHECKED   : {checked_at} WIB\n\n"
                    "Failover otomatis nonaktif; route tidak bisa diganti oleh bot. Tidak ada request private yang dikirim."
                )
            return

        route_note = (
            "Proxy endpoint tidak berubah selama lookup. Catatan: IP ini hanya satu sampel outbound; belum membuktikan semua koneksi berikutnya keluar dari IP yang sama."
            if stable else
            "Proxy endpoint berubah saat lookup; IP di bawah berasal dari snapshot route aktif terakhir. IP request private harus dibandingkan dengan IP yang dilaporkan Binance saat autentikasi."
        )
        await self.reply(
            "╔══ BINANCE / OUTBOUND IP ══╗\n"
            f"WHITELIST IP : {ip}\n"
            f"ROUTE        : {mode} · {route}\n"
            f"EGRESS ID    : {egress_id}\n"
            f"CHECKED      : {checked_at}\n"
            "──────────────────────────────\n"
            f"{route_note}\n"
            "Gunakan WHITELIST IP di atas pada Binance API Management.\n"
            "Catatan: jika proxy failover/pindah route, jalankan /IP lagi karena IP whitelist dapat berubah."
        )
        log.info(
            "[COMMAND] /IP completed | ip=%s | mode=%s | route=%s | egress_id=%s | stable=%s",
            ip, mode, route, egress_id, stable,
        )

    async def show_help(self) -> None:
        await self.reply(
            "COMMAND VOLUMATIC v2.4.0 MIRROR\n\n"
            "/scan on|off|status - aktifkan/nonaktifkan/cek scanner\n"
            "/scan schedule - jadwal scanner WIB; pilih dengan /scan schedule 1,3,6\n"
            "/timeframe - lihat timeframe dan parameter strategi yang dikunci\n"
            "/RR - lihat RR tetap (3R base, 4R liquidity extension)\n"
            "/len [angka] - LEN Volumatic M15\n"
            "/atr [angka] - ATR Supertrend M15\n"
            "/factor [angka] - Factor Supertrend M15\n"
            "/max [angka] - batas posisi aktif Binance/PAPER\n"
            "/trade - lihat pending trace, posisi, TP/SL tetap, dan status H1 EMA exit\n"
            "/banned [PAIR ...] - tambah ban permanen; tanpa argumen tampilkan daftar\n"
            "/unbanned PAIR ... - hapus ban permanen\n"
            "/stats - buka live dashboard robotik (auto-refresh 15 detik)\n"
            "/stats off - bekukan dashboard | /stats once - snapshot\n"
            "/sync - retry antrean persistence GitHub | /sync status - kondisi antrean\n"
            "/setup - simpan snapshot trade aktif ke local outbox lalu GitHub\n"
            "/open - pulihkan snapshot secara manual\n"
            "/del PAIR|all - batalkan pending trace/order\n"
            "/close PAIR|all - tutup posisi atau batalkan pending\n"
            "/mirror [on|off] - mode mirror (arah dibalik, SL/TP ditukar) atau normal; default mirror\n"
            "/h1 [on|off] - H1 EMA9/21 cross forced close (exit saja, filter entry tetap)\n"
            "/forced [on|off] - Forced Close per koin (ATR M1 ≥2.5x → waspada → close M5 ≥0.8% melawan posisi)\n"
            "/remove TRADE_ID|PAIR - hapus record statistik (audit tetap)\n"
            "/real on|off - aktif/nonaktifkan entry baru REAL\n"
            "/autostop [persen|off|reset] - hentikan scanner saat equity turun dari peak\n"
            "/stop [saldo$|off] - hentikan scanner saat equity mencapai nilai tersebut\n"
            "/losscut [on|off|persen] - saklar dan nilai loss cut (default 10)\n"
            "/margin [USDT] - margin target entry baru (dipakai saat /min off)\n"
            "/min on|off - gunakan margin minimum valid Binance atau margin tetap\n"
            "/leverage [angka] - leverage entry baru\n"
            "/balance - saldo Futures atau estimasi PAPER\n"
            "/api - statistik bobot/request Binance\n"
            "/IP - refresh dan lihat IP keluar aktif untuk whitelist Binance\n"
            "/catatan [teks] - tambah atau lihat catatan\n"
            "/resetstats - arsipkan lalu reset statistik trade\n"
            "/reset CONFIRM - reset history/event/catatan (tanpa mengubah posisi)\n"
            "/status - status sistem\n/help - bantuan\n\n"
            f"CONFIG: M15 Volumatic LEN{self.trend_length} · BTC+ALT H4 EMA9/21 · H1 EMA9/21 entry gate.\n"
            f"M15 Supertrend ATR{self.supertrend_atr_length} Factor{self.supertrend_factor:g}: original TP 3R–4R liquidity extension; after mirror, direction and absolute SL/TP swap.\n"
            "Exit only fixed SL/TP or inverse H1 EMA9/21 cross. No ST trailing and no M15 opposite-bubble force close; opposite M15 bubble cancels pending setup only.\n"
            "Forced Close mode waspada (ATR M1 → close M5 0.8%) tetap aktif lewat /forced.\n"
            "/stats menampilkan rincian exit: TP, SL, forced waspada, bubble lawan, close manual."
        )

    async def _dispatch_command(self, text: str) -> None:
        """Execute a command. Shared by Telegram updates and deferred recovery."""
        text = str(text or "").strip()
        if not text:
            return
        command = text.split(maxsplit=1)[0].split("@", 1)[0].lower()
        if command in {"/try", "/end", "/ganti", "/healthz"}:
            return
        if command == "/timeframe": await self._handle_timeframe(text)
        elif command == "/scan": await self._handle_scan(text)
        elif command == "/rr": await self._handle_rr(text)
        elif command == "/len": await self._handle_len(text)
        elif command == "/atr": await self._handle_atr(text)
        elif command == "/factor": await self._handle_factor(text)
        elif command == "/max": await self._handle_max(text)
        elif command == "/margin": await self._handle_margin(text)
        elif command == "/min": await self._handle_min(text)
        elif command == "/leverage": await self._handle_leverage(text)
        elif command == "/real":
            arg = text.split(maxsplit=1)[1].strip().lower() if len(text.split(maxsplit=1)) > 1 else ""
            if arg == "off":
                await self._cancel_queued_real_on()
            await self._set_real(text)
        elif command == "/autostop": await self._handle_autostop_command(text)
        elif command == "/stop": await self._handle_stop(text)
        elif command == "/losscut": await self._handle_losscut(text)
        elif command == "/trade": await self.show_trades()
        elif command in {"/banned", "/ban"}: await self._handle_banned(text)
        elif command in {"/unbanned", "/unban"}: await self._handle_unbanned(text)
        elif command == "/stats": await self.show_stats(text)
        elif command == "/sync": await self._handle_github_sync(text)
        elif command == "/status": await self.show_status()
        elif command in {"/help", "/start"}: await self.show_help()
        elif command == "/setup": await self.save_setups()
        elif command == "/open": await self.open_setups()
        elif command == "/del": await self._handle_del(text)
        elif command == "/close": await self._handle_close(text)
        elif command == "/forced": await self._handle_forced(text)
        elif command == "/h1": await self._handle_h1(text)
        elif command == "/mirror": await self._handle_mirror(text)
        elif command == "/remove": await self._handle_remove(text)
        elif command == "/resetstats": await self._handle_resetstats()
        elif command == "/reset": await self._handle_reset(text)
        elif command == "/balance": await self._show_balance()
        elif command == "/api": await self.reply(await self._api_report())
        elif command == "/ip": await self._handle_ip()
        elif command == "/catatan":
            arg = text[len(text.split(maxsplit=1)[0]):].strip() if len(text.split(maxsplit=1)) > 1 else ""
            if arg: await self.add_note(arg)
            else: await self.show_notes()
        else:
            await self.reply("Command tidak dikenal. Gunakan /help.")

    async def handle_update(self, update: dict[str, Any], context: dict[str, Any]) -> None:
        message = update.get("message") or update.get("edited_message") or {}
        user_id = int((message.get("from") or {}).get("id") or 0)
        if user_id and user_id != ALLOWED_USER_ID:
            return
        text = str(message.get("text") or "").strip()
        if not text:
            return
        command = text.split(maxsplit=1)[0].split("@", 1)[0].lower()
        try:
            await self._dispatch_command(text)
        except BinanceRateLimitError as exc:
            if self._deferred_command_allowed(text):
                await self._enqueue_deferred_command(text, str(exc))
                await self.reply(
                    f"⏳ {command} diterima dan masuk antrean. Binance REST sedang cooldown "
                    f"({self._binance_cooldown_remaining():.0f}s). Perintah akan dijalankan otomatis setelah API pulih.\n"
                    "Order LIMIT REAL yang sudah berada di Binance tidak dibatalkan hanya karena cooldown; fill tetap dipantau melalui User Data WebSocket bila stream tersambung."
                )
                return
            log.info("[COMMAND] %s ditahan rate governor; tidak hilang dan dapat dicoba ulang setelah cooldown | %s", command, exc)
            await self.reply(
                f"⏳ {command} belum dijalankan karena Binance REST cooldown "
                f"({self._binance_cooldown_remaining():.0f}s). Perintah ini bersifat lokal/read-only dan dapat diulang setelah API pulih."
            )
        except BinanceAPIError as exc:
            if exc.code == -2015:
                already_blocked = self._real_ip_permission_blocked_for_current_route()
                await self._mark_real_ip_permission_blocked(exc)
                if already_blocked:
                    await self.reply(
                        f"❌ {command} masih ditolak Binance (-2015) pada route ini. "
                        "Periksa whitelist EXIT IP dan izin Futures API; pengecekan otomatis tetap ditahan."
                    )
                return
            log.exception("Command %s gagal: %s", command, exc)
            await self.reply(f"❌ {command} gagal: {str(exc)[:1500]}")
        except Exception as exc:
            log.exception("Command %s gagal: %s", command, exc)
            await self.reply(f"❌ {command} gagal: {str(exc)[:1500]}")


# ---------------------------------------------------------------------------
# Engine lifecycle + standalone local Telegram long-polling runner
# ---------------------------------------------------------------------------
_ENGINE: TradingEngine | None = None


async def on_start(context: dict[str, Any]):
    global _ENGINE
    if _ENGINE is not None:
        await _ENGINE.stop()
        _ENGINE = None
    engine = TradingEngine(context)
    _ENGINE = engine
    try:
        await engine.start()
    except Exception:
        try: await engine.stop()
        except Exception: log.exception("Cleanup gagal setelah startup.")
        _ENGINE = None
        raise
    return True


async def handle_update(update: dict[str, Any], context: dict[str, Any]):
    if _ENGINE is not None:
        await _ENGINE.handle_update(update, context)


async def on_stop(context: dict[str, Any]):
    global _ENGINE
    engine = _ENGINE
    if engine is None:
        return
    try: await engine.stop()
    finally: _ENGINE = None


class TelegramBotAPIError(RuntimeError):
    """Telegram Bot API response error with retry metadata when available."""

    def __init__(self, message: str, *, status_code: int = 0, retry_after: float | None = None):
        super().__init__(message)
        self.status_code = int(status_code or 0)
        self.retry_after = retry_after


class LocalTelegramBot:
    """Small synchronous Telegram Bot API adapter used by the local runner.

    TradingEngine expects a synchronous ``send_message(chat_id, text)`` callback;
    its ``reply`` method already dispatches that callback through asyncio.to_thread.
    Polling is also dispatched through asyncio.to_thread so long polling never
    blocks the trading engine's event loop.
    """

    def __init__(self, token: str, offset_path: Path) -> None:
        self.token = str(token or "").strip()
        if not self.token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN belum diset di .env.")
        self.api_root = f"https://api.telegram.org/bot{self.token}"
        self.offset_path = Path(offset_path)
        self.offset_path.parent.mkdir(parents=True, exist_ok=True)
        self.connect_timeout = 10.0
        self.request_timeout = 40.0

    def _url(self, method: str) -> str:
        return f"{self.api_root}/{method}"

    @staticmethod
    def _result_or_raise(response: requests.Response, method: str) -> Any:
        try:
            body = response.json()
        except ValueError as exc:
            raise TelegramBotAPIError(
                f"Telegram {method}: respons bukan JSON (HTTP {response.status_code}).",
                status_code=response.status_code,
            ) from exc

        if response.status_code >= 400 or not isinstance(body, dict) or not body.get("ok"):
            description = str(body.get("description") or response.text or "Unknown Telegram API error") if isinstance(body, dict) else str(response.text)
            parameters = body.get("parameters") if isinstance(body, dict) else None
            retry_after = None
            if isinstance(parameters, dict):
                try:
                    retry_after = float(parameters.get("retry_after"))
                except (TypeError, ValueError):
                    retry_after = None
            raise TelegramBotAPIError(
                f"Telegram {method} gagal (HTTP {response.status_code}): {description[:700]}",
                status_code=response.status_code,
                retry_after=retry_after,
            )
        return body.get("result")

    def get_me(self) -> dict[str, Any]:
        response = requests.get(
            self._url("getMe"),
            timeout=(self.connect_timeout, self.request_timeout),
        )
        result = self._result_or_raise(response, "getMe")
        if not isinstance(result, dict):
            raise TelegramBotAPIError("Telegram getMe mengembalikan data bot yang tidak valid.")
        return result

    def delete_webhook(self) -> None:
        # getUpdates is unavailable while a webhook is configured. Pending updates
        # are deliberately preserved; no old Telegram messages are discarded.
        response = requests.post(
            self._url("deleteWebhook"),
            json={"drop_pending_updates": False},
            timeout=(self.connect_timeout, self.request_timeout),
        )
        self._result_or_raise(response, "deleteWebhook")

    def get_updates(self, offset: int | None, poll_timeout: int) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "timeout": int(poll_timeout),
            "limit": 100,
            "allowed_updates": json.dumps(["message", "edited_message"]),
        }
        if offset is not None:
            params["offset"] = int(offset)
        response = requests.get(
            self._url("getUpdates"),
            params=params,
            timeout=(self.connect_timeout, max(self.request_timeout, float(poll_timeout) + 15.0)),
        )
        result = self._result_or_raise(response, "getUpdates")
        if not isinstance(result, list):
            raise TelegramBotAPIError("Telegram getUpdates mengembalikan daftar update yang tidak valid.")
        return [item for item in result if isinstance(item, dict)]

    @staticmethod
    def _split_message(message: str, limit: int = 4000) -> list[str]:
        text = str(message or "")
        if not text:
            return []
        chunks: list[str] = []
        while len(text) > limit:
            split_at = text.rfind("\n", 0, limit + 1)
            if split_at < limit // 2:
                split_at = limit
            chunks.append(text[:split_at])
            text = text[split_at:].lstrip("\n")
        if text:
            chunks.append(text)
        return chunks

    def send_message(self, chat_id: int, message: str) -> int | None:
        # Telegram text messages are limited to 4,096 characters. Keep a margin
        # below that limit and return the final message ID for live dashboards.
        last_message_id: int | None = None
        for chunk in self._split_message(str(message)):
            response = requests.post(
                self._url("sendMessage"),
                json={"chat_id": int(chat_id), "text": chunk},
                timeout=(self.connect_timeout, self.request_timeout),
            )
            result = self._result_or_raise(response, "sendMessage")
            if isinstance(result, dict) and result.get("message_id") is not None:
                try:
                    last_message_id = int(result["message_id"])
                except (TypeError, ValueError):
                    last_message_id = None
        return last_message_id

    def edit_message_text(self, chat_id: int, message_id: int, message: str) -> bool:
        """Edit an existing Telegram message; used by the /stats live dashboard."""
        response = requests.post(
            self._url("editMessageText"),
            json={
                "chat_id": int(chat_id),
                "message_id": int(message_id),
                "text": str(message)[:4000],
            },
            timeout=(self.connect_timeout, self.request_timeout),
        )
        try:
            self._result_or_raise(response, "editMessageText")
            return True
        except TelegramBotAPIError as exc:
            if "message is not modified" in str(exc).lower():
                return False
            raise

    def load_offset(self) -> int | None:
        try:
            raw = self.offset_path.read_text(encoding="utf-8").strip()
            return int(raw) if raw else None
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            log.warning("[TELEGRAM] Offset lokal tidak terbaca; polling dimulai dari update yang masih tertunda.", exc_info=True)
            return None

    def save_offset(self, offset: int) -> None:
        temporary = self.offset_path.with_suffix(self.offset_path.suffix + ".tmp")
        try:
            temporary.write_text(str(int(offset)), encoding="utf-8")
            temporary.replace(self.offset_path)
        except OSError:
            log.warning("[TELEGRAM] Offset lokal gagal disimpan; update mungkin diproses ulang setelah restart.", exc_info=True)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


async def _wait_for_local_stop(stop_event: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=max(0.1, float(seconds)))
    except asyncio.TimeoutError:
        pass


async def _local_telegram_polling_loop(
    telegram: LocalTelegramBot,
    context: dict[str, Any],
    stop_event: asyncio.Event,
) -> None:
    """Receive private messages from the configured Telegram user only."""
    offset = telegram.load_offset()
    poll_timeout = max(5, min(50, int(os.getenv("TELEGRAM_POLL_TIMEOUT_SECONDS", "25") or "25")))
    backoff = 2.0
    log.info("[TELEGRAM] Long polling aktif; hanya private chat ALLOWED_USER_ID yang diproses.")

    while not stop_event.is_set():
        try:
            updates = await asyncio.to_thread(telegram.get_updates, offset, poll_timeout)
            backoff = 2.0
        except TelegramBotAPIError as exc:
            if exc.status_code == 401:
                raise RuntimeError("TELEGRAM_BOT_TOKEN ditolak Telegram (HTTP 401). Periksa token di .env.") from exc
            delay = max(1.0, exc.retry_after or backoff)
            log.warning("[TELEGRAM] Polling API gagal; mencoba lagi dalam %.1fs: %s", delay, exc)
            await _wait_for_local_stop(stop_event, delay)
            backoff = min(30.0, max(backoff * 2.0, delay))
            continue
        except requests.RequestException as exc:
            log.warning("[TELEGRAM] Koneksi polling gagal; mencoba lagi dalam %.1fs: %s", backoff, exc)
            await _wait_for_local_stop(stop_event, backoff)
            backoff = min(30.0, backoff * 2.0)
            continue

        for update in updates:
            if stop_event.is_set():
                break
            try:
                update_id = int(update.get("update_id"))
            except (TypeError, ValueError):
                log.warning("[TELEGRAM] Mengabaikan update tanpa update_id yang valid.")
                continue

            message = update.get("message") or update.get("edited_message") or {}
            sender = message.get("from") or {}
            chat = message.get("chat") or {}
            try:
                sender_id = int(sender.get("id") or 0)
                chat_id = int(chat.get("id") or 0)
            except (TypeError, ValueError):
                sender_id, chat_id = 0, 0

            # ALLOWED_USER_ID is the Telegram user ID. Restricting the local
            # adapter to that user's private chat also keeps reply routing exact.
            if sender_id == ALLOWED_USER_ID and chat_id == ALLOWED_USER_ID:
                try:
                    await handle_update(update, context)
                except Exception:
                    log.exception("[TELEGRAM] Gagal meneruskan update %s ke trading engine.", update_id)

            # Acknowledge every valid update (including unauthorized messages) so
            # one unrelated update cannot permanently block the polling queue.
            offset = max(offset or 0, update_id + 1)
            telegram.save_offset(offset)


async def _run_local_telegram() -> None:
    """Run the same TradingEngine directly with Telegram long polling on a PC."""
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN belum diset. Tambahkan ke file .env.")

    telegram = LocalTelegramBot(
        TELEGRAM_BOT_TOKEN,
        BASE_DIR / "data" / "telegram_update_offset.txt",
    )
    context: dict[str, Any] = {
        "chat_id": ALLOWED_USER_ID,
        "user_id": ALLOWED_USER_ID,
        "send_message": telegram.send_message,
        "edit_message_text": telegram.edit_message_text,
    }
    stop_event = asyncio.Event()
    engine_started = False

    try:
        bot_info = await asyncio.to_thread(telegram.get_me)
        await asyncio.to_thread(telegram.delete_webhook)
        bot_username = bot_info.get("username")
        bot_name = f"@{bot_username}" if bot_username else str(bot_info.get("first_name") or "Telegram bot")
        log.info("[TELEGRAM] Terhubung sebagai %s.", bot_name)

        await on_start(context)
        engine_started = True
        await _local_telegram_polling_loop(telegram, context, stop_event)
    finally:
        stop_event.set()
        if engine_started:
            await on_stop(context)
        log.info("[LOCAL] Proses bot dihentikan.")


if __name__ == "__main__":
    try:
        asyncio.run(_run_local_telegram())
    except KeyboardInterrupt:
        print("\n[STOP] Bot dihentikan oleh pengguna.")
