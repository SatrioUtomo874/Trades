#!/usr/bin/env python3
"""VOLUMATIC TREND v4.0.0.

H4 trend filter: strict three-price order: LONG EMA100 < ST10x3 < Close;
SHORT Close < ST10x3 < EMA100. Any other order is consolidation.
M15 entry gate: LONG needs last closed close and entry price (bubble close) > EMA100; SHORT needs both < EMA100.
M15 signal: Pine-compatible Volumatic visual marker (LEN default 9) (plotshape offset=-1).
Entry target: close of the candle carrying that visual marker; a live retest
triggers MARKET execution within a four-candle M15 lifetime.
Protection: initial M15 SuperTrend ATR14 Factor2.5, fixed 2R TP, and a
one-way trailing stop updated after each confirmed M15 close.

Original indicator attribution/license notice: © ChartPrime, MPL-2.0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

STRATEGY_NAME = "VOLUMATIC_TREND"
STRATEGY_VERSION = "4.0.0"
DEFAULT_TREND_LENGTH = 9  # Pine default is 40; bot default 9, runtime override via /len
TREND_LENGTH = DEFAULT_TREND_LENGTH
MIN_TREND_LENGTH = 1
MAX_TREND_LENGTH = (2 ** 63) - 1
ATR_LENGTH = 200
REFERENCE_BUFFER_ATR = 0.30
SUPPORTED_EMA_FILTERS = ()  # kept for backward compatibility; all positive periods are accepted
MIN_EMA_FILTER_LENGTH = 1
MAX_EMA_FILTER_LENGTH = (2 ** 63) - 1
DEFAULT_EMA_FILTER_LENGTH = None
TIMEFRAME_MS = {"M15": 900_000, "H4": 14_400_000, "D1": 86_400_000}
TIMEFRAME_INTERVALS = {"M15": "15m", "H4": "4h", "D1": "1d"}
SUPPORTED_TIMEFRAMES = ("M15",)
EMA_TIMEFRAME = "H4"
SIGNAL_TIMEFRAME = "M15"
SUPERTREND_ATR_LENGTH = 14
SUPERTREND_FACTOR = 2.5
H4_SUPERTREND_ATR_LENGTH = 10
H4_SUPERTREND_FACTOR = 3.0
H4_EMA_LENGTH = 100
H1_EMA_FAST = 9  # H1 alt entry gate + forced close: LONG EMA9 > EMA21, SHORT EMA9 < EMA21
H1_EMA_SLOW = 21
ENTRY_EMA_LENGTH = 100  # M15 entry gate: LONG close > EMA100, SHORT close < EMA100
ENTRY_RR = 2.0
SIGNAL_TRACE_CANDLES = 4
MIN_SUPERTREND_ATR_LENGTH = 1
# Binance Futures returns at most 1,500 klines per request; reserve 20 bars
# beyond the configured ATR window for adjacent indicator calculations.
MAX_SUPERTREND_ATR_LENGTH = 1480
MAX_SUPERTREND_FACTOR = 1000.0
RR_TARGET = 3.0  # legacy alias for the default RR_MIN
RR_MIN = 3.0
RR_MAX = 5.0
MAX_RR_VALUE = 1000.0
H4_H1_EMA_FAST = 9
H4_H1_EMA_SLOW = 21
M15_DISTANCE_EMA_FAST = 50
M15_DISTANCE_EMA_SLOW = 100
M15_DISTANCE_THRESHOLD_PCT = 0.075
LIQ_K = 0.05
LIQ_LENGTH = 1
LIQ_ATR_LEN = 200
LIQ_ATR_MULT = 2.0
LIQ_VOL_CUTOFF = 0.1
LIQUIDITY_TIMEFRAME_MS = {"M5": 300_000, "M15": 900_000, "H1": 3_600_000, "H4": 14_400_000}
LIQUIDITY_TIMEFRAMES = ("M15",)  # baseline TP pool source; legacy MTF helpers remain unused


def normalize_rr_value(value: Any, field_name: str = "RR") -> float:
    """Validate a configurable positive RR multiple; decimal commas are accepted."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} harus berupa angka positif.")
    raw = str(value).strip().replace(",", ".")
    try:
        selected = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} harus berupa angka positif.") from exc
    if not np.isfinite(selected) or selected <= 0 or selected > MAX_RR_VALUE:
        raise ValueError(f"{field_name} harus lebih besar dari 0 dan maksimal {MAX_RR_VALUE:g}.")
    return selected


def normalize_rr_range(rr_min: Any, rr_max: Any) -> tuple[float, float]:
    """Validate the base/floor RR and maximum liquidity-extension RR."""
    low = normalize_rr_value(rr_min, "RR_MIN")
    high = normalize_rr_value(rr_max, "RR_MAX")
    if high < low:
        raise ValueError(f"RR_MAX ({high:g}) tidak boleh lebih kecil dari RR_MIN ({low:g}).")
    return low, high


def normalize_supertrend_atr_length(value: Any) -> int:
    """Validate the configurable M15 Supertrend ATR period."""
    if isinstance(value, bool):
        raise ValueError("SuperTrend ATR Length harus berupa bilangan bulat positif.")
    raw = str(value).strip()
    try:
        length = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("SuperTrend ATR Length harus berupa bilangan bulat positif.") from exc
    if raw not in {str(length), f"+{length}"}:
        raise ValueError("SuperTrend ATR Length harus berupa bilangan bulat positif.")
    if not MIN_SUPERTREND_ATR_LENGTH <= length <= MAX_SUPERTREND_ATR_LENGTH:
        raise ValueError(
            f"SuperTrend ATR Length harus antara {MIN_SUPERTREND_ATR_LENGTH} "
            f"dan {MAX_SUPERTREND_ATR_LENGTH} (batas history Binance 1.500 candle)."
        )
    return length


def normalize_supertrend_factor(value: Any) -> float:
    """Validate a finite positive Supertrend multiplier, including decimal commas."""
    if isinstance(value, bool):
        raise ValueError("SuperTrend Factor harus berupa angka positif.")
    raw = str(value).strip().replace(",", ".")
    try:
        factor = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("SuperTrend Factor harus berupa angka positif.") from exc
    if not np.isfinite(factor) or factor <= 0 or factor > MAX_SUPERTREND_FACTOR:
        raise ValueError(f"SuperTrend Factor harus lebih besar dari 0 dan maksimal {MAX_SUPERTREND_FACTOR:g}.")
    return factor


@dataclass(frozen=True, slots=True)
class VolumaticSignal:
    symbol: str
    timeframe: str
    signal: str                 # BLUE or RED
    direction: str              # LONG or SHORT
    signal_index: int
    signal_open_time_ms: int
    signal_close_time_ms: int
    bubble_visual_time_ms: int
    bubble_price: float         # EMA1[t-1], matching Pine diamond location; NOT the entry price
    signal_atr: float           # ATR[t-1]
    close_price: float          # exact LIMIT target: close of the confirmed signal candle
    reference_sl: float         # reference only; NEVER a live stop order
    ema1: float
    ema2: float
    trend: str
    trend_length: int
    ema_filter_length: int | tuple[int, int] | None
    ema_filter_value: float | None
    ema_filter_slow_value: float | None
    ema_filter_passed: bool
    ema_filter_ready: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": STRATEGY_NAME,
            "strategy_version": STRATEGY_VERSION,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "signal": self.signal,
            "direction": self.direction,
            "signal_index": self.signal_index,
            "signal_open_time_ms": self.signal_open_time_ms,
            "signal_close_time_ms": self.signal_close_time_ms,
            "bubble_visual_time_ms": self.bubble_visual_time_ms,
            "bubble_price": self.bubble_price,
            "signal_atr": self.signal_atr,
            "close_price": self.close_price,
            "signal_close_price": self.close_price,
            "limit_price": self.close_price,
            "reference_sl": self.reference_sl,
            "ema1": self.ema1,
            "ema2": self.ema2,
            "trend": self.trend,
            "trend_length": self.trend_length,
            "ema_filter_length": list(self.ema_filter_length) if isinstance(self.ema_filter_length, tuple) else self.ema_filter_length,
            "ema_filter_mode": "DUAL" if isinstance(self.ema_filter_length, tuple) else ("SINGLE" if self.ema_filter_length is not None else "OFF"),
            "ema_filter_value": self.ema_filter_value,
            "ema_filter_slow_value": self.ema_filter_slow_value,
            "ema_filter_passed": self.ema_filter_passed,
            "ema_filter_ready": self.ema_filter_ready,
        }


def _extract_columns(candles: Any) -> tuple[np.ndarray, ...]:
    """Accept Binance structured arrays, dict-of-arrays, or sequence rows.

    BinanceREST's compact dtype fields are t/o/h/l/c/v/qv. Standard names
    timestamp/open/high/low/close/volume are accepted as well.
    """
    if isinstance(candles, Mapping):
        def pick(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in candles:
                    return candles[name]
            return default
        t = pick("t", "timestamp", "open_time")
        o = pick("o", "open")
        h = pick("h", "high")
        l = pick("l", "low")
        c = pick("c", "close")
        v = pick("v", "volume", default=np.zeros(len(c) if c is not None else 0))
    else:
        arr = np.asarray(candles)
        if arr.dtype.names:
            names = set(arr.dtype.names)
            def field(*choices: str, default: Any = None) -> Any:
                for name in choices:
                    if name in names:
                        return arr[name]
                return default
            t = field("t", "timestamp", "open_time")
            o = field("o", "open")
            h = field("h", "high")
            l = field("l", "low")
            c = field("c", "close")
            v = field("v", "volume", default=np.zeros(len(arr)))
        else:
            if arr.ndim != 2 or arr.shape[1] < 5:
                raise ValueError("Candles harus berupa structured array, dict, atau array Nx5+.")
            # Conventional layout: timestamp, open, high, low, close, volume (optional).
            t, o, h, l, c = (arr[:, i] for i in range(5))
            v = arr[:, 5] if arr.shape[1] > 5 else np.zeros(len(arr))

    if any(x is None for x in (t, o, h, l, c)):
        raise ValueError("Kolom timestamp/open/high/low/close tidak lengkap.")
    arrays = tuple(np.asarray(x, dtype=np.float64).reshape(-1) for x in (t, o, h, l, c, v))
    lengths = {len(x) for x in arrays}
    if len(lengths) != 1:
        raise ValueError("Panjang kolom OHLCV tidak sama.")
    timestamps, opens, highs, lows, closes, volumes = arrays
    if len(closes) < 3:
        raise ValueError("Minimal 3 candle diperlukan.")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Timestamp candle mengandung nilai non-finite.")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Candle harus terurut menaik dan tidak duplikat.")
    if np.any(~np.isfinite(opens) | ~np.isfinite(highs) | ~np.isfinite(lows) | ~np.isfinite(closes)):
        raise ValueError("OHLC mengandung nilai non-finite.")
    if np.any(highs < lows):
        raise ValueError("Ada candle dengan high lebih rendah dari low.")
    return timestamps.astype(np.int64), opens, highs, lows, closes, volumes


def _ema_tv(values: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.ema-style recursive EMA seeded by first valid source value."""
    x = np.asarray(values, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if length < 1:
        raise ValueError("EMA length harus >= 1.")
    alpha = 2.0 / (float(length) + 1.0)
    previous = np.nan
    for i, value in enumerate(x):
        if not np.isfinite(value):
            continue
        if not np.isfinite(previous):
            previous = float(value)
        else:
            previous = alpha * float(value) + (1.0 - alpha) * previous
        out[i] = previous
    return out


def _rma_tv(values: np.ndarray, length: int) -> np.ndarray:
    """Wilder RMA seeded with SMA of the first `length` valid observations."""
    x = np.asarray(values, dtype=np.float64)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if length < 1:
        raise ValueError("RMA length harus >= 1.")
    valid_count = 0
    seed_sum = 0.0
    previous = np.nan
    for i, value in enumerate(x):
        if not np.isfinite(value):
            continue
        value = float(value)
        if valid_count < length:
            seed_sum += value
            valid_count += 1
            if valid_count == length:
                previous = seed_sum / length
                out[i] = previous
            continue
        previous = (previous * (length - 1) + value) / length
        out[i] = previous
    return out


def normalize_trend_length(value: Any) -> int:
    """Validate a positive integer Volumatic Trend length without preset choices."""
    if isinstance(value, bool):
        raise ValueError("Trend length harus berupa bilangan bulat positif.")
    raw = str(value).strip()
    try:
        length = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Trend length harus berupa bilangan bulat positif.") from exc
    if raw not in {str(length), f"+{length}"}:
        raise ValueError("Trend length harus berupa bilangan bulat positif.")
    if not MIN_TREND_LENGTH <= length <= MAX_TREND_LENGTH:
        raise ValueError("Trend length harus lebih besar dari 0 dan masih dalam batas integer 64-bit.")
    return length


def normalize_ema_filter_length(value: Any) -> int | tuple[int, int] | None:
    """Normalize /EMA configuration with unrestricted positive integer periods.

    - None/off disables filtering.
    - Any single positive integer keeps the close-vs-one-EMA rule.
    - Two positive integers enable EMA alignment. They are sorted so the
      numerically smaller period is always fast and the larger is slow.
    """
    if value is None or (isinstance(value, str) and value.strip().lower() in {"off", "none", "0", ""}):
        return None

    if isinstance(value, str):
        raw_parts = value.replace(",", " ").split()
        if len(raw_parts) == 2:
            value = raw_parts
        elif len(raw_parts) == 1:
            value = raw_parts[0]
        else:
            raise ValueError("Gunakan /EMA <angka>, /EMA off, atau /EMA <angka1> <angka2>.")

    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError("Mode EMA ganda membutuhkan tepat dua angka: /EMA FAST SLOW.")
        parsed: list[int] = []
        for item in value:
            if isinstance(item, bool):
                raise ValueError("EMA harus berupa bilangan bulat positif.")
            raw = str(item).strip()
            try:
                period = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("EMA harus berupa bilangan bulat positif.") from exc
            if raw not in {str(period), f"+{period}"}:
                raise ValueError("EMA harus berupa bilangan bulat positif.")
            if not MIN_EMA_FILTER_LENGTH <= period <= MAX_EMA_FILTER_LENGTH:
                raise ValueError("Periode EMA harus lebih besar dari 0 dan masih dalam batas integer 64-bit.")
            parsed.append(period)
        if parsed[0] == parsed[1]:
            raise ValueError("Mode dual EMA membutuhkan dua periode berbeda, contoh: /EMA 89 95.")
        return tuple(sorted(parsed))

    if isinstance(value, bool):
        raise ValueError("EMA tunggal harus berupa bilangan bulat positif atau OFF.")
    raw = str(value).strip()
    try:
        length = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("EMA tunggal harus berupa bilangan bulat positif atau OFF.") from exc
    if raw not in {str(length), f"+{length}"}:
        raise ValueError("EMA tunggal harus berupa bilangan bulat positif.")
    if not MIN_EMA_FILTER_LENGTH <= length <= MAX_EMA_FILTER_LENGTH:
        raise ValueError("Periode EMA harus lebih besar dari 0 dan masih dalam batas integer 64-bit.")
    return length


def format_ema_filter_length(value: Any) -> str:
    """Human-readable EMA mode label for telemetry and Telegram."""
    selected = normalize_ema_filter_length(value)
    if selected is None:
        return "OFF"
    if isinstance(selected, tuple):
        return f"EMA{selected[0]}/EMA{selected[1]}"
    return f"EMA{selected}"


def ema_filter_lengths(value: Any) -> tuple[int, int] | tuple[int] | tuple[()]:
    selected = normalize_ema_filter_length(value)
    if selected is None:
        return ()
    if isinstance(selected, tuple):
        return selected
    return (selected,)


def _ema_filter_decision(
    direction: str,
    close_price: float,
    config: int | tuple[int, int] | None,
    fast_value: float | None,
    slow_value: float | None = None,
) -> tuple[bool, bool]:
    """Return (passed, ready) for single-EMA or dual-EMA directional mode."""
    selected = normalize_ema_filter_length(config)
    if selected is None:
        return True, True
    if fast_value is None or not np.isfinite(float(fast_value)):
        return False, False
    side = str(direction).upper()
    if isinstance(selected, tuple):
        if slow_value is None or not np.isfinite(float(slow_value)):
            return False, False
        if side == "LONG":
            return bool(float(fast_value) > float(slow_value)), True
        if side == "SHORT":
            return bool(float(fast_value) < float(slow_value)), True
        return False, True
    if side == "LONG":
        return bool(float(close_price) > float(fast_value)), True
    if side == "SHORT":
        return bool(float(close_price) < float(fast_value)), True
    return False, True


def calculate_indicators(
    candles: Any,
    *,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Calculate EMA-SWMA, EMA close, ATR-RMA, trend, and confirmed flips.

    Exact trend formula: trend[t] = ema1[t-1] < ema2[t].
    signal[t] is +1 for blue/bullish flip, -1 for red/bearish flip, and 0
    when no valid flip is present. Indices without enough history are invalid.
    """
    trend_length = normalize_trend_length(trend_length)
    atr_length = int(atr_length)
    if atr_length < 1:
        raise ValueError("ATR length harus >= 1.")
    ts, opens, highs, lows, closes, volumes = _extract_columns(candles)
    n = len(closes)

    swma = np.full(n, np.nan, dtype=np.float64)
    if n >= 4:
        swma[3:] = (
            closes[:-3] / 6.0
            + 2.0 * closes[1:-2] / 6.0
            + 2.0 * closes[2:-1] / 6.0
            + closes[3:] / 6.0
        )

    ema1 = _ema_tv(swma, trend_length)
    ema2 = _ema_tv(closes, trend_length)
    filter_length = normalize_ema_filter_length(ema_filter_length)
    if isinstance(filter_length, tuple):
        ema_filter = _ema_tv(closes, filter_length[0])
        ema_filter_slow = _ema_tv(closes, filter_length[1])
        filter_length_meta = np.asarray(filter_length, dtype=np.int64)
    elif filter_length is not None:
        ema_filter = _ema_tv(closes, filter_length)
        ema_filter_slow = np.full(n, np.nan, dtype=np.float64)
        filter_length_meta = np.asarray([filter_length, 0], dtype=np.int64)
    else:
        ema_filter = np.full(n, np.nan, dtype=np.float64)
        ema_filter_slow = np.full(n, np.nan, dtype=np.float64)
        filter_length_meta = np.asarray([0, 0], dtype=np.int64)

    tr = np.full(n, np.nan, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    if n > 1:
        previous_close = closes[:-1]
        tr[1:] = np.maximum.reduce((
            highs[1:] - lows[1:],
            np.abs(highs[1:] - previous_close),
            np.abs(lows[1:] - previous_close),
        ))
    atr = _rma_tv(tr, atr_length)

    # int8 state: +1 bullish, -1 bearish, 0 not yet calculable.
    trend = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)
    if n > 1:
        valid[1:] = np.isfinite(ema1[:-1]) & np.isfinite(ema2[1:])
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size:
            trend[valid_indices] = np.where(
                ema1[valid_indices - 1] < ema2[valid_indices], 1, -1
            )

    signal = np.zeros(n, dtype=np.int8)
    if n > 2:
        flip_valid = valid[1:] & valid[:-1]
        idx = np.flatnonzero(flip_valid) + 1
        changed = trend[idx] != trend[idx - 1]
        flip_idx = idx[changed]
        signal[flip_idx] = trend[flip_idx]

    return {
        "timestamp": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "swma": swma,
        "ema1": ema1,
        "ema2": ema2,
        "ema_filter": ema_filter,
        "ema_filter_slow": ema_filter_slow,
        "ema_filter_length": filter_length_meta,
        "trend_length": np.asarray([trend_length], dtype=np.int64),
        "tr": tr,
        "atr": atr,
        "trend": trend,
        "valid": valid,
        "signal": signal,
    }


def _signal_from_indicators(
    indicators: dict[str, np.ndarray],
    *,
    index: int,
    symbol: str,
    timeframe: str,
    interval_ms: int,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
) -> dict[str, Any] | None:
    i = int(index)
    code = int(indicators["signal"][i])
    if code == 0:
        return None
    bubble_index = i - 1
    bubble_price = float(indicators["ema1"][bubble_index])
    signal_atr = float(indicators["atr"][bubble_index])
    if not (np.isfinite(bubble_price) and np.isfinite(signal_atr) and signal_atr > 0):
        reference_sl = None
    elif code == 1:
        reference_sl = bubble_price - float(reference_buffer_atr) * signal_atr
    else:
        reference_sl = bubble_price + float(reference_buffer_atr) * signal_atr

    direction = "LONG" if code == 1 else "SHORT"
    signal_close_price = float(indicators["close"][i])
    raw_lengths = np.asarray(indicators.get("ema_filter_length", np.asarray([0, 0]))).reshape(-1)
    fast_len = int(raw_lengths[0]) if raw_lengths.size else 0
    slow_len = int(raw_lengths[1]) if raw_lengths.size > 1 else 0
    filter_length: int | tuple[int, int] | None = ((fast_len, slow_len) if fast_len and slow_len else (fast_len or None))
    raw_filter_value = float(indicators["ema_filter"][i]) if fast_len else float("nan")
    raw_filter_slow_value = float(indicators["ema_filter_slow"][i]) if slow_len else float("nan")
    filter_value = raw_filter_value if np.isfinite(raw_filter_value) else None
    filter_slow_value = raw_filter_slow_value if np.isfinite(raw_filter_slow_value) else None
    filter_passed, filter_ready = _ema_filter_decision(
        direction, signal_close_price, filter_length, filter_value, filter_slow_value
    )
    signal_close_ms = int(indicators["timestamp"][i]) + int(interval_ms)
    return VolumaticSignal(
        symbol=str(symbol).upper(),
        timeframe=str(timeframe).upper(),
        signal="BLUE" if code == 1 else "RED",
        direction=direction,
        signal_index=i,
        signal_open_time_ms=int(indicators["timestamp"][i]),
        signal_close_time_ms=signal_close_ms,
        bubble_visual_time_ms=int(indicators["timestamp"][bubble_index]),
        bubble_price=bubble_price,
        signal_atr=signal_atr,
        close_price=signal_close_price,
        reference_sl=float(reference_sl) if reference_sl is not None else float("nan"),
        ema1=float(indicators["ema1"][i]),
        ema2=float(indicators["ema2"][i]),
        trend="BULLISH" if code == 1 else "BEARISH",
        trend_length=int(indicators.get("trend_length", np.asarray([TREND_LENGTH]))[0]),
        ema_filter_length=filter_length,
        ema_filter_value=filter_value,
        ema_filter_slow_value=filter_slow_value,
        ema_filter_passed=bool(filter_passed),
        ema_filter_ready=bool(filter_ready),
    ).to_dict()


def detect_latest_signal(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
    interval_ms: int | None = None,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Return a signal only when the newest supplied (already closed) candle flips."""
    tf = str(timeframe).upper()
    if tf not in TIMEFRAME_MS:
        raise ValueError(f"Timeframe tidak didukung: {timeframe}. Gunakan H4 atau D1.")
    span_ms = int(interval_ms or TIMEFRAME_MS[tf])
    indicators = calculate_indicators(
        candles, trend_length=trend_length, atr_length=atr_length,
        ema_filter_length=ema_filter_length,
    )
    index = len(indicators["close"]) - 1
    return _signal_from_indicators(
        indicators, index=index, symbol=symbol, timeframe=tf, interval_ms=span_ms,
        reference_buffer_atr=reference_buffer_atr,
    )


def detect_signals_since(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    after_close_time_ms: int,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
    interval_ms: int | None = None,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Return every confirmed bubble newer than a checkpoint, oldest first.

    This is used to recover filled-position monitoring after a restart or API
    delay so an opposite bubble is not silently missed just because it is no
    longer the newest candle. Entry orders are still allowed only for the
    immediately following candle; main.py decides whether that window is fresh.
    """
    tf = str(timeframe).upper()
    if tf not in TIMEFRAME_MS:
        raise ValueError(f"Timeframe tidak didukung: {timeframe}. Gunakan H4 atau D1.")
    span_ms = int(interval_ms or TIMEFRAME_MS[tf])
    indicators = calculate_indicators(
        candles, trend_length=trend_length, atr_length=atr_length,
        ema_filter_length=ema_filter_length,
    )
    codes = indicators["signal"]
    indices = np.flatnonzero(codes)
    output: list[dict[str, Any]] = []
    checkpoint = int(after_close_time_ms)
    for index in indices.tolist():
        close_ms = int(indicators["timestamp"][index]) + span_ms
        if close_ms <= checkpoint:
            continue
        item = _signal_from_indicators(
            indicators, index=index, symbol=symbol, timeframe=tf, interval_ms=span_ms,
            reference_buffer_atr=reference_buffer_atr,
        )
        if item is not None:
            output.append(item)
    return output


def prepare_live_visual_context(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
    interval_ms: int | None = None,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Precompute the closed-candle state needed for intrabar mode-B checks.

    ``candles`` includes one currently-forming last row. The function computes
    EMA/ATR/filter once; subsequent WebSocket ticks only need a scalar EMA2
    update, avoiding a full historical indicator recalculation per tick.
    """
    tf = str(timeframe).upper()
    if tf not in TIMEFRAME_MS:
        raise ValueError(f"Timeframe tidak didukung: {timeframe}. Gunakan H4 atau D1.")
    trend_length = normalize_trend_length(trend_length)
    span_ms = int(interval_ms or TIMEFRAME_MS[tf])
    indicators = calculate_indicators(
        candles, trend_length=trend_length, atr_length=atr_length,
        ema_filter_length=ema_filter_length,
    )
    n = len(indicators["close"])
    if n < 3:
        return None
    live_index = n - 1
    bubble_index = live_index - 1
    live_open_ms = int(indicators["timestamp"][live_index])
    bubble_open_ms = int(indicators["timestamp"][bubble_index])
    if live_open_ms != bubble_open_ms + span_ms:
        return None

    ema1_bubble = float(indicators["ema1"][bubble_index])
    ema2_bubble = float(indicators["ema2"][bubble_index])
    atr_bubble = float(indicators["atr"][bubble_index])
    bubble_close = float(indicators["close"][bubble_index])
    prior_trend = int(indicators["trend"][bubble_index])
    if prior_trend not in (-1, 1) or not all(
        np.isfinite(x) for x in (ema1_bubble, ema2_bubble, atr_bubble, bubble_close)
    ) or atr_bubble <= 0 or bubble_close <= 0:
        return None

    raw_lengths = np.asarray(indicators.get("ema_filter_length", np.asarray([0, 0]))).reshape(-1)
    fast_len = int(raw_lengths[0]) if raw_lengths.size else 0
    slow_len = int(raw_lengths[1]) if raw_lengths.size > 1 else 0
    filter_length: int | tuple[int, int] | None = ((fast_len, slow_len) if fast_len and slow_len else (fast_len or None))
    raw_filter_fast = float(indicators["ema_filter"][bubble_index]) if fast_len else float("nan")
    raw_filter_slow = float(indicators["ema_filter_slow"][bubble_index]) if slow_len else float("nan")
    filter_value = raw_filter_fast if np.isfinite(raw_filter_fast) else None
    filter_slow_value = raw_filter_slow if np.isfinite(raw_filter_slow) else None
    filter_ready = (
        True if filter_length is None
        else filter_value is not None and (not isinstance(filter_length, tuple) or filter_slow_value is not None)
    )

    return {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "symbol": str(symbol).upper(),
        "timeframe": tf,
        "trend_length": trend_length,
        "signal_mode": "VISUAL_OFFSET_INTRABAR_B",
        "repaint_risk": True,
        # The signal's visual candle is the penultimate CLOSED row. Pine's
        # offset=-1 paints the flip on that candle while the following candle
        # is live. Mode B intentionally acts on that visual marker as it forms.
        "signal_index": bubble_index,
        "detection_index": live_index,
        "signal_open_time_ms": bubble_open_ms,
        "signal_close_time_ms": live_open_ms,
        "bubble_visual_time_ms": bubble_open_ms,
        "bubble_visual_close_time_ms": live_open_ms,
        "visual_candle_open_time_ms": bubble_open_ms,
        "visual_candle_close_time_ms": live_open_ms,
        "entry_candle_open_time_ms": live_open_ms,
        "entry_candle_close_time_ms": live_open_ms + span_ms,
        "entry_window_expiry_ms": live_open_ms + span_ms,
        "bubble_price": ema1_bubble,
        "signal_atr": atr_bubble,
        "close_price": bubble_close,
        "visual_candle_close_price": bubble_close,
        "signal_close_price": bubble_close,
        "limit_price": bubble_close,
        "limit_price_source": "VISUAL_BUBBLE_CANDLE_CLOSE",
        "reference_sl": None,  # direction-specific value is populated at evaluation
        "ema1": ema1_bubble,
        "ema2": ema2_bubble,
        "prior_trend": prior_trend,
        "ema2_alpha": 2.0 / (float(trend_length) + 1.0),
        "ema_filter_length": filter_length,
        "ema_filter_mode": "DUAL" if isinstance(filter_length, tuple) else ("SINGLE" if filter_length is not None else "OFF"),
        "ema_filter_value": filter_value,
        "ema_filter_slow_value": filter_slow_value,
        "ema_filter_ready": filter_ready,
        "ema_filter_passed": False,
        "reference_buffer_atr": float(reference_buffer_atr),
        "interval_ms": span_ms,
    }


def evaluate_live_visual_context(
    context: Mapping[str, Any] | None,
    live_price: float,
    *,
    now_ms: int,
) -> dict[str, Any] | None:
    """Evaluate one live price against a prepared mode-B visual bubble context."""
    if not context:
        return None
    price = float(live_price)
    if not np.isfinite(price) or price <= 0:
        return None
    live_open_ms = int(context["entry_candle_open_time_ms"])
    span_ms = int(context["interval_ms"])
    live_close_ms = live_open_ms + span_ms
    current_ms = int(now_ms)
    if not (live_open_ms <= current_ms < live_close_ms):
        return None

    alpha = float(context["ema2_alpha"])
    ema2_live = alpha * price + (1.0 - alpha) * float(context["ema2"])
    current_trend = 1 if float(context["ema1"]) < ema2_live else -1
    prior_trend = int(context["prior_trend"])
    if current_trend == prior_trend:
        return None

    direction = "LONG" if current_trend == 1 else "SHORT"
    bubble_price = float(context["bubble_price"])
    atr = float(context["signal_atr"])
    buffer = float(context["reference_buffer_atr"])
    reference_sl = bubble_price - buffer * atr if direction == "LONG" else bubble_price + buffer * atr
    filter_length_raw = context.get("ema_filter_length")
    filter_length = normalize_ema_filter_length(filter_length_raw)
    filter_value = context.get("ema_filter_value")
    filter_slow_value = context.get("ema_filter_slow_value")
    filter_passed, filter_ready = _ema_filter_decision(
        direction, float(context["close_price"]), filter_length,
        float(filter_value) if filter_value is not None else None,
        float(filter_slow_value) if filter_slow_value is not None else None,
    )

    result = dict(context)
    result.update({
        "signal": "BLUE" if current_trend == 1 else "RED",
        "direction": direction,
        "trend": "BULLISH" if current_trend == 1 else "BEARISH",
        "detection_time_ms": current_ms,
        "detection_price": price,
        "ema2_live": ema2_live,
        "limit_price": float(context["close_price"]),
        "signal_close_price": float(context["close_price"]),
        "close_price": float(context["close_price"]),
        "limit_price_source": "VISUAL_BUBBLE_CANDLE_CLOSE",
        "reference_sl": float(reference_sl),
        "ema_filter_passed": bool(filter_passed),
        "ema_filter_ready": bool(filter_ready),
        "ema_filter_mode": "DUAL" if isinstance(filter_length, tuple) else ("SINGLE" if filter_length is not None else "OFF"),
        "ema_filter_value": filter_value,
        "ema_filter_slow_value": filter_slow_value,
    })
    return result


def detect_live_visual_signal(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    now_ms: int | None = None,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
    interval_ms: int | None = None,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """One-shot wrapper for preparing and evaluating a live mode-B kline."""
    context = prepare_live_visual_context(
        candles, symbol=symbol, timeframe=timeframe,
        trend_length=trend_length, atr_length=atr_length,
        reference_buffer_atr=reference_buffer_atr, interval_ms=interval_ms,
        ema_filter_length=ema_filter_length,
    )
    if context is None:
        return None
    # The last supplied row is a live/forming candle; its close is the latest
    # Binance snapshot, used as the current-price input for the intrabar flip.
    _ts, _o, _h, _l, closes, _v = _extract_columns(candles)
    current_ms = int(now_ms if now_ms is not None else context["entry_candle_open_time_ms"])
    return evaluate_live_visual_context(context, float(closes[-1]), now_ms=current_ms)

def signals_since(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    after_close_time_ms: int,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    reference_buffer_atr: float = REFERENCE_BUFFER_ATR,
    interval_ms: int | None = None,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Launcher-compatible public API for retrieving confirmed bubble events.

    try.py validates the strategy module by requiring a top-level
    ``signals_since`` function. main.py currently calls the explicit
    ``detect_signals_since`` name; this wrapper intentionally exposes both
    names with identical behavior so launcher validation and the running
    engine remain compatible.
    """
    return detect_signals_since(
        candles,
        symbol=symbol,
        timeframe=timeframe,
        after_close_time_ms=after_close_time_ms,
        trend_length=trend_length,
        atr_length=atr_length,
        reference_buffer_atr=reference_buffer_atr,
        interval_ms=interval_ms,
        ema_filter_length=ema_filter_length,
    )


def analyze(
    candles: Any,
    *,
    symbol: str,
    timeframe: str,
    trend_length: int = TREND_LENGTH,
    atr_length: int = ATR_LENGTH,
    ema_filter_length: int | tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Full latest-bar analysis response, including no-signal state."""
    indicators = calculate_indicators(
        candles, trend_length=trend_length, atr_length=atr_length,
        ema_filter_length=ema_filter_length,
    )
    tf = str(timeframe).upper()
    if tf not in TIMEFRAME_MS:
        raise ValueError("Timeframe harus H4 atau D1.")
    i = len(indicators["close"]) - 1
    signal = detect_latest_signal(
        candles, symbol=symbol, timeframe=tf,
        trend_length=trend_length, atr_length=atr_length,
        ema_filter_length=ema_filter_length,
    )
    return {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "symbol": str(symbol).upper(),
        "timeframe": tf,
        "trend_length": int(indicators.get("trend_length", np.asarray([TREND_LENGTH]))[0]),
        "latest_open_time_ms": int(indicators["timestamp"][i]),
        "latest_close_time_ms": int(indicators["timestamp"][i]) + TIMEFRAME_MS[tf],
        "latest_close": float(indicators["close"][i]),
        "ema_filter_length": (list(normalize_ema_filter_length(ema_filter_length)) if isinstance(normalize_ema_filter_length(ema_filter_length), tuple) else normalize_ema_filter_length(ema_filter_length)),
        "ema_filter_value": (float(indicators["ema_filter"][i]) if np.isfinite(indicators["ema_filter"][i]) else None),
        "ema_filter_slow_value": (float(indicators["ema_filter_slow"][i]) if np.isfinite(indicators["ema_filter_slow"][i]) else None),
        "trend": (
            "BULLISH" if indicators["trend"][i] == 1
            else "BEARISH" if indicators["trend"][i] == -1
            else "WARMING_UP"
        ),
        "signal": signal,
        "indicators": indicators,
    }


def reference_risk(direction: str, entry_price: float, reference_sl: float) -> float | None:
    """Return positive initial risk distance, or None; reference level is not an SL."""
    try:
        entry = float(entry_price)
        reference = float(reference_sl)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(entry) or not np.isfinite(reference) or entry <= 0:
        return None
    side = str(direction).upper()
    risk = entry - reference if side == "LONG" else reference - entry if side == "SHORT" else -1.0
    return float(risk) if np.isfinite(risk) and risk > 0 else None


def trade_result_r(direction: str, entry_price: float, exit_price: float, initial_risk: float | None) -> float | None:
    """Calculate realized R without creating or implying a live stop order."""
    if initial_risk is None or not np.isfinite(float(initial_risk)) or float(initial_risk) <= 0:
        return None
    entry, exit_ = float(entry_price), float(exit_price)
    if not np.isfinite(entry) or not np.isfinite(exit_):
        return None
    side = str(direction).upper()
    move = exit_ - entry if side == "LONG" else entry - exit_ if side == "SHORT" else None
    if move is None:
        return None
    return float(move / float(initial_risk))


__all__ = [
    "STRATEGY_NAME", "STRATEGY_VERSION", "TREND_LENGTH", "DEFAULT_TREND_LENGTH",
    "EMA_TIMEFRAME", "SIGNAL_TIMEFRAME", "SUPERTREND_ATR_LENGTH", "SUPERTREND_FACTOR", "RR_TARGET", "RR_MIN", "RR_MAX",
    "MAX_RR_VALUE", "h1_ema_filter_state", "H1_MS", "LIQUIDITY_TIMEFRAME_MS", "LIQUIDITY_TIMEFRAMES", "normalize_rr_value", "normalize_rr_range", "detect_backtest_signal",
    "MIN_TREND_LENGTH", "MAX_TREND_LENGTH", "normalize_trend_length", "ATR_LENGTH",
    "MIN_SUPERTREND_ATR_LENGTH", "MAX_SUPERTREND_ATR_LENGTH", "MAX_SUPERTREND_FACTOR",
    "normalize_supertrend_atr_length", "normalize_supertrend_factor",
    "REFERENCE_BUFFER_ATR", "TIMEFRAME_MS", "TIMEFRAME_INTERVALS", "SUPPORTED_TIMEFRAMES", "VolumaticSignal",
    "SUPPORTED_EMA_FILTERS", "MIN_EMA_FILTER_LENGTH", "MAX_EMA_FILTER_LENGTH", "DEFAULT_EMA_FILTER_LENGTH", "normalize_ema_filter_length", "format_ema_filter_length", "ema_filter_lengths",
    "calculate_indicators", "detect_latest_signal", "detect_signals_since", "signals_since", "analyze",
    "confirmed_bubble_events_since", "prepare_bubble_trace_state", "advance_bubble_trace_state",
    "detect_distance_filter_signal", "prepare_m15_distance_state", "advance_m15_distance_state",
    "find_m15_forced_exit", "nearest_m15_liquidity_target",
    "prepare_live_visual_context", "evaluate_live_visual_context", "detect_live_visual_signal",
    "reference_risk", "trade_result_r", "ema_sma_seeded", "ema_cross_direction",
    "H4_SUPERTREND_ATR_LENGTH", "H4_SUPERTREND_FACTOR", "H4_EMA_LENGTH",
    "ENTRY_RR", "SIGNAL_TRACE_CANDLES", "calculate_supertrend", "calculate_ema_tv",
    "classify_h4_trend", "detect_new_strategy_signal",
]


# ---------------------------------------------------------------------------
# Live multi-timeframe strategy matching backtest.py
# ---------------------------------------------------------------------------

def _backtest_smooth(values: np.ndarray, length: int, alpha: float) -> np.ndarray:
    """Backtest.py EMA/RMA seed: SMA of first `length` valid values."""
    x = np.asarray(values, dtype=np.float64)
    out = np.full(len(x), np.nan, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(x))
    if valid.size == 0 or len(x) - int(valid[0]) < int(length):
        return out
    start = int(valid[0])
    first = start + int(length) - 1
    seed = x[start:start + int(length)]
    if len(seed) != int(length) or not np.all(np.isfinite(seed)):
        return out
    previous = float(np.mean(seed))
    out[first] = previous
    for i in range(first + 1, len(x)):
        value = float(x[i])
        if not np.isfinite(value):
            previous = np.nan
            continue
        if not np.isfinite(previous):
            # This branch is only relevant for non-contiguous external inputs.
            window = x[max(start, i - int(length) + 1):i + 1]
            if len(window) == int(length) and np.all(np.isfinite(window)):
                previous = float(np.mean(window))
                out[i] = previous
            continue
        previous += float(alpha) * (value - previous)
        out[i] = previous
    return out


def ema_sma_seeded(values: Any, period: int) -> np.ndarray:
    """Return a TradingView/backtest-style EMA seeded by the first SMA window.

    The output has the same length as ``values``; positions before the seed
    window are NaN. This is shared by live H1 forced-close calculations and
    strategy diagnostics so both use one EMA implementation.
    """
    if isinstance(period, bool):
        raise ValueError("EMA period harus berupa bilangan bulat positif.")
    try:
        length = int(period)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("EMA period harus berupa bilangan bulat positif.") from exc
    if length < 1 or str(period).strip() not in {str(length), f"+{length}"}:
        raise ValueError("EMA period harus berupa bilangan bulat positif.")
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    return _backtest_smooth(x, length, 2.0 / (float(length) + 1.0))


def ema_cross_direction(
    previous_fast: Any,
    previous_slow: Any,
    current_fast: Any,
    current_slow: Any,
) -> str | None:
    """Classify a confirmed fast/slow EMA cross as BULLISH, BEARISH, or None."""
    try:
        pf, ps, cf, cs = map(float, (previous_fast, previous_slow, current_fast, current_slow))
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(np.isfinite(value) for value in (pf, ps, cf, cs)):
        return None
    if cf < cs and pf >= ps:
        return "BEARISH"
    if cf > cs and pf <= ps:
        return "BULLISH"
    return None


def _backtest_volumatic_events_legacy(close: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Original v3.0.0 Volumatic event math for already-open legacy positions.

    The v4 entry signal now mirrors TradingView ta.ema seeding. Legacy M15
    forced-exit replay must not silently change its historical SMA-seeded EMA
    series while an older position is still open.
    """
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    swma = np.full(n, np.nan, dtype=np.float64)
    if n >= 4:
        swma[3:] = (
            close[:-3] + 2.0 * close[1:-2] + 2.0 * close[2:-1] + close[3:]
        ) / 6.0
    alpha = 2.0 / (float(length) + 1.0)
    ema1 = _backtest_smooth(swma, length, alpha)
    ema2 = _backtest_smooth(close, length, alpha)
    valid = np.zeros(n, dtype=bool)
    trend = np.zeros(n, dtype=bool)
    if n > 1:
        valid[1:] = np.isfinite(ema1[:-1]) & np.isfinite(ema2[1:])
        trend[1:] = ema1[:-1] < ema2[1:]
        trend &= valid
    flip = np.zeros(n, dtype=bool)
    if n > 1:
        flip[1:] = valid[1:] & valid[:-1] & (trend[1:] != trend[:-1])
    events = np.zeros(n, dtype=np.int8)
    events[flip & trend] = 1
    events[flip & ~trend] = -1
    return events, ema1, ema2


def _backtest_volumatic_events(close: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Pine-compatible VT flip events and its two EMA series.

    ta.ema uses the first non-na source as its seed. vtTrend[t] is
    ema1[t-1] < ema2[t], then the plotted marker is shifted back one bar.
    """
    close = np.asarray(close, dtype=np.float64)
    n = len(close)
    swma = np.full(n, np.nan, dtype=np.float64)
    if n >= 4:
        swma[3:] = (
            close[:-3] + 2.0 * close[1:-2] + 2.0 * close[2:-1] + close[3:]
        ) / 6.0
    alpha = 2.0 / (float(length) + 1.0)
    ema1 = _ema_tv(swma, length)
    ema2 = _ema_tv(close, length)
    valid = np.zeros(n, dtype=bool)
    trend = np.zeros(n, dtype=bool)
    if n > 1:
        valid[1:] = np.isfinite(ema1[:-1]) & np.isfinite(ema2[1:])
        trend[1:] = ema1[:-1] < ema2[1:]
        trend &= valid
    flip = np.zeros(n, dtype=bool)
    if n > 1:
        flip[1:] = valid[1:] & valid[:-1] & (trend[1:] != trend[:-1])
    events = np.zeros(n, dtype=np.int8)
    events[flip & trend] = 1
    events[flip & ~trend] = -1
    return events, ema1, ema2


def confirmed_bubble_events_since(
    candles: Any,
    *,
    after_open_time_ms: int = 0,
    trend_length: int = DEFAULT_TREND_LENGTH,
    interval_ms: int = 900_000,
) -> list[dict[str, Any]]:
    """Return confirmed BLUE/RED M15 bubbles after a candle-open checkpoint.

    Bubble time is the visual marker candle's open time. The trend flip is
    confirmed on the following M15 candle and Pine plotshape(offset=-1) moves
    the marker back to this prior candle.
    """
    length = normalize_trend_length(trend_length)
    timestamps, _opens, _highs, _lows, closes, _volumes = _extract_columns(candles)
    events, _ema1, _ema2 = _backtest_volumatic_events(closes, length)
    checkpoint = int(after_open_time_ms or 0)
    output: list[dict[str, Any]] = []
    for index in np.flatnonzero(events).tolist():
        # Pine plotshape(..., offset=-1) places the marker on the prior candle.
        marker_index = int(index) - 1
        if marker_index < 0:
            continue
        bubble_time_ms = int(timestamps[marker_index])
        if bubble_time_ms <= checkpoint:
            continue
        code = int(events[index])
        output.append({
            "signal": "BLUE" if code > 0 else "RED",
            "direction": "LONG" if code > 0 else "SHORT",
            "bubble_time_ms": bubble_time_ms,
            "bubble_close_time_ms": bubble_time_ms + int(interval_ms),
            "confirmation_time_ms": int(timestamps[index]) + int(interval_ms),
            "signal_index": int(index),
            "bubble_index": marker_index,
        })
    return output


def prepare_bubble_trace_state(
    candles: Any,
    *,
    trend_length: int = DEFAULT_TREND_LENGTH,
) -> dict[str, Any] | None:
    """Build a compact EMA state for detecting the next closed-candle bubble.

    Three prior closes are sufficient to calculate the next SWMA value. The
    EMA values and current trend are seeded from the full history supplied by
    the scanner, while subsequent M15 WebSocket closes can be processed with
    constant-time scalar math.
    """
    length = normalize_trend_length(trend_length)
    timestamps, _opens, _highs, _lows, closes, _volumes = _extract_columns(candles)
    if len(closes) < 5:
        return None
    _events, ema1, ema2 = _backtest_volumatic_events(closes, length)
    if not (np.isfinite(ema1[-1]) and np.isfinite(ema2[-1]) and np.isfinite(ema1[-2])):
        return None
    trend = 1 if float(ema1[-2]) < float(ema2[-1]) else -1
    return {
        "trend_length": int(length),
        "last_candle_open_time_ms": int(timestamps[-1]),
        "ema1": float(ema1[-1]),
        "ema2": float(ema2[-1]),
        "trend": int(trend),
        "last_closes": [float(value) for value in closes[-3:]],
    }


def advance_bubble_trace_state(
    state: Mapping[str, Any],
    *,
    open_time_ms: int,
    close_price: float,
    interval_ms: int = 900_000,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Advance one contiguous closed M15 candle and return any new bubble.

    A timestamp gap invalidates the incremental state; the caller should wait
    for the next scanner history refresh instead of manufacturing a signal.
    """
    try:
        length = normalize_trend_length(state.get("trend_length"))
        previous_open = int(state.get("last_candle_open_time_ms") or 0)
        previous_ema1 = float(state.get("ema1"))
        previous_ema2 = float(state.get("ema2"))
        previous_trend = int(state.get("trend"))
        closes = [float(value) for value in state.get("last_closes", [])][-3:]
        current_open = int(open_time_ms)
        current_close = float(close_price)
    except (TypeError, ValueError, OverflowError):
        return None, None
    if previous_open and current_open <= previous_open:
        # Ignore duplicate/out-of-order close events. They do not invalidate
        # the latest valid EMA state and should not force an unnecessary REST reseed.
        return dict(state), None
    if (
        not previous_open
        or current_open != previous_open + int(interval_ms)
        or previous_trend not in (-1, 1)
        or not np.isfinite(previous_ema1)
        or not np.isfinite(previous_ema2)
        or not np.isfinite(current_close)
        or current_close <= 0
        or len(closes) != 3
        or not all(np.isfinite(value) for value in closes)
    ):
        return None, None

    alpha = 2.0 / (float(length) + 1.0)
    swma = (closes[0] + 2.0 * closes[1] + 2.0 * closes[2] + current_close) / 6.0
    current_ema1 = alpha * swma + (1.0 - alpha) * previous_ema1
    current_ema2 = alpha * current_close + (1.0 - alpha) * previous_ema2
    current_trend = 1 if previous_ema1 < current_ema2 else -1

    next_state = {
        "trend_length": int(length),
        "last_candle_open_time_ms": current_open,
        "ema1": float(current_ema1),
        "ema2": float(current_ema2),
        "trend": int(current_trend),
        "last_closes": (closes + [current_close])[-3:],
    }
    event = None
    if current_trend != previous_trend:
        event = {
            "signal": "BLUE" if current_trend > 0 else "RED",
            "direction": "LONG" if current_trend > 0 else "SHORT",
            # plotshape(offset=-1) draws the flip marker on the preceding bar.
            "bubble_time_ms": current_open - int(interval_ms),
            "bubble_close_time_ms": current_open,
            "confirmation_time_ms": current_open + int(interval_ms),
        }
    return next_state, event


def _backtest_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    n = len(close)
    if not n:
        return np.asarray([], dtype=np.float64)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = float(high[0] - low[0])
    if n > 1:
        tr[1:] = np.maximum.reduce((
            high[1:] - low[1:],
            np.abs(high[1:] - close[:-1]),
            np.abs(low[1:] - close[:-1]),
        ))
    return _backtest_smooth(tr, length, 1.0 / float(length))


def _liquidity_kalman(src: np.ndarray, k: float = LIQ_K, length: int = LIQ_LENGTH) -> np.ndarray:
    """Mirror Pine: M_n = k * src + (1-k) * nz(M_n[length])."""
    values = np.asarray(src, dtype=np.float64)
    out = np.zeros(len(values), dtype=np.float64)
    for i, value in enumerate(values):
        previous = out[i - length] if i >= length else 0.0
        out[i] = float(k) * float(value) + (1.0 - float(k)) * previous
    return out


def _volume_liquidity_state(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recreate Volume Liquidity Trend's active trend segment and pool state.

    Pool price is HLC3. A historical pool is mitigated only when a later
    candle BODY (open-close range), not merely its wick, crosses that price.
    """
    o = np.asarray(open_, dtype=np.float64)
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    v = np.asarray(volume, dtype=np.float64)
    n = len(c)
    if not (len(o) == len(h) == len(l) == len(v) == n):
        raise ValueError("OHLCV M15 untuk Volume Liquidity Trend tidak sama panjang.")
    if n == 0:
        empty_i = np.asarray([], dtype=np.int64)
        empty_f = np.asarray([], dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f

    kalman = _liquidity_kalman(c, LIQ_K, LIQ_LENGTH)
    atr = _backtest_atr(h, l, c, LIQ_ATR_LEN)
    band = atr * LIQ_ATR_MULT
    upper = kalman + band
    lower = kalman - band

    # ta.crossover(close, upper) and ta.crossunder(close, lower).
    events = np.zeros(n, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        events[1:][(c[1:] > upper[1:]) & (c[:-1] <= upper[:-1])] = 1
        events[1:][(c[1:] < lower[1:]) & (c[:-1] >= lower[:-1])] = -1

    positions = np.arange(n, dtype=np.int64)
    last_event = np.maximum.accumulate(np.where(events != 0, positions, -1))
    trend = (last_event >= 0) & (events[np.maximum(last_event, 0)] == 1)
    trend_change = trend != np.r_[False, trend[:-1]]
    start = np.maximum.accumulate(np.where(trend_change, positions, 0))
    hlc3 = (h + l + c) / 3.0
    body_max = np.maximum(o, c)
    body_min = np.minimum(o, c)
    return start, hlc3, body_max, body_min, v


def _volume_liquidity_target(
    liquidity: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: int,
    side: int,
    entry: float,
    risk: float,
    rr_min: float = RR_MIN,
    rr_max: float = RR_MAX,
) -> tuple[float | None, float | None]:
    """Choose the FARTHEST unmitigated pool in [rr_min, rr_max], otherwise no pool.

    Candidates are ordered from the furthest RR back toward 3R. This is
    deliberate: when 3.33R and 3.60R pools both qualify, 3.60R is selected.
    """
    start, hlc3, body_max, body_min, volume = liquidity
    i = int(index)
    direction = int(side)
    if direction not in (-1, 1) or i < 0 or i >= len(hlc3):
        return None, None
    if not np.isfinite(entry) or not np.isfinite(risk) or entry <= 0 or risk <= 0:
        return None, None

    segment_start = int(start[i])
    segment_volume = volume[segment_start:i + 1]
    segment_levels = hlc3[segment_start:i + 1]
    if segment_volume.size == 0 or not np.all(np.isfinite(segment_volume)):
        return None, None
    max_volume = float(np.max(segment_volume))
    if not max_volume > 0:
        return None, None

    rr_low = float(entry) + direction * float(rr_min) * float(risk)
    rr_high = float(entry) + direction * float(rr_max) * float(risk)
    if direction == 1:
        in_range = (segment_levels >= rr_low) & (segment_levels <= rr_high)
    else:
        in_range = (segment_levels <= rr_low) & (segment_levels >= rr_high)
    candidates = np.flatnonzero(
        in_range & (segment_volume / max_volume > LIQ_VOL_CUTOFF)
    )
    if candidates.size == 0:
        return None, None

    # Highest (level * side) is the furthest pool in the trade direction.
    order = np.argsort(-(segment_levels[candidates] * direction), kind="stable")
    for offset in candidates[order]:
        pool_price = float(segment_levels[offset])
        # Match Pine's mitigation: check subsequent candle bodies through
        # the current confirmed signal candle, excluding the pool's own bar.
        future = slice(segment_start + int(offset) + 1, i + 1)
        mitigated = np.any(
            (body_min[future] <= pool_price) & (body_max[future] >= pool_price)
        )
        if not mitigated:
            rr = ((pool_price - float(entry)) * direction) / float(risk)
            return pool_price, float(rr)
    return None, None


def _volume_liquidity_target_multi(
    timeframe_candles: Mapping[str, Any],
    signal_close_time_ms: int,
    side: int,
    entry: float,
    risk: float,
    rr_min: float = RR_MIN,
    rr_max: float = RR_MAX,
) -> tuple[float | None, float | None, str | None]:
    """Choose the furthest eligible unmitigated pool across M5/M15/H1/H4.

    Every timeframe is cut at the M15 signal close before its liquidity state is
    calculated. This prevents a later candle from leaking into the TP decision.
    Each timeframe keeps its own active Volume Liquidity Trend segment and
    mitigation history; only the final eligible pool candidates are combined.
    """
    best_price: float | None = None
    best_rr: float | None = None
    best_timeframe: str | None = None
    cutoff = int(signal_close_time_ms)

    for timeframe in LIQUIDITY_TIMEFRAMES:
        candles = timeframe_candles.get(timeframe)
        if candles is None:
            continue
        interval_ms = int(LIQUIDITY_TIMEFRAME_MS[timeframe])
        try:
            timestamps, opens, highs, lows, closes, volumes = _extract_columns(candles)
        except (TypeError, ValueError, KeyError):
            continue

        # Include only bars whose close timestamp is at or before signal close.
        last_allowed_open = cutoff - interval_ms
        closed_count = int(np.searchsorted(timestamps, last_allowed_open, side="right"))
        if closed_count < 3:
            continue
        opens = opens[:closed_count]
        highs = highs[:closed_count]
        lows = lows[:closed_count]
        closes = closes[:closed_count]
        volumes = volumes[:closed_count]

        liquidity = _volume_liquidity_state(opens, highs, lows, closes, volumes)
        pool_price, pool_rr = _volume_liquidity_target(
            liquidity, closed_count - 1, side, entry, risk, rr_min, rr_max
        )
        if pool_price is None or pool_rr is None:
            continue
        if not (np.isfinite(pool_price) and np.isfinite(pool_rr)):
            continue
        if not (float(rr_min) <= float(pool_rr) <= float(rr_max)):
            continue
        # Strict greater-than keeps ties deterministic in M5, M15, H1, H4 order.
        if best_rr is None or float(pool_rr) > best_rr:
            best_price = float(pool_price)
            best_rr = float(pool_rr)
            best_timeframe = timeframe

    return best_price, best_rr, best_timeframe


def _backtest_supertrend(
    high: np.ndarray, low: np.ndarray, close: np.ndarray,
    length: int = SUPERTREND_ATR_LENGTH,
    factor: float = SUPERTREND_FACTOR,
) -> tuple[np.ndarray, np.ndarray]:
    """TradingView-style Supertrend line and direction, seeded like backtest.py."""
    n = len(close)
    line = np.full(n, np.nan, dtype=np.float64)
    direction = np.zeros(n, dtype=np.int8)
    if n == 0:
        return line, direction
    atr = _backtest_atr(high, low, close, length)
    mid = (high + low) / 2.0
    basic_upper = mid + factor * atr
    basic_lower = mid - factor * atr
    prev_upper = prev_lower = prev_line = None
    for i in range(n):
        if not np.isfinite(atr[i]):
            continue
        if prev_upper is None:
            prev_upper = float(basic_upper[i])
            prev_lower = float(basic_lower[i])
            prev_line = prev_upper
            line[i] = prev_line
            direction[i] = 1  # initial line is upper/bearish in TradingView convention
            continue
        prev_close = float(close[i - 1])
        final_upper = (float(basic_upper[i]) if
                       (basic_upper[i] < prev_upper or prev_close > prev_upper)
                       else prev_upper)
        final_lower = (float(basic_lower[i]) if
                       (basic_lower[i] > prev_lower or prev_close < prev_lower)
                       else prev_lower)
        if prev_line == prev_upper:
            up = float(close[i]) > final_upper
        else:
            up = not (float(close[i]) < final_lower)
        prev_line = final_lower if up else final_upper
        prev_upper, prev_lower = final_upper, final_lower
        line[i] = prev_line
        direction[i] = -1 if up else 1
    return line, direction


def _ema_pair_from_config(
    h4_close: np.ndarray, ema_config: int | tuple[int, int] | None,
) -> tuple[float | None, float | None, bool, bool]:
    """Return filter fast/single, slow, ready; computed on closed H4 data."""
    selected = normalize_ema_filter_length(ema_config)
    if selected is None:
        return None, None, True, True
    if isinstance(selected, tuple):
        fast = _backtest_smooth(h4_close, selected[0], 2.0 / (selected[0] + 1.0))
        slow = _backtest_smooth(h4_close, selected[1], 2.0 / (selected[1] + 1.0))
        if not len(h4_close) or not (np.isfinite(fast[-1]) and np.isfinite(slow[-1])):
            return None, None, False, False
        return float(fast[-1]), float(slow[-1]), True, True
    ema = _backtest_smooth(h4_close, selected, 2.0 / (selected + 1.0))
    if not len(h4_close) or not np.isfinite(ema[-1]):
        return None, None, False, True
    return float(ema[-1]), None, True, True


def _btc_ema_filter_state(
    btc_h4_closed: Any | None,
    ema_config: int | tuple[int, int] | None,
    direction: str,
    signal_close_time_ms: int,
) -> tuple[float | None, float | None, bool, bool, int | None, float | None, str]:
    """Evaluate the mandatory BTC H4 dual-EMA gate at the signal's close time.

    The BTC history must contain completed H4 candles only. The selected
    candle uses the same timestamp convention as the altcoin H4 filter.
    Single-EMA and OFF configurations cannot define a fast/slow pair, so the
    BTC gate remains closed until /EMA FAST SLOW is configured.
    """
    selected = normalize_ema_filter_length(ema_config)
    if not isinstance(selected, tuple):
        return None, None, False, False, None, None, "BTC_EMA_REQUIRES_DUAL_EMA"
    if btc_h4_closed is None:
        return None, None, False, False, None, None, "BTC_H4_DATA_UNAVAILABLE"
    try:
        btc_ts, _bo, _bh, _bl, btc_close, _bv = _extract_columns(btc_h4_closed)
    except (TypeError, ValueError, IndexError):
        return None, None, False, False, None, None, "BTC_H4_DATA_INVALID"
    # Select the latest fully closed BTC H4 candle at the M15 signal close.
    h4_index = int(np.searchsorted(
        btc_ts,
        int(signal_close_time_ms) - TIMEFRAME_MS["H4"],
        side="right",
    ) - 1)
    if h4_index < 0 or h4_index >= len(btc_close):
        return None, None, False, False, None, None, "BTC_H4_CANDLE_NOT_READY"
    expected_h4_open = (
        (int(signal_close_time_ms) // TIMEFRAME_MS["H4"]) * TIMEFRAME_MS["H4"]
        - TIMEFRAME_MS["H4"]
    )
    if int(btc_ts[h4_index]) != expected_h4_open:
        return (
            None, None, False, False, int(btc_ts[h4_index]),
            float(btc_close[h4_index]), "BTC_H4_CANDLE_STALE",
        )
    fast_value, slow_value, ready, _ = _ema_pair_from_config(
        btc_close[:h4_index + 1], selected
    )
    reference_close = float(btc_close[h4_index])
    if not ready or fast_value is None or slow_value is None:
        return None, None, False, False, int(btc_ts[h4_index]), reference_close, "BTC_H4_EMA_NOT_READY"
    side = str(direction).upper()
    if side == "LONG":
        passed = bool(fast_value > slow_value)
    elif side == "SHORT":
        passed = bool(fast_value < slow_value)
    else:
        passed = False
    if passed:
        reason = "OK"
    elif fast_value == slow_value:
        reason = "BTC_H4_EMA_FAST_EQUALS_SLOW"
    else:
        reason = "BTC_H4_EMA_DIRECTION_NOT_ALIGNED"
    return (
        float(fast_value), float(slow_value), True, bool(passed),
        int(btc_ts[h4_index]), reference_close, reason,
    )


H1_MS = 3_600_000


def h1_ema_filter_state(
    h1_closed: Any | None,
    ema_config: int | tuple[int, int] | None,
    direction: str,
    signal_close_time_ms: int,
) -> dict[str, Any]:
    """Directional EMA gate on the latest fully closed H1 candle at signal close.

    Same rule as the H4 filter, using the same /EMA periods:
    dual  -> LONG only if fast > slow, SHORT only if fast < slow;
    single-> LONG only if H1 close > EMA, SHORT only if H1 close < EMA;
    OFF   -> always passes. `h1_closed` must contain completed H1 candles only.
    """
    selected = normalize_ema_filter_length(ema_config)
    out: dict[str, Any] = {
        "h1_ema_checked": True,
        "h1_ema_filter_length": list(selected) if isinstance(selected, tuple) else selected,
        "h1_ema_filter_value": None, "h1_ema_filter_slow_value": None,
        "h1_ema_filter_ready": False, "h1_ema_filter_passed": False,
        "h1_ema_open_time_ms": None, "h1_ema_reference_close": None,
        "h1_ema_filter_reason": "H1_DATA_UNAVAILABLE",
    }
    if selected is None:
        out.update(h1_ema_filter_ready=True, h1_ema_filter_passed=True, h1_ema_filter_reason="OK")
        return out
    if h1_closed is None:
        return out
    try:
        ts, _o, _h, _l, close, _v = _extract_columns(h1_closed)
    except (TypeError, ValueError, IndexError):
        out["h1_ema_filter_reason"] = "H1_DATA_INVALID"
        return out
    idx = int(np.searchsorted(ts, int(signal_close_time_ms) - H1_MS, side="right") - 1)
    if idx < 0 or idx >= len(close):
        out["h1_ema_filter_reason"] = "H1_CANDLE_NOT_READY"
        return out
    expected_open = (int(signal_close_time_ms) // H1_MS) * H1_MS - H1_MS
    out["h1_ema_open_time_ms"] = int(ts[idx])
    out["h1_ema_reference_close"] = float(close[idx])
    if int(ts[idx]) != expected_open:
        out["h1_ema_filter_reason"] = "H1_CANDLE_STALE"
        return out
    fast, slow, ready, _ = _ema_pair_from_config(close[:idx + 1], selected)
    if not ready or fast is None or (isinstance(selected, tuple) and slow is None):
        out["h1_ema_filter_reason"] = "H1_EMA_NOT_READY"
        return out
    ref = float(close[idx])
    side = str(direction).upper()
    if isinstance(selected, tuple):
        passed = (fast > slow) if side == "LONG" else (fast < slow) if side == "SHORT" else False
    else:
        passed = (ref > fast) if side == "LONG" else (ref < fast) if side == "SHORT" else False
    out.update(
        h1_ema_filter_value=float(fast),
        h1_ema_filter_slow_value=(float(slow) if slow is not None else None),
        h1_ema_filter_ready=True, h1_ema_filter_passed=bool(passed),
        h1_ema_filter_reason="OK" if passed else "H1_EMA_DIRECTION_NOT_ALIGNED",
    )
    return out



def detect_backtest_signal(
    m15_with_forming: Any,
    h4_closed: Any,
    *,
    symbol: str,
    trend_length: int = DEFAULT_TREND_LENGTH,
    ema_filter_length: int | tuple[int, int] | None = DEFAULT_EMA_FILTER_LENGTH,
    supertrend_atr_length: int = SUPERTREND_ATR_LENGTH,
    supertrend_factor: float = SUPERTREND_FACTOR,
    rr_target: float | None = None,
    rr_min: float = RR_MIN,
    rr_max: float = RR_MAX,
    btc_h4_closed: Any | None = None,
    liquidity_m5_closed: Any | None = None,
    liquidity_h1_closed: Any | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Detect a confirmed M15 flip and prepare its next-open entry.

    `m15_with_forming` contains closed M15 candles plus one current forming row.
    Both `h4_closed` and `btc_h4_closed` contain completed H4 candles only.
    The altcoin and BTC H4 samples are aligned to the same M15 signal-close time.
    The BTC fast/slow EMA gate is mandatory and uses the /EMA dual periods.

    When ``diagnostics`` is supplied, it is cleared and populated with a stable
    ``reason`` code. This does not change the legacy return value or signal math.
    """
    if diagnostics is not None:
        diagnostics.clear()

    def reject(reason: str) -> None:
        if diagnostics is not None:
            diagnostics["reason"] = reason
        return None

    length = normalize_trend_length(trend_length)
    filter_config = normalize_ema_filter_length(ema_filter_length)
    supertrend_atr_length = normalize_supertrend_atr_length(supertrend_atr_length)
    supertrend_factor = normalize_supertrend_factor(supertrend_factor)
    # rr_target is retained as a backward-compatible alias for older callers.
    if rr_target is not None and rr_min == RR_MIN:
        rr_min = rr_target
    rr_min, rr_max = normalize_rr_range(rr_min, rr_max)
    mt, mo, mh, ml, mc, _mv = _extract_columns(m15_with_forming)
    ht, ho, hh, hl, hc, _hv = _extract_columns(h4_closed)
    if len(mt) < max(12, length + 8):
        return reject("M15_HISTORY_TOO_SHORT")
    if len(ht) < 3:
        return reject("H4_HISTORY_TOO_SHORT")
    if len(mt) < 2:
        return reject("M15_HISTORY_TOO_SHORT")
    # Verify that the last M15 row really is the immediately following entry bar.
    signal_open_ms = int(mt[-2])
    signal_close_ms = signal_open_ms + 900_000
    entry_open_ms = int(mt[-1])
    entry_close_ms = entry_open_ms + 900_000
    if entry_open_ms != signal_close_ms:
        return reject("M15_ENTRY_CANDLE_MISMATCH")
    now_ms = int(__import__("time").time() * 1000)
    if not (entry_open_ms <= now_ms < entry_close_ms):
        return reject("M15_ENTRY_WINDOW_EXPIRED")

    closed_close = mc[:-1]
    closed_high = mh[:-1]
    closed_low = ml[:-1]
    events, ema1, ema2 = _backtest_volumatic_events(closed_close, length)
    signal_index = len(events) - 1
    code = int(events[signal_index])
    if code == 0:
        return reject("NO_NEW_BUBBLE")

    # H4 EMA filter: latest fully closed H4 candle at this M15 signal close.
    h4_index = int(np.searchsorted(ht, signal_close_ms - 14_400_000, side="right") - 1)
    if h4_index < 0 or h4_index >= len(hc):
        return reject("H4_CANDLE_NOT_READY")
    h4_closes = hc[:h4_index + 1]
    fast_value, slow_value, filter_ready, _ = _ema_pair_from_config(h4_closes, filter_config)
    direction = "LONG" if code == 1 else "SHORT"
    signal_close = float(closed_close[-1])
    h4_reference_close = float(hc[h4_index])
    if filter_config is None:
        filter_passed = True
    elif not filter_ready or fast_value is None:
        filter_passed = False
    elif isinstance(filter_config, tuple):
        filter_passed = bool(fast_value > slow_value) if direction == "LONG" else bool(fast_value < slow_value)
    else:
        filter_passed = bool(h4_reference_close > fast_value) if direction == "LONG" else bool(h4_reference_close < fast_value)

    (
        btc_fast_value, btc_slow_value, btc_filter_ready, btc_filter_passed,
        btc_h4_open_time_ms, btc_h4_reference_close, btc_filter_reason,
    ) = _btc_ema_filter_state(
        btc_h4_closed, filter_config, direction, signal_close_ms
    )

    st_line, st_direction = _backtest_supertrend(
        closed_high, closed_low, closed_close,
        int(supertrend_atr_length), float(supertrend_factor),
    )
    stop = float(st_line[-1]) if len(st_line) else float("nan")
    entry = float(mo[-1])
    if not (np.isfinite(stop) and np.isfinite(entry) and entry > 0):
        return reject("SUPERTREND_INVALID")
    protective = stop < entry if direction == "LONG" else stop > entry
    if not protective:
        return reject("SUPERTREND_NOT_PROTECTIVE")
    risk = abs(entry - stop)
    if not np.isfinite(risk) or risk <= max(1e-12, entry * 1e-12):
        return reject("INVALID_RISK")
    side = 1 if direction == "LONG" else -1
    base_rr = float(rr_min)
    target = entry + side * base_rr * risk
    target_source = "RR_MIN_BASE"
    target_rr = base_rr
    liquidity_pool_price = None

    # Build liquidity candidates independently on M5, M15, H1 and H4.
    # The current/forming M15 entry candle is excluded, and every other
    # timeframe is cut at this M15 signal close to prevent look-ahead.
    liquidity_m15_closed = {
        "t": mt[:-1], "o": mo[:-1], "h": mh[:-1], "l": ml[:-1],
        "c": mc[:-1], "v": _mv[:-1],
    }
    pool_price, pool_rr, pool_timeframe = _volume_liquidity_target_multi(
        {
            "M5": liquidity_m5_closed,
            "M15": liquidity_m15_closed,
            "H1": liquidity_h1_closed,
            "H4": h4_closed,
        },
        signal_close_ms, side, entry, risk, rr_min, rr_max,
    )
    if pool_price is not None and pool_rr is not None and rr_min <= pool_rr <= rr_max:
        target = float(pool_price)
        target_source = "VOLUME_LIQUIDITY"
        target_rr = float(pool_rr)
        liquidity_pool_price = float(pool_price)

    if not np.isfinite(target) or target <= 0:
        return reject("INVALID_TARGET")

    # Backtest.py's bubble event occurs on this closed M15 index; EMA1[i-1]
    # is retained only as a visual/debug reference, not as the entry price.
    bubble_price = float(ema1[-2]) if len(ema1) >= 2 and np.isfinite(ema1[-2]) else signal_close
    atr_for_record = _backtest_atr(closed_high, closed_low, closed_close, int(supertrend_atr_length))[-1]
    selected_meta = list(filter_config) if isinstance(filter_config, tuple) else filter_config
    if diagnostics is not None:
        diagnostics["reason"] = "OK"
    return {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "signal_mode": "CONFIRMED_M15_NEXT_OPEN",
        "symbol": str(symbol).upper(),
        "timeframe": "M15",
        "ema_timeframe": "H4",
        "signal": "BLUE" if code == 1 else "RED",
        "direction": direction,
        "signal_index": int(signal_index),
        "signal_open_time_ms": signal_open_ms,
        "signal_close_time_ms": signal_close_ms,
        "bubble_visual_time_ms": signal_open_ms,
        "bubble_price": bubble_price,
        "signal_atr": float(atr_for_record) if np.isfinite(atr_for_record) else None,
        "close_price": signal_close,
        "signal_close_price": signal_close,
        "entry_price": entry,
        "limit_price": entry,
        "limit_price_source": "NEXT_M15_OPEN",
        "entry_candle_open_time_ms": entry_open_ms,
        "entry_candle_close_time_ms": entry_close_ms,
        "reference_sl": stop,
        "stop_loss": stop,
        "take_profit": target,
        "take_profit_source": target_source,
        "take_profit_rr": target_rr,
        "rr_min": rr_min,
        "rr_max": rr_max,
        "liquidity_pool_price": liquidity_pool_price,
        "liquidity_pool_rr": pool_rr if target_source == "VOLUME_LIQUIDITY" else None,
        "liquidity_pool_timeframe": pool_timeframe if target_source == "VOLUME_LIQUIDITY" else None,
        "liquidity_timeframes": list(LIQUIDITY_TIMEFRAMES),
        "initial_risk": risk,
        "rr_target": base_rr,
        "supertrend_line": stop,
        "supertrend_direction": int(st_direction[-1]) if len(st_direction) else 0,
        "supertrend_atr_length": int(supertrend_atr_length),
        "supertrend_factor": float(supertrend_factor),
        "ema_filter_length": selected_meta,
        "ema_filter_mode": "DUAL" if isinstance(filter_config, tuple) else ("SINGLE" if filter_config is not None else "OFF"),
        "ema_filter_value": fast_value,
        "ema_filter_slow_value": slow_value,
        "ema_reference_close": h4_reference_close,
        "ema_filter_passed": bool(filter_passed),
        "ema_filter_ready": bool(filter_ready),
        "ema_h4_open_time_ms": int(ht[h4_index]),
        "btc_ema_filter_length": list(filter_config) if isinstance(filter_config, tuple) else None,
        "btc_ema_fast_value": btc_fast_value,
        "btc_ema_slow_value": btc_slow_value,
        "btc_ema_filter_passed": bool(btc_filter_passed),
        "btc_ema_filter_ready": bool(btc_filter_ready),
        "btc_ema_filter_reason": btc_filter_reason,
        "btc_ema_reference_close": btc_h4_reference_close,
        "btc_ema_h4_open_time_ms": btc_h4_open_time_ms,
        "trend_length": length,
        "repaint_risk": False,
    }


# ---------------------------------------------------------------------------
# Baseline v3.0.0: LEN100 + H4/H1 EMA 9/21 + directional M15 EMA50/100
# + M15-only nearest Volume Liquidity pool + M15 bubble/sideways forced exits.
# The backtest(2).py implementation is the source of truth for numeric parity.
# ---------------------------------------------------------------------------

def nearest_m15_liquidity_target(
    liquidity: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: int,
    side: int,
    entry: float,
    risk: float,
    rr_min: float = 3.0,
    rr_max: float = 5.0,
) -> tuple[float | None, float | None]:
    """Choose the nearest valid, unmitigated M15 pool in the RR interval.

    This matches the latest backtest's `liquidity_target`: candidate levels
    are ordered ascending by level*side, and later candle bodies may mitigate
    a pool. Do not use the legacy helper which deliberately selected farthest.
    """
    start, hlc3, body_max, body_min, volume = liquidity
    i = int(index)
    direction = int(side)
    if direction not in (-1, 1) or i < 0 or i >= len(hlc3):
        return None, None
    if not (np.isfinite(entry) and np.isfinite(risk) and entry > 0 and risk > 0):
        return None, None
    segment_start = int(start[i])
    segment_volume = np.asarray(volume[segment_start:i + 1], dtype=np.float64)
    segment_levels = np.asarray(hlc3[segment_start:i + 1], dtype=np.float64)
    if segment_volume.size == 0 or not np.all(np.isfinite(segment_volume)):
        return None, None
    max_volume = float(np.max(segment_volume))
    if not max_volume > 0:
        return None, None
    near = float(entry) + direction * float(rr_min) * float(risk)
    far = float(entry) + direction * float(rr_max) * float(risk)
    if direction > 0:
        in_range = (segment_levels >= near) & (segment_levels <= far)
    else:
        in_range = (segment_levels <= near) & (segment_levels >= far)
    candidates = np.flatnonzero(in_range & (segment_volume / max_volume > LIQ_VOL_CUTOFF))
    if candidates.size == 0:
        return None, None
    for offset in candidates[np.argsort(segment_levels[candidates] * direction, kind="stable")]:
        pool = float(segment_levels[offset])
        future = slice(segment_start + int(offset) + 1, i + 1)
        mitigated = np.any(
            (body_min[future] <= pool) & (body_max[future] >= pool)
        )
        if not mitigated:
            rr = ((pool - float(entry)) * direction) / float(risk)
            return pool, float(rr)
    return None, None


def detect_distance_filter_signal(
    m15_with_forming: Any,
    h4_closed: Any,
    *,
    symbol: str,
    btc_h4_closed: Any | None,
    trend_length: int = DEFAULT_TREND_LENGTH,
    supertrend_atr_length: int = 14,
    supertrend_factor: float = 2.5,
    rr_min: float = 3.0,
    rr_max: float = 5.0,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Detect one confirmed M15 bubble under the backtest(2).py baseline.

    H1 is intentionally excluded here so the caller can defer its H1 REST
    request until a genuine M15 + H4 + BTC + M15-distance candidate exists.
    The returned signal must subsequently pass ``h1_ema_filter_state`` with
    EMA 9/21 before it is dispatched.
    """
    if diagnostics is not None:
        diagnostics.clear()

    def reject(reason: str):
        if diagnostics is not None:
            diagnostics["reason"] = reason
        return None

    try:
        length = normalize_trend_length(trend_length)
        st_length = normalize_supertrend_atr_length(supertrend_atr_length)
        st_factor = normalize_supertrend_factor(supertrend_factor)
        rr_low, rr_high = normalize_rr_range(rr_min, rr_max)
        mt, mo, mh, ml, mc, mv = _extract_columns(m15_with_forming)
        ht, _ho, _hh, _hl, hc, _hv = _extract_columns(h4_closed)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        return reject(f"INVALID_INPUT:{str(exc)[:100]}")

    min_m15 = max(length + 8, st_length + 1, M15_DISTANCE_EMA_SLOW + 1, 12)
    if len(mt) < min_m15 or len(ht) < 21:
        return reject("HISTORY_TOO_SHORT")
    if len(mt) < 2:
        return reject("M15_HISTORY_TOO_SHORT")

    signal_open_ms = int(mt[-2])
    signal_close_ms = signal_open_ms + TIMEFRAME_MS["M15"]
    entry_open_ms = int(mt[-1])
    entry_close_ms = entry_open_ms + TIMEFRAME_MS["M15"]
    if entry_open_ms != signal_close_ms:
        return reject("M15_ENTRY_CANDLE_MISMATCH")
    now_ms = int(__import__("time").time() * 1000)
    if not (entry_open_ms <= now_ms < entry_close_ms):
        return reject("M15_ENTRY_WINDOW_EXPIRED")

    # All calculations below are based on completed M15 candles only.
    closed_o, closed_h = mo[:-1], mh[:-1]
    closed_l, closed_c, closed_v = ml[:-1], mc[:-1], mv[:-1]
    events, ema1, _ema2 = _backtest_volumatic_events(closed_c, length)
    code = int(events[-1])
    if code == 0:
        return reject("NO_NEW_BUBBLE")
    direction = "LONG" if code > 0 else "SHORT"
    side = 1 if code > 0 else -1

    # H4 ALT: exact last fully-closed candle known at M15 signal close.
    h4_index = int(np.searchsorted(ht, signal_close_ms - TIMEFRAME_MS["H4"], side="right") - 1)
    if h4_index < 0 or h4_index >= len(hc):
        return reject("H4_CANDLE_NOT_READY")
    expected_h4_open = (signal_close_ms // TIMEFRAME_MS["H4"]) * TIMEFRAME_MS["H4"] - TIMEFRAME_MS["H4"]
    if int(ht[h4_index]) != expected_h4_open:
        return reject("H4_CANDLE_STALE")
    h4_fast, h4_slow, h4_ready, _ = _ema_pair_from_config(
        hc[:h4_index + 1], (H4_H1_EMA_FAST, H4_H1_EMA_SLOW)
    )
    if not h4_ready or h4_fast is None or h4_slow is None:
        return reject("H4_EMA_NOT_READY")
    h4_passed = h4_fast > h4_slow if side > 0 else h4_fast < h4_slow
    if not h4_passed:
        return reject("H4_EMA_DIRECTION_NOT_ALIGNED")

    btc = _btc_ema_filter_state(
        btc_h4_closed, (H4_H1_EMA_FAST, H4_H1_EMA_SLOW), direction, signal_close_ms
    )
    btc_fast, btc_slow, btc_ready, btc_passed, btc_open, btc_close, btc_reason = btc
    if not btc_ready or btc_fast is None or btc_slow is None:
        return reject(btc_reason or "BTC_H4_EMA_NOT_READY")
    if not btc_passed:
        return reject(btc_reason or "BTC_H4_EMA_DIRECTION_NOT_ALIGNED")

    # This signed distance is intentionally copied from backtest(2).py:
    # side * ((EMA50-EMA100)/EMA100*100) >= 0.075.
    # The prose document describes abs(distance); those two definitions differ.
    ema50 = _backtest_smooth(closed_c, M15_DISTANCE_EMA_FAST, 2.0 / (M15_DISTANCE_EMA_FAST + 1.0))
    ema100 = _backtest_smooth(closed_c, M15_DISTANCE_EMA_SLOW, 2.0 / (M15_DISTANCE_EMA_SLOW + 1.0))
    if not (len(ema50) and np.isfinite(ema50[-1]) and np.isfinite(ema100[-1]) and ema100[-1] != 0):
        return reject("M15_EMA_DISTANCE_NOT_READY")
    signed_distance = float((ema50[-1] - ema100[-1]) / ema100[-1] * 100.0)
    absolute_distance = abs(signed_distance)
    directional_distance = signed_distance * side
    if directional_distance < M15_DISTANCE_THRESHOLD_PCT:
        return reject("M15_EMA_DISTANCE_FILTER_BLOCKED")

    st_line, st_direction = _backtest_supertrend(
        closed_h, closed_l, closed_c, st_length, st_factor
    )
    stop = float(st_line[-1]) if len(st_line) else float("nan")
    entry = float(mo[-1])
    if not (np.isfinite(stop) and np.isfinite(entry) and entry > 0):
        return reject("SUPERTREND_INVALID")
    if not (stop < entry if side > 0 else stop > entry):
        return reject("SUPERTREND_NOT_PROTECTIVE")
    risk = abs(entry - stop)
    if not np.isfinite(risk) or risk <= max(1e-12, entry * 1e-12):
        return reject("INVALID_RISK")

    target = entry + side * rr_low * risk
    target_source = "RR_MIN_BASE"
    target_rr = rr_low
    liquidity_pool_price = None
    liquidity_pool_rr = None
    liquidity = _volume_liquidity_state(closed_o, closed_h, closed_l, closed_c, closed_v)
    pool, pool_rr = nearest_m15_liquidity_target(
        liquidity, len(closed_c) - 1, side, entry, risk, rr_low, rr_high
    )
    if pool is not None and pool_rr is not None and rr_low <= pool_rr <= rr_high:
        target = float(pool)
        target_source = "VOLUME_LIQUIDITY"
        target_rr = float(pool_rr)
        liquidity_pool_price = float(pool)
        liquidity_pool_rr = float(pool_rr)
    if not (np.isfinite(target) and target > 0):
        return reject("INVALID_TARGET")

    bubble_price = float(ema1[-2]) if len(ema1) >= 2 and np.isfinite(ema1[-2]) else float(mc[-1])
    if diagnostics is not None:
        diagnostics["reason"] = "OK"
    return {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "signal_mode": "CONFIRMED_M15_NEXT_OPEN",
        "symbol": str(symbol).upper(),
        "timeframe": "M15",
        "ema_timeframe": "H4",
        "signal": "BLUE" if side > 0 else "RED",
        "direction": direction,
        "signal_index": len(closed_c) - 1,
        "signal_open_time_ms": signal_open_ms,
        "signal_close_time_ms": signal_close_ms,
        "bubble_visual_time_ms": signal_open_ms,
        "bubble_price": bubble_price,
        "signal_atr": None,
        "close_price": float(closed_c[-1]),
        "signal_close_price": float(closed_c[-1]),
        "entry_price": entry,
        "limit_price": entry,
        "limit_price_source": "NEXT_M15_OPEN",
        "entry_candle_open_time_ms": entry_open_ms,
        "entry_candle_close_time_ms": entry_close_ms,
        "reference_sl": stop,
        "stop_loss": stop,
        "take_profit": target,
        "take_profit_source": target_source,
        "take_profit_rr": target_rr,
        "rr_min": rr_low,
        "rr_max": rr_high,
        "liquidity_pool_price": liquidity_pool_price,
        "liquidity_pool_rr": liquidity_pool_rr,
        "liquidity_pool_timeframe": "M15" if liquidity_pool_price is not None else None,
        "liquidity_timeframes": ["M15"],
        "initial_risk": risk,
        "rr_target": rr_low,
        "supertrend_line": stop,
        "supertrend_direction": int(st_direction[-1]) if len(st_direction) else 0,
        "supertrend_atr_length": st_length,
        "supertrend_factor": st_factor,
        "ema_filter_length": [H4_H1_EMA_FAST, H4_H1_EMA_SLOW],
        "ema_filter_mode": "DUAL",
        "ema_filter_value": h4_fast,
        "ema_filter_slow_value": h4_slow,
        "ema_reference_close": float(hc[h4_index]),
        "ema_filter_passed": True,
        "ema_filter_ready": True,
        "ema_h4_open_time_ms": int(ht[h4_index]),
        "btc_ema_filter_length": [H4_H1_EMA_FAST, H4_H1_EMA_SLOW],
        "btc_ema_fast_value": btc_fast,
        "btc_ema_slow_value": btc_slow,
        "btc_ema_filter_passed": True,
        "btc_ema_filter_ready": True,
        "btc_ema_filter_reason": "OK",
        "btc_ema_reference_close": btc_close,
        "btc_ema_h4_open_time_ms": btc_open,
        "m15_ema50_value": float(ema50[-1]),
        "m15_ema100_value": float(ema100[-1]),
        "m15_ema_distance_pct": absolute_distance,
        "m15_ema_distance_signed_pct": signed_distance,
        "m15_ema_distance_directional_pct": directional_distance,
        "m15_ema_distance_threshold_pct": M15_DISTANCE_THRESHOLD_PCT,
        "m15_ema_distance_passed": True,
        "trend_length": length,
        "repaint_risk": False,
    }


def prepare_m15_distance_state(candles: Any) -> dict[str, Any] | None:
    """Seed incremental M15 EMA50/100 distance from completed candles."""
    try:
        timestamps, _o, _h, _l, closes, _v = _extract_columns(candles)
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if len(closes) < M15_DISTANCE_EMA_SLOW:
        return None
    fast = ema_sma_seeded(closes, M15_DISTANCE_EMA_FAST)
    slow = ema_sma_seeded(closes, M15_DISTANCE_EMA_SLOW)
    if not (np.isfinite(fast[-1]) and np.isfinite(slow[-1]) and slow[-1] != 0):
        return None
    return {
        "last_candle_open_time_ms": int(timestamps[-1]),
        "ema50": float(fast[-1]),
        "ema100": float(slow[-1]),
    }


def advance_m15_distance_state(
    state: Mapping[str, Any], *, open_time_ms: int, close_price: float,
    interval_ms: int = 900_000,
) -> tuple[dict[str, Any] | None, float | None, float | None]:
    """Advance one contiguous closed M15 candle; return (state,signed,absolute)."""
    try:
        previous_open = int(state.get("last_candle_open_time_ms") or 0)
        fast = float(state.get("ema50"))
        slow = float(state.get("ema100"))
        current_open = int(open_time_ms)
        close = float(close_price)
    except (TypeError, ValueError, OverflowError):
        return None, None, None
    if current_open <= previous_open:
        return dict(state), None, None
    if (
        previous_open <= 0 or current_open != previous_open + int(interval_ms)
        or not np.isfinite(fast) or not np.isfinite(slow) or slow == 0
        or not np.isfinite(close) or close <= 0
    ):
        return None, None, None
    af = 2.0 / (M15_DISTANCE_EMA_FAST + 1.0)
    ass = 2.0 / (M15_DISTANCE_EMA_SLOW + 1.0)
    fast += af * (close - fast)
    slow += ass * (close - slow)
    if not np.isfinite(slow) or slow == 0:
        return None, None, None
    signed = float((fast - slow) / slow * 100.0)
    next_state = {
        "last_candle_open_time_ms": current_open,
        "ema50": float(fast),
        "ema100": float(slow),
    }
    return next_state, signed, abs(signed)


def find_m15_forced_exit(
    candles: Any, *, direction: str, filled_at_ms: int,
    trend_length: int = 100, threshold_pct: float = 0.075,
) -> dict[str, Any] | None:
    """Find the earliest confirmed M15 opposite-bubble/sideways exit after fill.

    Bubble wins ties, matching backtest(2).py's forced-exit array ordering.
    The exit price is the completed M15 candle close.
    """
    try:
        ts, _o, _h, _l, close, _v = _extract_columns(candles)
        length = normalize_trend_length(trend_length)
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    if len(close) < max(length + 8, M15_DISTANCE_EMA_SLOW):
        return None
    side = 1 if str(direction).upper() == "LONG" else -1 if str(direction).upper() == "SHORT" else 0
    if side == 0:
        return None
    # Pre-v4 positions keep the original SMA-seeded Volumatic series.
    events, _ema1, _ema2 = _backtest_volumatic_events_legacy(close, length)
    ema_fast = ema_sma_seeded(close, M15_DISTANCE_EMA_FAST)
    ema_slow = ema_sma_seeded(close, M15_DISTANCE_EMA_SLOW)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = (ema_fast - ema_slow) / ema_slow * 100.0
    eligible = (ts + TIMEFRAME_MS["M15"]) > int(filled_at_ms)
    valid = eligible & np.isfinite(dist)
    opposite = valid & (events * side < 0)
    sideways = valid & ((dist * side) < float(threshold_pct))
    indices = np.flatnonzero(opposite | sideways)
    if not indices.size:
        return None
    i = int(indices[0])
    # Opposite bubble first for exact same-candle ties.
    reason = "OPPOSITE_BUBBLE_M15" if opposite[i] else "SIDEWAYS_EXIT_M15"
    return {
        "reason": reason,
        "open_time_ms": int(ts[i]),
        "close_time_ms": int(ts[i] + TIMEFRAME_MS["M15"]),
        "close_price": float(close[i]),
        "signed_distance_pct": float(dist[i]) if np.isfinite(dist[i]) else None,
        "absolute_distance_pct": abs(float(dist[i])) if np.isfinite(dist[i]) else None,
    }


# ---------------------------------------------------------------------------
# Strategy v4.0.0: H4 trend gate + M15 Volumatic visual-marker retest entry.
# Pine source: combined Supertrend / Volumatic / EMA indicator supplied by user.
# The visual Volumatic marker is plotted with offset=-1; it is therefore anchored
# to the candle immediately BEFORE the bar that confirms the trend flip.
# ---------------------------------------------------------------------------

def calculate_supertrend(
    candles: Any, *, atr_length: int, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    """TradingView ta.supertrend-compatible line and direction arrays."""
    _ts, _o, high, low, close, _v = _extract_columns(candles)
    return _backtest_supertrend(
        high, low, close, int(atr_length), float(factor)
    )


def calculate_ema_tv(values: Any, length: int) -> np.ndarray:
    """TradingView ta.ema recursion, seeded from the first valid source value."""
    return _ema_tv(np.asarray(values, dtype=np.float64), int(length))


def classify_h4_trend(close_price: Any, supertrend_price: Any, ema100_price: Any) -> str:
    """Classify H4 trend using the strict three-price ordering shared by ALT/BTC.

    BULLISH: EMA100 < SuperTrend < candle close.
    BEARISH: candle close < SuperTrend < EMA100.
    Every other arrangement, including equality, is CONSOLIDATION.

    This deliberately preserves both parts of the rule: SuperTrend must be on
    the correct side of close (trend direction), and SuperTrend must also be
    on the correct side of EMA100 (EMA trend-zone confirmation).
    """
    try:
        close_value, st_value, ema_value = map(
            float, (close_price, supertrend_price, ema100_price)
        )
    except (TypeError, ValueError, OverflowError):
        return "CONSOLIDATION"
    if not all(np.isfinite(value) and value > 0 for value in (close_value, st_value, ema_value)):
        return "CONSOLIDATION"
    if ema_value < st_value < close_value:
        return "BULLISH"
    if close_value < st_value < ema_value:
        return "BEARISH"
    return "CONSOLIDATION"


def _h4_trend_snapshot(
    candles: Any, confirmation_close_ms: int,
) -> dict[str, Any] | None:
    """Return the H4 ST10/EMA100 trend from the latest fully closed H4 bar.

    The selected bar must be the exact H4 candle known at the M15
    confirmation close. This prevents both forming-candle use and look-ahead.
    """
    try:
        ts, _o, high, low, close, _v = _extract_columns(candles)
    except (TypeError, ValueError, IndexError):
        return None
    h4_ms = int(TIMEFRAME_MS["H4"])
    expected_open_ms = (int(confirmation_close_ms) // h4_ms) * h4_ms - h4_ms
    h4_index = int(np.searchsorted(ts, expected_open_ms, side="right") - 1)
    if (
        h4_index < H4_EMA_LENGTH - 1
        or h4_index >= len(close)
        or int(ts[h4_index]) != expected_open_ms
    ):
        return None
    prefix_close = close[:h4_index + 1]
    ema = calculate_ema_tv(prefix_close, H4_EMA_LENGTH)
    st, _direction = _backtest_supertrend(
        high[:h4_index + 1], low[:h4_index + 1], prefix_close,
        H4_SUPERTREND_ATR_LENGTH, H4_SUPERTREND_FACTOR,
    )
    close_value = float(prefix_close[-1])
    ema_value = float(ema[-1]) if len(ema) else float("nan")
    st_value = float(st[-1]) if len(st) else float("nan")
    if not all(np.isfinite(x) and x > 0 for x in (close_value, ema_value, st_value)):
        return None
    # One canonical strict classifier is used for both the ALT and BTC H4 gates.
    trend = classify_h4_trend(close_value, st_value, ema_value)
    return {
        "trend": trend,
        "open_time_ms": int(ts[h4_index]),
        "close": close_value,
        "supertrend": st_value,
        "ema100": ema_value,
    }


def h1_ema_gate(direction: str, h1_closed: Any) -> tuple[bool, float, float]:
    """Closed H1 EMA9 vs EMA21 of the alt: LONG needs fast > slow, SHORT fast < slow. Returns (ok, fast, slow)."""
    try:
        close = np.asarray(_extract_columns(h1_closed)[4], dtype=np.float64)
    except Exception:
        return False, float("nan"), float("nan")
    if len(close) < H1_EMA_SLOW + 30:
        return False, float("nan"), float("nan")
    fast = float(calculate_ema_tv(close, H1_EMA_FAST)[-1])
    slow = float(calculate_ema_tv(close, H1_EMA_SLOW)[-1])
    if not (np.isfinite(fast) and np.isfinite(slow) and fast > 0 and slow > 0):
        return False, fast, slow
    return (fast > slow if str(direction).upper() == "LONG" else fast < slow), fast, slow


def detect_new_strategy_signal(
    m15_with_forming: Any,
    h4_closed: Any,
    *,
    symbol: str,
    trend_length: int = DEFAULT_TREND_LENGTH,
    btc_h4_closed: Any | None = None,
    btc_filter_enabled: bool = True,
) -> dict[str, Any] | None:
    """Evaluate the newest confirmed visual Volumatic marker against H4 trend.

    m15_with_forming contains closed M15 rows plus one forming row. Pine's
    plotshape(offset=-1) puts the marker on signal_index-1, so target entry is
    the close of that visual candle, not the close used to confirm the flip.
    """
    length = normalize_trend_length(trend_length)
    m15 = _extract_columns(m15_with_forming)
    m15_ts, m15_o, m15_h, m15_l, m15_c, m15_v = m15
    h4_ts, h4_o, h4_h, h4_l, h4_c, h4_v = _extract_columns(h4_closed)
    if len(m15_c) < max(12, length + 8) or len(h4_c) < H4_EMA_LENGTH + 10:
        return None

    # Exclude the current, still-forming M15 bar.
    closed_ts = m15_ts[:-1]
    closed_o = m15_o[:-1]
    closed_h = m15_h[:-1]
    closed_l = m15_l[:-1]
    closed_c = m15_c[:-1]
    closed_v = m15_v[:-1]
    if len(closed_c) < 3:
        return None

    # calculate_indicators mirrors the supplied Pine vtTrend expression:
    # ta.ema(EMA-SWMA(close, LEN)[1] < ta.ema(close, LEN)). A transition on
    # bar i is drawn on bar i-1 by plotshape(..., offset=-1).
    indicators = calculate_indicators(
        {
            "t": closed_ts, "o": closed_o, "h": closed_h, "l": closed_l,
            "c": closed_c, "v": closed_v,
        },
        trend_length=length,
        atr_length=ATR_LENGTH,
        ema_filter_length=None,
    )
    signal_index = len(closed_c) - 1
    if signal_index < 2:
        return None
    signal_code = int(indicators["signal"][signal_index])
    if signal_code == 0:
        return None
    bubble_index = signal_index - 1
    direction = "LONG" if signal_code > 0 else "SHORT"
    bubble_open_ms = int(closed_ts[bubble_index])
    confirmation_open_ms = int(closed_ts[signal_index])
    interval_ms = int(TIMEFRAME_MS["M15"])
    if confirmation_open_ms != bubble_open_ms + interval_ms:
        return None

    # M15 entry gate: last closed candle must sit on the signal side of EMA100.
    m15_ema = calculate_ema_tv(closed_c, ENTRY_EMA_LENGTH)
    m15_ema_value = float(m15_ema[-1]) if len(m15_ema) else float("nan")
    m15_close_value = float(closed_c[-1])
    m15_entry_value = float(closed_c[bubble_index])  # limit entry = close candle bubble
    if len(closed_c) < ENTRY_EMA_LENGTH or not all(
        np.isfinite(x) and x > 0 for x in (m15_ema_value, m15_close_value, m15_entry_value)
    ):
        return None
    if direction == "LONG":
        if not (m15_close_value > m15_ema_value and m15_entry_value > m15_ema_value):
            return None
    elif not (m15_close_value < m15_ema_value and m15_entry_value < m15_ema_value):
        return None

    # Altcoin H4 reference must itself have closed by the time the confirming
    # M15 candle closed. Never use a forming H4 candle or future H4 values.
    confirmation_close_ms = confirmation_open_ms + interval_ms
    alt_trend_state = _h4_trend_snapshot(
        {"t": h4_ts, "o": h4_o, "h": h4_h, "l": h4_l, "c": h4_c, "v": h4_v},
        confirmation_close_ms,
    )
    if alt_trend_state is None:
        return None
    trend = str(alt_trend_state["trend"])
    h4_close = float(alt_trend_state["close"])
    h4_st_value = float(alt_trend_state["supertrend"])
    h4_ema_value = float(alt_trend_state["ema100"])
    if trend == "CONSOLIDATION":
        return None
    if (trend == "BEARISH" and direction != "SHORT") or (trend == "BULLISH" and direction != "LONG"):
        return None

    # Optional BTC H4 trend gate. It is deliberately identical to the ALT gate
    # and must agree with both the ALT trend and the M15 bubble direction.
    btc_trend_state: dict[str, Any] | None = None
    if bool(btc_filter_enabled):
        if btc_h4_closed is None:
            return None
        btc_trend_state = _h4_trend_snapshot(btc_h4_closed, confirmation_close_ms)
        if btc_trend_state is None:
            return None
        btc_trend = str(btc_trend_state["trend"])
        if btc_trend != trend:
            return None

    # M15 initial SL is the latest fully closed M15 candle (the confirmation
    # candle), not the visually marked candle. The target entry remains the
    # close of the visual marker candle.
    m15_st, m15_st_direction = _backtest_supertrend(
        closed_h, closed_l, closed_c,
        SUPERTREND_ATR_LENGTH, SUPERTREND_FACTOR,
    )
    stop = float(m15_st[-1]) if len(m15_st) else float("nan")
    entry = float(closed_c[bubble_index])
    if not all(np.isfinite(x) and x > 0 for x in (entry, stop)):
        return None
    protective = stop < entry if direction == "LONG" else stop > entry
    if not protective:
        return None
    risk = abs(entry - stop)
    if risk <= max(1e-12, entry * 1e-12):
        return None

    # Four candles total including the visual-marker candle: bubble candle plus
    # the next three M15 candles. Expiry is the open of candle number five.
    expires_ms = bubble_open_ms + SIGNAL_TRACE_CANDLES * interval_ms
    return {
        "strategy": STRATEGY_NAME,
        "strategy_version": STRATEGY_VERSION,
        "signal_mode": "M15_BUBBLE_CLOSE_RETEST",
        "symbol": str(symbol).upper(),
        "timeframe": "M15",
        "direction": direction,
        "signal": "BLUE" if direction == "LONG" else "RED",
        "trend": trend,
        "trend_timeframe": "H4",
        "trend_h4_open_time_ms": int(alt_trend_state["open_time_ms"]),
        "trend_h4_close": h4_close,
        "trend_h4_supertrend": h4_st_value,
        "trend_h4_ema100": h4_ema_value,
        "trend_h4_supertrend_atr": H4_SUPERTREND_ATR_LENGTH,
        "trend_h4_supertrend_factor": H4_SUPERTREND_FACTOR,
        "trend_h4_ema_length": H4_EMA_LENGTH,
        "m15_entry_ema_length": ENTRY_EMA_LENGTH,
        "m15_entry_ema_value": m15_ema_value,
        "m15_entry_close": m15_close_value,
        "btc_filter_enabled": bool(btc_filter_enabled),
        "btc_trend": (str(btc_trend_state["trend"]) if btc_trend_state is not None else "OFF"),
        "btc_h4_open_time_ms": (int(btc_trend_state["open_time_ms"]) if btc_trend_state is not None else None),
        "btc_h4_close": (float(btc_trend_state["close"]) if btc_trend_state is not None else None),
        "btc_h4_supertrend": (float(btc_trend_state["supertrend"]) if btc_trend_state is not None else None),
        "btc_h4_ema100": (float(btc_trend_state["ema100"]) if btc_trend_state is not None else None),
        "trend_valid": True,
        "bubble_open_time_ms": bubble_open_ms,
        "bubble_close_time_ms": bubble_open_ms + interval_ms,
        "confirmation_open_time_ms": confirmation_open_ms,
        "confirmation_close_time_ms": confirmation_close_ms,
        "signal_open_time_ms": bubble_open_ms,
        "signal_close_time_ms": bubble_open_ms + interval_ms,
        "entry_price": entry,
        "limit_price": entry,
        "close_price": entry,
        "signal_close_price": entry,
        "stop_loss": stop,
        "reference_sl": stop,
        "initial_risk_at_signal": risk,
        "supertrend_line": stop,
        "supertrend_direction": int(m15_st_direction[-1]),
        "supertrend_atr_length": SUPERTREND_ATR_LENGTH,
        "supertrend_factor": SUPERTREND_FACTOR,
        "rr_target": ENTRY_RR,
        "rr_min": ENTRY_RR,
        "rr_max": ENTRY_RR,
        "take_profit": (entry + risk * ENTRY_RR if direction == "LONG" else entry - risk * ENTRY_RR),
        "take_profit_source": "FIXED_RR_2R",
        "take_profit_rr": ENTRY_RR,
        "trend_length": length,
        "expires_at_ms": expires_ms,
        "signal_index": signal_index,
        "bubble_index": bubble_index,
    }
