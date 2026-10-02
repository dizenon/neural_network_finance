"""Time zones, session clock and the trading-day calendar (design §6.2)."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import parse_hhmm
from .constants import TGPTError

__all__ = ["parse_hhmm", "to_utc", "session_clock", "day_grid", "in_window", "last_bar_of_window",
           "label_to_date", "date_to_label", "weekday_of_label"]

EPOCH = pd.Timestamp("1970-01-01")


def to_utc(values, data_tz: str) -> pd.DatetimeIndex:
    """Naive or aware timestamps -> UTC DatetimeIndex. Ambiguous/nonexistent local times become NaT."""
    idx = pd.DatetimeIndex(values)
    if idx.tz is not None:
        return idx.tz_convert("UTC")
    tz = str(data_tz).strip()
    if tz.upper() == "UTC":
        return idx.tz_localize("UTC")
    m = re.fullmatch(r"UTC([+-])(\d{2}):(\d{2})", tz, flags=re.IGNORECASE)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        offset = pd.Timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))
        return (idx - sign * offset).tz_localize("UTC")
    if tz.lower() == "ny_plus_7":
        ny = (idx - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous="NaT",
                                                        nonexistent="NaT")
        return ny.tz_convert("UTC")
    try:
        return idx.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    except Exception as e:  # noqa: BLE001
        raise TGPTError(f"unknown data_tz {data_tz!r}: {e}") from e


def _days(naive: pd.DatetimeIndex) -> np.ndarray:
    return ((naive - EPOCH) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)


def session_clock(ts_utc: pd.DatetimeIndex, calendar: dict):
    """Return (minute, label, keep) arrays. label = trading-day label in days since 1970-01-01."""
    local = pd.DatetimeIndex(ts_utc).tz_convert(calendar["session_tz"])
    minute = (local.hour * 60 + local.minute).to_numpy().astype(np.int64)
    naive = local.tz_localize(None)
    s = parse_hhmm(calendar["day_start"])
    e = parse_hhmm(calendar["day_end"])
    if e <= s:  # wrapping day, e.g. 17:00-17:00
        inside = (minute >= s) | (minute < e)
        label = _days(naive - pd.Timedelta(minutes=s)) + 1
    else:
        inside = (minute >= s) & (minute < e)
        label = _days(naive)
    wd = set(int(x) for x in calendar["trading_weekdays"])
    keep = inside & np.isin(weekday_of_label(label), list(wd))
    return minute.astype(np.int16), label.astype(np.int32), keep


def weekday_of_label(label):
    return (np.asarray(label, dtype=np.int64) + 3) % 7  # 1970-01-01 was a Thursday


def label_to_date(label: int) -> str:
    return str((EPOCH + pd.Timedelta(days=int(label))).date())


def date_to_label(date: str) -> int:
    return int((pd.Timestamp(date) - EPOCH) // pd.Timedelta(days=1))


@lru_cache(maxsize=100000)
def _grid_cached(label: int, tz: str, s: int, e: int, interval_min: int) -> np.ndarray:
    day = EPOCH + pd.Timedelta(days=int(label))
    if e <= s:
        start_local = day - pd.Timedelta(days=1) + pd.Timedelta(minutes=s)
    else:
        start_local = day + pd.Timedelta(minutes=s)
    end_local = day + pd.Timedelta(minutes=e)
    start = start_local.tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
    end = end_local.tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
    step = interval_min * 60
    s0 = int(start.timestamp())
    n = int((int(end.timestamp()) - s0) // step)
    return s0 + step * np.arange(n, dtype=np.int64)


def day_grid(label: int, calendar: dict, interval_min: int) -> np.ndarray:
    """UTC open times (int64 seconds) of every bar of trading day `label`."""
    return _grid_cached(int(label), calendar["session_tz"], parse_hhmm(calendar["day_start"]),
                        parse_hhmm(calendar["day_end"]), int(interval_min))


def in_window(minute, a: int, b: int):
    minute = np.asarray(minute)
    return (minute >= a) & (minute < b)


def last_bar_of_window(minute, a: int, b: int, interval_min: int):
    minute = np.asarray(minute)
    return in_window(minute, a, b) & (minute + interval_min >= b)
