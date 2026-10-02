"""Cleaning, resampling and the regular bar grid (design §6.4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import RAW_INTERVAL_MINUTES, TGPTError
from .timeutil import day_grid, session_clock, weekday_of_label

log = logging.getLogger(__name__)


@dataclass
class Bars:
    ts: np.ndarray          # int64 UTC seconds of bar open
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    spread: np.ndarray
    filled: np.ndarray      # bool
    minute: np.ndarray      # int16 session-clock minute of the bar open
    dow: np.ndarray         # int8 weekday of the trading-day label
    bar_in_day: np.ndarray  # int16
    n_grid: np.ndarray      # int16 calendar length of the bar's day
    day_label: np.ndarray   # int32 days since 1970-01-01
    days: pd.DataFrame      # label, first, n, n_grid, missing_frac, complete, usable

    def __len__(self) -> int:
        return len(self.ts)


def _clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "ts" not in df.columns:
        df["ts"] = pd.to_datetime(df.pop("timestamp"), utc=True)
    for c in ("open", "high", "low", "close", "volume", "spread"):
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    ohlc = df[["open", "high", "low", "close"]].to_numpy()
    ok = np.isfinite(ohlc).all(axis=1) & (ohlc > 0).all(axis=1) & df["ts"].notna().to_numpy()
    df = df[ok]
    hi = df[["open", "high", "low", "close"]].max(axis=1)
    lo = df[["open", "high", "low", "close"]].min(axis=1)
    df["high"], df["low"] = hi, lo
    df = df.sort_values("ts", kind="stable").drop_duplicates("ts", keep="last")
    return df.reset_index(drop=True)


def _resample(df: pd.DataFrame, interval_min: int) -> pd.DataFrame:
    key = df["ts"].dt.floor(f"{interval_min}min")
    g = df.groupby(key, sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "volume": g["volume"].sum(min_count=1), "spread": g["spread"].mean(),
    })
    out.index.name = "ts"
    return out.reset_index()


def prepare_bars(df: pd.DataFrame, spec, live: bool = False) -> Bars:
    """Raw candles (canonical frame with `ts` or `timestamp`) -> regular grid of trading-day bars."""
    df = _clean_rows(df)
    if RAW_INTERVAL_MINUTES[spec.raw_interval] < spec.interval_min:
        df = _resample(df, spec.interval_min)
    if df.empty:
        raise TGPTError("no valid candles")
    ts_idx = pd.DatetimeIndex(df["ts"])
    minute, label, keep = session_clock(ts_idx, spec.calendar)
    if (~keep).sum():
        log.info("dropped %d candles outside the trading calendar", int((~keep).sum()))
    df = df[keep].reset_index(drop=True)
    label = label[keep]
    if df.empty:
        raise TGPTError("no candles inside the trading calendar")
    secs = ((pd.DatetimeIndex(df["ts"]) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
            ).to_numpy().astype(np.int64)

    labels = np.unique(label)
    grids = [day_grid(int(lab), spec.calendar, spec.interval_min) for lab in labels]
    lens = np.array([len(g) for g in grids])
    grid = np.concatenate(grids)
    grid_label = np.repeat(labels, lens)
    grid_bid = np.concatenate([np.arange(k) for k in lens])
    grid_ngrid = np.repeat(lens, lens)
    pos = pd.Index(grid).get_indexer(secs)
    off = pos < 0
    if off.sum():
        log.warning("dropped %d candles that are not on the %s grid", int(off.sum()), spec.interval)
    pos, src = pos[~off], np.flatnonzero(~off)
    if len(pos) == 0:
        raise TGPTError("no candles on the bar grid")

    n = len(grid)
    real = np.zeros(n, dtype=bool)
    real[pos] = True
    cols = {}
    for c in ("open", "high", "low", "close", "volume", "spread"):
        a = np.full(n, np.nan)
        a[pos] = df[c].to_numpy()[src]
        cols[c] = a
    # forward-fill missing bars from the previous real close
    last_real = np.where(real, np.arange(n), -1)
    last_real = np.maximum.accumulate(last_real)
    first_real = int(np.flatnonzero(real)[0])
    end = n
    if live:
        last_label = grid_label[-1]
        in_last = np.flatnonzero(grid_label == last_label)
        real_last = in_last[real[in_last]]
        end = int(real_last[-1]) + 1 if len(real_last) else int(in_last[0])
    fill = ~real
    prev_close = cols["close"][last_real.clip(min=0)]
    prev_spread = pd.Series(cols["spread"]).where(real).ffill().to_numpy()
    for c in ("open", "high", "low", "close"):
        cols[c] = np.where(fill, prev_close, cols[c])
    cols["volume"] = np.where(fill, 0.0, cols["volume"])
    cols["spread"] = np.where(fill, prev_spread, cols["spread"])

    # per-day statistics on the full grid (bars before the first real bar count as missing)
    days = pd.DataFrame({"label": labels, "n_grid": lens})
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    filled_count = np.add.reduceat(fill.astype(np.int64), starts)
    days["missing_frac"] = filled_count / lens

    sl = slice(first_real, end)
    keep_idx = np.arange(n)[sl]
    out_label = grid_label[sl]
    days = days[days["label"].isin(np.unique(out_label))].reset_index(drop=True)
    firsts, counts = [], []
    for lab in days["label"]:
        idx = np.flatnonzero(out_label == lab)
        firsts.append(int(idx[0]))
        counts.append(len(idx))
    days["first"] = firsts
    days["n"] = counts
    days["complete"] = days["n"] == days["n_grid"]
    days["usable"] = days["complete"] & (days["missing_frac"] <= spec.max_missing_frac)
    days = days[["label", "first", "n", "n_grid", "missing_frac", "complete", "usable"]]

    minute_all, _, _ = session_clock(pd.DatetimeIndex(pd.to_datetime(grid[sl], unit="s", utc=True)),
                                     spec.calendar)
    return Bars(
        ts=grid[sl].astype(np.int64),
        open=cols["open"][sl], high=cols["high"][sl], low=cols["low"][sl], close=cols["close"][sl],
        volume=cols["volume"][sl], spread=cols["spread"][sl], filled=fill[sl],
        minute=minute_all.astype(np.int16), dow=weekday_of_label(out_label).astype(np.int8),
        bar_in_day=grid_bid[sl].astype(np.int16), n_grid=grid_ngrid[sl].astype(np.int16),
        day_label=out_label.astype(np.int32), days=days,
    )
