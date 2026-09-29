"""Cleaning and segmentation of canonical bars (§6.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import INTERVAL_SECONDS


@dataclass
class Segment:
    suffix: str  # "" or "#k"
    ts: np.ndarray  # int64 unix seconds
    close: np.ndarray  # float64
    volume: np.ndarray  # float64, NaN = NA
    has_volume: bool


def gap_threshold(interval: str) -> int:
    return max(30 * INTERVAL_SECONDS[interval], 5 * 86400)


def clean_bars(df: pd.DataFrame, interval: str, min_bars: int,
               max_na_volume_frac: float) -> list[Segment]:
    ts = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    volume = (pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=float)
              if "volume" in df.columns else np.full(len(df), np.nan))
    secs = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(np.int64)

    frame = pd.DataFrame({"ts": secs, "close": close, "volume": volume})
    # 1. sort stably, keep the last row of each duplicated timestamp
    frame = frame.sort_values("ts", kind="stable")
    frame = frame.drop_duplicates("ts", keep="last")
    # 2. drop invalid closes
    c = frame["close"].to_numpy()
    frame = frame[np.isfinite(c) & (c > 0)]
    # 3. invalid volume -> NaN (NA)
    v = frame["volume"].to_numpy(dtype=float).copy()
    v[~np.isfinite(v) | (v <= 0)] = np.nan

    ts_a = frame["ts"].to_numpy(dtype=np.int64)
    close_a = frame["close"].to_numpy(dtype=float)
    if len(ts_a) == 0:
        return []
    # 4. split on large gaps
    breaks = np.where(np.diff(ts_a) > gap_threshold(interval))[0] + 1
    bounds = [0, *breaks.tolist(), len(ts_a)]
    segments: list[Segment] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        # 5. keep long-enough segments, suffixes in chronological order
        if hi - lo < min_bars:
            continue
        vol = v[lo:hi].copy()
        # 6. volume availability
        has_volume = bool(np.mean(np.isnan(vol)) <= max_na_volume_frac)
        suffix = "" if not segments else f"#{len(segments) + 1}"
        segments.append(Segment(suffix, ts_a[lo:hi].copy(), close_a[lo:hi].copy(), vol, has_volume))
    return segments
