"""User CSV import source (§6.3c)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import MarketGPTError
from .base import DownloadReport, format_timestamps, parse_numeric_timestamps, raw_dir, sanitize_symbol, write_canonical

log = logging.getLogger(__name__)

TS_CANDIDATES = ["timestamp", "datetime", "date", "time", "open_time"]
ADJ_CANDIDATES = ["adj close", "adj_close", "adjclose"]


def parse_user_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV with flexible column names and return a canonical DataFrame."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    ts_col = next((c for c in TS_CANDIDATES if c in df.columns), None)
    if ts_col is None:
        raise MarketGPTError(f"{path}: no timestamp column (expected one of {TS_CANDIDATES})")
    close_col = next((c for c in ADJ_CANDIDATES if c in df.columns), None)
    if close_col is None:
        close_col = "close" if "close" in df.columns else None
    if close_col is None:
        raise MarketGPTError(f"{path}: no close column")

    raw_ts = df[ts_col]
    if pd.api.types.is_numeric_dtype(raw_ts):
        ts = parse_numeric_timestamps(raw_ts.to_numpy())
    else:
        ts = pd.DatetimeIndex(pd.to_datetime(raw_ts.astype(str), utc=True, format="mixed"))

    def col(name):
        return df[name].to_numpy(dtype=float) if name in df.columns else np.full(len(df), np.nan)

    return pd.DataFrame({
        "timestamp": format_timestamps(ts, daily=False),
        "open": col("open"),
        "high": col("high"),
        "low": col("low"),
        "close": df[close_col].to_numpy(dtype=float),
        "volume": col("volume"),
    })


def download(spec, force: bool = False) -> DownloadReport:
    """'Download' for csv = import every *.csv of csv_dir into canonical format."""
    src = Path(spec.csv_dir)
    if not src.is_dir():
        raise MarketGPTError(f"csv_dir not found: {src}")
    out_dir = raw_dir(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = DownloadReport()
    for path in sorted(src.glob("*.csv")):
        symbol = path.stem
        try:
            write_canonical(parse_user_csv(path), out_dir / f"{sanitize_symbol(symbol)}.csv")
            report.ok.append(symbol)
        except Exception as e:  # noqa: BLE001
            report.failed[symbol] = str(e)
            log.warning("csv %s failed: %s", symbol, e)
    report.save(out_dir)
    return report
