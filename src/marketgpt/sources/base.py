"""Shared helpers for data sources: canonical CSV format, symbol sanitising, universes (§6.1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import ASSET_CLASSES, DATA_DIR, MarketGPTError

CANONICAL_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def sanitize_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


def raw_dir(spec) -> Path:
    """Where a dataset's canonical CSVs live."""
    if spec.source in ("csv", "synthetic"):
        return Path(DATA_DIR) / "raw" / spec.source / spec.name
    return Path(DATA_DIR) / "raw" / spec.source / spec.interval


def format_timestamps(ts: pd.Series | pd.DatetimeIndex, daily: bool) -> list[str]:
    idx = pd.DatetimeIndex(ts)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    fmt = "%Y-%m-%dT00:00:00Z" if daily else "%Y-%m-%dT%H:%M:%SZ"
    return list(idx.strftime(fmt))


def write_canonical(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame that already has a string `timestamp` column plus OHLCV columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in CANONICAL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    extra = [c for c in out.columns if c not in CANONICAL_COLUMNS]
    out[CANONICAL_COLUMNS + extra].to_csv(path, index=False)


def read_canonical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in ("timestamp", "close") if c not in df.columns]
    if missing:
        raise MarketGPTError(f"{path}: missing columns {missing}")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    return df


def read_universe(path: str | Path) -> list[tuple[str, str]]:
    """Return [(symbol, asset_class), ...] in file order."""
    path = Path(path)
    if not path.exists():
        raise MarketGPTError(f"universe file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["symbol", "asset_class"]:
        raise MarketGPTError(f"{path}: header must be exactly 'symbol,asset_class'")
    bad = sorted(set(df["asset_class"]) - set(ASSET_CLASSES))
    if bad:
        raise MarketGPTError(f"{path}: unknown asset classes {bad}")
    dup = df["symbol"][df["symbol"].duplicated()].tolist()
    if dup:
        raise MarketGPTError(f"{path}: duplicate symbols {dup}")
    return list(zip(df["symbol"], df["asset_class"]))


@dataclass
class DownloadReport:
    ok: list = field(default_factory=list)
    failed: dict = field(default_factory=dict)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "_download_report.json", "w") as fh:
            json.dump({"ok": self.ok, "failed": self.failed}, fh, indent=2)


def parse_numeric_timestamps(values: np.ndarray) -> pd.DatetimeIndex:
    """Numeric epoch timestamps: >=1e14 microseconds, >=1e11 milliseconds, else seconds (per row)."""
    v = np.asarray(values, dtype=np.float64)
    iv = np.round(v).astype(np.int64)  # integer arithmetic keeps nanosecond precision
    ns = np.where(v >= 1e14, iv * 1_000, np.where(v >= 1e11, iv * 1_000_000, iv * 1_000_000_000))
    return pd.DatetimeIndex(pd.to_datetime(ns, utc=True))
