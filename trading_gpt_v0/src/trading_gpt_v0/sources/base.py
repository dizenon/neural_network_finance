# Adapted from marketgpt/sources/base.py
"""Canonical raw CSV format, symbol sanitising, universes and import reports (design §6.1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import ASSET_CLASSES, DATA_DIR, TGPTError

CANONICAL_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "spread"]
UNIVERSE_HEADER = ["symbol", "asset_class", "pip_size", "lot_size"]


def sanitize_symbol(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


def raw_dir(spec) -> Path:
    return Path(DATA_DIR) / "raw" / spec.name


def format_utc(ts) -> list[str]:
    idx = pd.DatetimeIndex(ts)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return list(idx.strftime("%Y-%m-%dT%H:%M:%SZ"))


def write_canonical(df: pd.DataFrame, path: Path) -> None:
    """`df` has a `timestamp` column (UTC strings or datetimes) plus OHLC and optional volume/spread."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    if not pd.api.types.is_string_dtype(out["timestamp"]) and not pd.api.types.is_object_dtype(out["timestamp"]):
        out["timestamp"] = format_utc(out["timestamp"])
    for col in CANONICAL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    extra = [c for c in out.columns if c not in CANONICAL_COLUMNS]
    out[CANONICAL_COLUMNS + extra].to_csv(path, index=False)


def read_canonical(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in ("timestamp", "open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise TGPTError(f"{path}: missing columns {missing}")
    for c in ("volume", "spread"):
        if c not in df.columns:
            df[c] = np.nan
    return df


def read_universe(path: str | Path) -> list[tuple[str, str, float, float]]:
    """Return [(symbol, asset_class, pip_size, lot_size), ...] in file order."""
    path = Path(path)
    if not path.exists():
        raise TGPTError(f"universe file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != UNIVERSE_HEADER:
        raise TGPTError(f"{path}: header must be exactly '{','.join(UNIVERSE_HEADER)}'")
    bad = sorted(set(df["asset_class"]) - set(ASSET_CLASSES))
    if bad:
        raise TGPTError(f"{path}: unknown asset classes {bad}")
    dup = df["symbol"][df["symbol"].duplicated()].tolist()
    if dup:
        raise TGPTError(f"{path}: duplicate symbols {dup}")
    return [(r.symbol, r.asset_class, float(r.pip_size), float(r.lot_size)) for r in df.itertuples()]


def symbol_info(spec) -> dict[str, tuple[str, float, float]]:
    """symbol -> (asset_class, pip_size, lot_size) from the universe (if any)."""
    if not spec.universe:
        return {}
    return {s: (ac, pip, lot) for s, ac, pip, lot in read_universe(spec.universe)}


def info_for(spec, symbol: str) -> tuple[str, float, float]:
    return symbol_info(spec).get(symbol, (spec.default_asset_class, spec.default_pip_size,
                                          spec.default_lot_size))


@dataclass
class ImportReport:
    ok: list = field(default_factory=list)
    failed: dict = field(default_factory=dict)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "_import_report.json", "w") as fh:
            json.dump({"ok": self.ok, "failed": self.failed}, fh, indent=2)


def parse_numeric_timestamps(values: np.ndarray) -> pd.DatetimeIndex:
    """Numeric epoch timestamps: >=1e14 microseconds, >=1e11 milliseconds, else seconds (per row)."""
    v = np.asarray(values, dtype=np.float64)
    iv = np.round(v).astype(np.int64)
    ns = np.where(v >= 1e14, iv * 1_000, np.where(v >= 1e11, iv * 1_000_000, iv * 1_000_000_000))
    return pd.DatetimeIndex(pd.to_datetime(ns, utc=True))
