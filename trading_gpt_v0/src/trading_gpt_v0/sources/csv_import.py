"""CSV import: generic, HistData, MetaTrader and Dukascopy formats (design §6.3a)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import TGPTError
from ..timeutil import to_utc
from .base import ImportReport, parse_numeric_timestamps, raw_dir, read_canonical, sanitize_symbol, write_canonical

log = logging.getLogger(__name__)

TS_CANDIDATES = ["timestamp", "datetime", "date_time", "time"]
VOL_CANDIDATES = ["volume", "tickvol", "tick_volume", "vol"]


def _num(df, col):
    return df[col].to_numpy(dtype=float) if col in df.columns else np.full(len(df), np.nan)


def _frame(ts, df, o="open", h="high", lo="low", c="close", vol=None, spread=None, scale=1.0):
    return pd.DataFrame({
        "ts": ts,
        "open": _num(df, o), "high": _num(df, h), "low": _num(df, lo), "close": _num(df, c),
        "volume": _num(df, vol) if vol else np.full(len(df), np.nan),
        "spread": _num(df, spread) * scale if spread else np.full(len(df), np.nan),
    })


def parse_file(path: str | Path, fmt: str, data_tz: str, spread_scale: float = 1.0) -> pd.DataFrame:
    """Parse one file into a DataFrame with a UTC `ts` column plus open/high/low/close/volume/spread."""
    path = Path(path)
    if fmt == "histdata":
        df = pd.read_csv(path, sep=";", header=None, dtype={0: str})
        if df.shape[1] < 5:
            raise TGPTError(f"{path}: not a HistData file (expected 'YYYYMMDD HHMMSS;O;H;L;C;V')")
        naive = pd.to_datetime(df[0].str.strip(), format="%Y%m%d %H%M%S")
        df = df.rename(columns={1: "open", 2: "high", 3: "low", 4: "close", 5: "volume"})
        out = _frame(to_utc(naive, data_tz), df, vol="volume" if "volume" in df.columns else None)
    elif fmt == "metatrader":
        df = pd.read_csv(path, sep=None, engine="python")
        df.columns = [re.sub(r"[<>\s]", "", str(c)).lower() for c in df.columns]
        if "date" not in df.columns or "time" not in df.columns:
            raise TGPTError(f"{path}: MetaTrader export needs <DATE> and <TIME> columns")
        naive = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), format="mixed")
        vol = next((c for c in VOL_CANDIDATES if c in df.columns), None)
        out = _frame(to_utc(naive, data_tz), df, vol=vol, spread="spread" if "spread" in df.columns else None,
                     scale=spread_scale)
    elif fmt == "dukascopy":
        df = pd.read_csv(path)
        df.columns = [str(c).strip().lower() for c in df.columns]
        col = "gmt time" if "gmt time" in df.columns else "local time"
        if col not in df.columns:
            raise TGPTError(f"{path}: Dukascopy file needs a 'Gmt time' column")
        naive = pd.to_datetime(df[col].astype(str).str.strip(), format="%d.%m.%Y %H:%M:%S.%f")
        tz = "UTC" if col == "gmt time" else data_tz
        out = _frame(to_utc(naive, tz), df, vol="volume" if "volume" in df.columns else None)
    elif fmt == "generic":
        df = pd.read_csv(path, sep=None, engine="python")
        df.columns = [re.sub(r"[<>\s]", "", str(c)).lower() for c in df.columns]
        ts_col = next((c for c in TS_CANDIDATES if c in df.columns), None)
        if "date" in df.columns and "time" in df.columns:
            raw = df["date"].astype(str) + " " + df["time"].astype(str)
        elif ts_col is not None:
            raw = df[ts_col]
        elif "date" in df.columns:
            raw = df["date"]
        else:
            raise TGPTError(f"{path}: no timestamp column (expected one of {TS_CANDIDATES} or date[+time])")
        if pd.api.types.is_numeric_dtype(raw):
            ts = parse_numeric_timestamps(raw.to_numpy())
        else:
            ts = to_utc(pd.to_datetime(raw.astype(str), format="mixed"), data_tz)
        missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
        if missing:
            raise TGPTError(f"{path}: missing columns {missing}")
        vol = next((c for c in VOL_CANDIDATES if c in df.columns), None)
        out = _frame(ts, df, vol=vol, spread="spread" if "spread" in df.columns else None, scale=spread_scale)
    else:
        raise TGPTError(f"unknown csv format {fmt!r}")
    n_bad = int(pd.isna(out["ts"]).sum())
    if n_bad:
        log.warning("%s: dropped %d rows with ambiguous or invalid local times", path.name, n_bad)
        out = out[~pd.isna(out["ts"])]
    return out.reset_index(drop=True)


def to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={"ts": "timestamp"})
    return out[["timestamp", "open", "high", "low", "close", "volume", "spread"]]


def group_files(spec) -> dict[str, list[Path]]:
    src = Path(spec.csv_dir)
    if not src.is_dir():
        raise TGPTError(f"csv_dir not found: {src}")
    groups: dict[str, list[Path]] = {}
    for path in sorted(list(src.glob("*.csv")) + list(src.glob("*.txt"))):
        if spec.symbol_regex:
            m = re.search(spec.symbol_regex, path.name)
            if not m:
                continue
            symbol = m.group(1)
        else:
            symbol = path.stem
        groups.setdefault(symbol, []).append(path)
    return groups


def load_symbol(paths, spec) -> pd.DataFrame:
    frames = [parse_file(p, spec.csv_format, spec.data_tz, spec.spread_scale) for p in paths]
    df = pd.concat(frames, ignore_index=True).sort_values("ts", kind="stable")
    df = df.drop_duplicates("ts", keep="last")
    lo = pd.Timestamp(spec.start, tz="UTC")
    df = df[df["ts"] >= lo]
    if spec.end:
        df = df[df["ts"] < pd.Timestamp(spec.end, tz="UTC") + pd.Timedelta(days=1)]
    return df.reset_index(drop=True)


def import_data(spec, force: bool = False) -> ImportReport:
    out_dir = raw_dir(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ImportReport()
    groups = group_files(spec)
    if not groups:
        raise TGPTError(f"no matching files in {spec.csv_dir}")
    for symbol, paths in groups.items():
        target = out_dir / f"{sanitize_symbol(symbol)}.csv"
        if target.exists() and not force:
            report.ok.append(symbol)
            continue
        try:
            df = load_symbol(paths, spec)
            if df.empty:
                raise TGPTError("no rows in the date range")
            write_canonical(to_canonical(df), target)
            report.ok.append(symbol)
            log.info("csv %s: %d rows from %d files", symbol, len(df), len(paths))
        except Exception as e:  # noqa: BLE001
            report.failed[symbol] = str(e)
            log.warning("csv %s failed: %s", symbol, e)
    report.save(out_dir)
    return report


def read_raw(path) -> pd.DataFrame:
    """Canonical CSV -> DataFrame with a UTC `ts` column (used by build)."""
    df = read_canonical(Path(path))
    df["ts"] = pd.to_datetime(df.pop("timestamp"), utc=True)
    return df
