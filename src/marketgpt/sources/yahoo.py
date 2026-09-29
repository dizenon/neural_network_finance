"""Yahoo Finance source via yfinance (§6.3a)."""

from __future__ import annotations

import logging
import time

import pandas as pd

from .base import DownloadReport, format_timestamps, raw_dir, read_universe, sanitize_symbol, write_canonical

log = logging.getLogger(__name__)

YF_IV = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1d": "1d", "1wk": "1wk"}
MAX_ATTEMPTS = 5


def fetch_symbol(symbol: str, interval: str, start: str | None, end: str | None,
                 sleep=time.sleep) -> pd.DataFrame:
    """Download one symbol and return a canonical DataFrame. Raises RuntimeError if it fails."""
    import yfinance as yf  # imported lazily: tests do not need Yahoo

    last_err: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            df = yf.Ticker(symbol).history(start=start, end=end, interval=YF_IV[interval],
                                           auto_adjust=True, actions=False)
            if df is None or len(df) == 0:
                raise RuntimeError("empty result")
            return to_canonical(df, interval)
        except Exception as e:  # noqa: BLE001 - yfinance raises many exception types
            last_err = e
            if attempt < MAX_ATTEMPTS - 1:
                sleep(5 * 2**attempt)
    raise RuntimeError(f"download failed after {MAX_ATTEMPTS} attempts: {last_err}")


def to_canonical(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    daily = interval in ("1d", "1wk")
    idx = pd.DatetimeIndex(df.index)
    if daily:
        if idx.tz is not None:
            idx = idx.tz_localize(None)  # keep the local trading date
        idx = idx.normalize()
    out = pd.DataFrame({
        "timestamp": format_timestamps(idx, daily),
        "open": df["Open"].to_numpy(dtype=float),
        "high": df["High"].to_numpy(dtype=float),
        "low": df["Low"].to_numpy(dtype=float),
        "close": df["Close"].to_numpy(dtype=float),
        "volume": df["Volume"].to_numpy(dtype=float),
    })
    return out


def download(spec, force: bool = False, sleep=time.sleep) -> DownloadReport:
    out_dir = raw_dir(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    if spec.interval not in ("1d", "1wk"):
        log.warning("Yahoo keeps only a short intraday history (1m ~7-30 days, 5m-30m ~60 days, "
                    "1h ~730 days)")
    report = DownloadReport()
    for symbol, _ in read_universe(spec.universe):
        path = out_dir / f"{sanitize_symbol(symbol)}.csv"
        if path.exists() and not force and (time.time() - path.stat().st_mtime) < 24 * 3600:
            report.ok.append(symbol)
            continue
        try:
            df = fetch_symbol(symbol, spec.interval, spec.start, spec.end, sleep=sleep)
            write_canonical(df, path)
            report.ok.append(symbol)
            log.info("yahoo %s: %d bars", symbol, len(df))
        except Exception as e:  # noqa: BLE001
            report.failed[symbol] = str(e)
            log.warning("yahoo %s failed: %s", symbol, e)
        sleep(1.0)
    report.save(out_dir)
    return report


def fetch_recent(symbol: str, interval: str) -> pd.DataFrame:
    """History for `forecast --symbol`: 5 years for daily/weekly, max allowed for intraday."""
    if interval in ("1d", "1wk"):
        start = (pd.Timestamp.utcnow() - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    else:
        days = {"1h": 729, "30m": 59, "15m": 59, "5m": 59, "1m": 7}[interval]
        start = (pd.Timestamp.utcnow() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    return fetch_symbol(symbol, interval, start, None)
