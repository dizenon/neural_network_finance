"""Binance public archive source, data.binance.vision (§6.3b)."""

from __future__ import annotations

import datetime as dt
import io
import logging
import math
import time
import zipfile
from pathlib import Path

import pandas as pd

from ..constants import DATA_DIR, INTERVAL_SECONDS
from .base import (
    DownloadReport,
    format_timestamps,
    parse_numeric_timestamps,
    raw_dir,
    read_universe,
    sanitize_symbol,
    write_canonical,
)

log = logging.getLogger(__name__)

BASE = "https://data.binance.vision/data/spot"
BN_IV = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d",
         "1wk": "1w"}
FIRST_MONTH = dt.date(2017, 8, 1)
RETRY_SLEEPS = [2, 4, 8, 16]


class Missing(Exception):
    """HTTP 404: the archive file does not exist."""


def _http_get(url: str, sleep=time.sleep) -> bytes:
    import requests

    for attempt in range(len(RETRY_SLEEPS) + 1):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 404:
                raise Missing(url)
            if resp.status_code >= 500:
                raise RuntimeError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.content
        except Missing:
            raise
        except Exception:  # noqa: BLE001
            if attempt == len(RETRY_SLEEPS):
                raise
            sleep(RETRY_SLEEPS[attempt])
    raise RuntimeError("unreachable")


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """Parse one Binance kline CSV (no header, or a header row that gets skipped)."""
    df = pd.read_csv(io.BytesIO(raw), header=None, dtype=str)
    if len(df) and not _is_number(df.iat[0, 0]):
        df = df.iloc[1:]
    ts = parse_numeric_timestamps(df[0].astype(float).to_numpy())
    out = pd.DataFrame({
        "timestamp": format_timestamps(ts, daily=False),
        "open": df[1].astype(float).to_numpy(),
        "high": df[2].astype(float).to_numpy(),
        "low": df[3].astype(float).to_numpy(),
        "close": df[4].astype(float).to_numpy(),
        "volume": df[5].astype(float).to_numpy(),
    })
    return out


def parse_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        name = zf.namelist()[0]
        return parse_kline_csv(zf.read(name))


def _is_number(s) -> bool:
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _months(start: dt.date, last: dt.date):
    y, m = start.year, start.month
    while (y, m) <= (last.year, last.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def archive_urls(symbol: str, interval: str, start: dt.date, end: dt.date | None,
                 today: dt.date | None = None) -> list[str]:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    iv = BN_IV[interval]
    first_of_this_month = today.replace(day=1)
    last_complete = first_of_this_month - dt.timedelta(days=1)
    last_month = last_complete if end is None else min(last_complete, end)
    first = max(start.replace(day=1), FIRST_MONTH)
    urls = [f"{BASE}/monthly/klines/{symbol}/{iv}/{symbol}-{iv}-{y:04d}-{m:02d}.zip"
            for y, m in _months(first, last_month)]
    if end is None:
        d = first_of_this_month
        while d < today:
            urls.append(f"{BASE}/daily/klines/{symbol}/{iv}/{symbol}-{iv}-{d:%Y-%m-%d}.zip")
            d += dt.timedelta(days=1)
    return urls


def fetch_symbol(symbol: str, interval: str, start: dt.date, end: dt.date | None,
                 sleep=time.sleep) -> pd.DataFrame:
    cache = Path(DATA_DIR) / "cache" / "binance" / symbol / BN_IV[interval]
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for url in archive_urls(symbol, interval, start, end):
        path = cache / url.rsplit("/", 1)[1]
        if not path.exists():
            try:
                content = _http_get(url, sleep=sleep)
            except Missing:
                continue
            except Exception as e:  # noqa: BLE001
                log.warning("binance file failed %s: %s", url, e)
                continue
            path.write_bytes(content)
            sleep(0.2)
        frames.append(parse_zip(path.read_bytes()))
    if not frames:
        raise RuntimeError("no data")
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last")
    return df.reset_index(drop=True)


def download(spec, force: bool = False, sleep=time.sleep) -> DownloadReport:
    out_dir = raw_dir(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = dt.date.fromisoformat(spec.start)
    end = dt.date.fromisoformat(spec.end) if spec.end else None
    report = DownloadReport()
    for symbol, _ in read_universe(spec.universe):
        path = out_dir / f"{sanitize_symbol(symbol)}.csv"
        try:
            df = fetch_symbol(symbol, spec.interval, start, end, sleep=sleep)
            write_canonical(df, path)
            report.ok.append(symbol)
            log.info("binance %s: %d bars", symbol, len(df))
        except Exception as e:  # noqa: BLE001
            report.failed[symbol] = str(e)
            log.warning("binance %s failed: %s", symbol, e)
    report.save(out_dir)
    return report


def fetch_recent(symbol: str, interval: str, n_bars: int) -> pd.DataFrame:
    """Enough months for `n_bars` bars plus the current month's daily files (forecast --symbol)."""
    bars_per_month = 30 * 86400 / INTERVAL_SECONDS[interval]
    months = math.ceil(n_bars / bars_per_month) + 1
    today = dt.datetime.now(dt.timezone.utc).date()
    start = (pd.Timestamp(today.replace(day=1)) - pd.DateOffset(months=months)).date()
    return fetch_symbol(symbol, interval, start, None)
