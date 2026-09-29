"""Synthetic source with known ground truth: GARCH(1,1)-t + seasonality + MA(1) (§6.3d)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DownloadReport, format_timestamps, raw_dir, write_canonical

NU, ALPHA, BETA = 5.0, 0.08, 0.90
OMEGA = 1e-4 * (1 - ALPHA - BETA)
PHI = 0.15
AMP = 0.8
PERIOD = 24


def symbols(n_series: int) -> list[str]:
    return [f"SYN{i:03d}" for i in range(n_series)]


def generate_series(i: int, n_bars: int, seed: int, start: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed * 1000 + i)
    phase = rng.integers(0, 24)
    e = rng.standard_t(NU, size=n_bars) * np.sqrt((NU - 2) / NU)
    p0 = 100.0 * np.exp(rng.normal(0, 1))
    eta = rng.normal(0, 0.2, size=n_bars)

    t = np.arange(n_bars)
    s = 1 + AMP * np.sin(2 * np.pi * (t + phase) / PERIOD)
    g = np.empty(n_bars)
    a = np.empty(n_bars)
    r = np.zeros(n_bars)
    y = np.zeros(n_bars)
    g[0] = 1e-4
    a[0] = np.sqrt(g[0]) * e[0]
    for k in range(1, n_bars):
        g[k] = OMEGA + ALPHA * a[k - 1] ** 2 + BETA * g[k - 1]
        a[k] = np.sqrt(g[k]) * e[k]
        r[k] = s[k] * (a[k] + PHI * a[k - 1])
        y[k] = 0.7 * y[k - 1] + 0.4 * abs(e[k]) + eta[k]
    close = p0 * np.exp(np.cumsum(r))
    volume = np.exp(12 + 0.6 * np.log(s) + y)
    ts = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n_bars, freq="h")
    return pd.DataFrame({
        "timestamp": format_timestamps(ts, daily=False),
        "open": close, "high": close, "low": close, "close": close,
        "volume": volume,
        "true_sd": s * np.sqrt(g),
    })


def download(spec, force: bool = False) -> DownloadReport:
    cfg = spec.synthetic
    out_dir = raw_dir(spec)
    report = DownloadReport()
    for i, sym in enumerate(symbols(cfg["n_series"])):
        write_canonical(generate_series(i, cfg["n_bars"], cfg["seed"], spec.start), out_dir / f"{sym}.csv")
        report.ok.append(sym)
    report.save(out_dir)
    return report
