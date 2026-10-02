"""Synthetic forex 5-minute candles with sessions and an optional planted edge (design §6.3c)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import CALENDAR_DEFAULT, parse_hhmm
from ..timeutil import date_to_label, day_grid, session_clock
from .base import ImportReport, raw_dir, sanitize_symbol, write_canonical

SEASONAL = [  # (start minute, end minute, multiplier) in ET
    (17 * 60, 20 * 60, 0.5), (20 * 60, 24 * 60, 0.6), (0, 2 * 60, 0.6), (2 * 60, 5 * 60, 1.3),
    (5 * 60, 7 * 60, 1.0), (7 * 60, 10 * 60, 1.5), (10 * 60, 12 * 60, 1.1), (12 * 60, 14 * 60, 0.8),
    (14 * 60, 17 * 60, 0.7),
]
POOL_WINDOWS = {"asia": ("20:00", "24:00"), "london": ("02:00", "05:00"), "ny_am": ("07:00", "10:00")}


def seasonal(minute: np.ndarray) -> np.ndarray:
    s = np.zeros(len(minute))
    for a, b, v in SEASONAL:
        s[(minute >= a) & (minute < b)] = v
    return s


def symbols(n_series: int) -> list[str]:
    return [f"SYN{i:03d}" for i in range(n_series)]


def labels_for(start: str, n_days: int) -> list[int]:
    days = pd.bdate_range(start, periods=n_days)
    return [date_to_label(str(d.date())) for d in days]


def generate_series(i: int, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"] * 1000 + i)
    labels = labels_for(cfg["start"], cfg["n_days"])
    grids = [day_grid(lab, CALENDAR_DEFAULT, 5) for lab in labels]
    ts = np.concatenate(grids)
    day_of_bar = np.concatenate([np.full(len(g), d) for d, g in enumerate(grids)])
    first_of_day = np.zeros(len(ts), dtype=bool)
    first_of_day[np.cumsum([0] + [len(g) for g in grids[:-1]])] = True
    is_monday = np.array([pd.Timestamp(lab, unit="D").weekday() == 0 for lab in labels])
    n_days, n = len(labels), len(ts)
    minute, _, _ = session_clock(pd.DatetimeIndex(pd.to_datetime(ts, unit="s", utc=True)), CALENDAR_DEFAULT)
    minute = minute.astype(np.int64)

    xd = rng.normal(size=n_days)
    eps = rng.standard_t(5, size=(n, 5)) * math.sqrt(3 / 5)
    gaps = rng.normal(0, 3 * cfg["sigma_base"], size=n_days)
    vnoise = rng.random(n)

    x = np.zeros(n_days)
    x[0] = 0.2 * xd[0]
    for d in range(1, n_days):
        x[d] = 0.9 * x[d - 1] + 0.2 * xd[d]
    g = np.exp(x)
    s = seasonal(minute)
    sigma = cfg["sigma_base"] * s * g[day_of_bar]
    z = (sigma / math.sqrt(5))[:, None] * eps

    plant = cfg["plant"]
    planted = bool(plant.get("enabled"))
    if planted:
        pa, pb = (parse_hhmm(t) for t in POOL_WINDOWS[plant["pool"]])
        wa, wb = (parse_hhmm(t) for t in plant["window"])
        strength, horizon = float(plant["strength"]), int(plant["horizon"])

    o = np.empty(n)
    h = np.empty(n)
    lo = np.empty(n)
    c = np.empty(n)
    mu_rel = np.zeros(n)
    long_until = short_until = -1
    prev_close = float(cfg["price0"])
    pool_hi = pool_lo = None
    pool_done = trig_long = trig_short = False
    for t in range(n):
        d = day_of_bar[t]
        if first_of_day[t]:
            pool_hi = pool_lo = None
            pool_done = trig_long = trig_short = False
        open_t = prev_close
        if t == 0:
            open_t = float(cfg["price0"])
        elif first_of_day[t] and is_monday[d] and d > 0:
            open_t = prev_close * math.exp(gaps[d])
        m = (t <= long_until) - (t <= short_until)
        mu = strength * sigma[t] * m if planted else 0.0
        mu_rel[t] = m * strength if planted else 0.0
        cum = 0.0
        hi = lw = open_t
        p = open_t
        zt = z[t]
        for k in range(5):
            cum += zt[k] + mu / 5
            p = open_t * math.exp(cum)
            if p > hi:
                hi = p
            if p < lw:
                lw = p
        o[t], h[t], lo[t], c[t] = open_t, hi, lw, p
        prev_close = p
        if planted:
            mi = minute[t]
            if pa <= mi < pb:
                pool_hi = hi if pool_hi is None else max(pool_hi, hi)
                pool_lo = lw if pool_lo is None else min(pool_lo, lw)
            elif pool_hi is not None:  # the window started earlier today and is now over
                pool_done = True
            if pool_done and wa <= mi < wb:
                if not trig_long and lw < pool_lo and p > pool_lo:
                    trig_long = True
                    long_until = t + horizon
                if not trig_short and hi > pool_hi and p < pool_hi:
                    trig_short = True
                    short_until = t + horizon
    volume = np.round(100 * s * g[day_of_bar] * (1 + vnoise))
    return pd.DataFrame({
        "timestamp": pd.to_datetime(ts, unit="s", utc=True),
        "open": o, "high": h, "low": lo, "close": c, "volume": volume, "spread": np.nan,
        "plant_drift": mu_rel,
    })


def import_data(spec, force: bool = False) -> ImportReport:
    out_dir = raw_dir(spec)
    report = ImportReport()
    for i, sym in enumerate(symbols(spec.synthetic["n_series"])):
        path = out_dir / f"{sanitize_symbol(sym)}.csv"
        if not path.exists() or force:
            write_canonical(generate_series(i, spec.synthetic), path)
        report.ok.append(sym)
    report.save(out_dir)
    return report
