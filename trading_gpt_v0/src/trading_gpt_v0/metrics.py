"""Daily and trade metrics, block bootstrap, break-even cost (design §13.2). `wilson` from marketgpt/metrics.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def max_drawdown(pnl: np.ndarray) -> float:
    """Worst peak-to-trough drop of cumulative P&L (same units as pnl), as a positive number."""
    if len(pnl) == 0:
        return 0.0
    eq = np.concatenate([[0.0], np.cumsum(pnl)])
    return float(np.max(np.maximum.accumulate(eq) - eq))


def profit_factor(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    if losses <= 0:
        return 99.0 if gains > 0 else 0.0
    return float(gains / losses)


def break_even_pips(trades: list, pip_of: dict) -> dict:
    """Per series: the round-trip cost (pips) that would erase the gross profit: c* = sum(gross)/sum(q)."""
    out = {}
    df = pd.DataFrame(trades)
    if df.empty:
        return out
    for sym, g in df.groupby("symbol"):
        q = g["q"].sum()
        if q > 0:
            out[sym] = float((g["gross_pnl_pct"].sum() / 100) / q / pip_of.get(sym, 0.0001))
    return out


def cost_pips(trades: list, pip_of: dict) -> tuple[dict, dict]:
    """Per series: the round-trip cost actually paid per unit, in pips: (all costs, commission alone).

    Same convention as break_even_pips: the sum over the trades divided by sum(q)."""
    allc, comm = {}, {}
    df = pd.DataFrame(trades)
    if df.empty:
        return allc, comm
    for sym, g in df.groupby("symbol"):
        q = g["q"].sum()
        if q > 0:
            pip = pip_of.get(sym, 0.0001)
            allc[sym] = float(((g["gross_pnl_pct"] - g["pnl_pct"]).sum() / 100) / q / pip)
            comm[sym] = float((g["commission_pct"].sum() / 100) / q / pip)
    return allc, comm


def block_bootstrap_ci(daily: pd.DataFrame, col: str = "pnl_pct", block: int = 5, n: int = 2000, seed: int = 0):
    """95% range of the pooled mean daily value; blocks of consecutive days within each series."""
    groups = [g[col].to_numpy() for _, g in daily.sort_values("label").groupby(["dataset", "series"])]
    groups = [g for g in groups if len(g)]
    if not groups:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    total = sum(len(g) for g in groups)
    means = np.empty(n)
    for k in range(n):
        s = 0.0
        for g in groups:
            m = len(g)
            nb = -(-m // block)
            starts = rng.integers(0, max(m - block + 1, 1), size=nb)
            idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:m]
            s += g[np.minimum(idx, m - 1)].sum()
        means[k] = s / total
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a: pd.DataFrame, b: pd.DataFrame, **kw):
    keys = ["dataset", "series", "label"]
    m = a[keys + ["pnl_pct"]].merge(b[keys + ["pnl_pct"]], on=keys, suffixes=("_a", "_b"))
    m["diff"] = m["pnl_pct_a"] - m["pnl_pct_b"]
    return block_bootstrap_ci(m, col="diff", **kw)


def daily_metrics(daily: pd.DataFrame) -> dict:
    n = len(daily)
    pnl = daily["pnl_pct"].to_numpy() if n else np.zeros(0)
    std = float(pnl.std()) if n > 1 else 0.0
    dd = max((max_drawdown(g.sort_values("label")["pnl_pct"].to_numpy())
              for _, g in daily.groupby(["dataset", "series"])), default=0.0)
    return dict(n_days=n, total_pnl_pct=float(pnl.sum()), mean_daily_pct=float(pnl.mean()) if n else 0.0,
                sharpe=float(pnl.mean() / std * math.sqrt(252)) if std > 0 else 0.0, max_dd_pct=float(dd),
                pct_days_traded=float(daily["traded"].mean()) if n else 0.0,
                mean_daily_utility=float(daily["utility"].mean()) if n else 0.0)


def trade_metrics(trades: list, n_days: int) -> dict:
    n = len(trades)
    if n == 0:
        return dict(n_trades=0, trades_per_week=0.0, win_rate=float("nan"), win_lo=float("nan"),
                    win_hi=float("nan"), avg_R=float("nan"), median_R=float("nan"), profit_factor=0.0,
                    avg_hold_bars=float("nan"), partial_close_rate=0.0, avg_size_pct=float("nan"))
    R = np.array([t["R"] for t in trades])
    pnl = np.array([t["pnl_pct"] for t in trades])
    k = int((R > 0).sum())
    lo, hi = wilson(k, n)
    return dict(n_trades=n, trades_per_week=n / max(n_days / 5, 1e-9), win_rate=k / n, win_lo=lo, win_hi=hi,
                avg_R=float(R.mean()), median_R=float(np.median(R)), profit_factor=profit_factor(pnl),
                avg_hold_bars=float(np.mean([t["hold_bars"] for t in trades])),
                partial_close_rate=float(np.mean([t["partial"] for t in trades])),
                avg_size_pct=float(np.mean([t["f_eff_pct"] for t in trades])))
