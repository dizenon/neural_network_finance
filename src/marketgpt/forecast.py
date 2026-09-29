"""User-facing forecasts: fetch/parse history, sample paths, write files, print a summary (§13)."""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import clean_bars
from .config import model_spec_from_dict, resolve_eval
from .constants import ASSET_CLASSES, FORECASTS_DIR, INTERVAL_SECONDS, INTERVALS, MarketGPTError
from .generate import sample_paths
from .plots import plot_fan
from .registry import load_model
from .sources.base import sanitize_symbol
from .sources.csv_import import parse_user_csv
from .train import resolve_device

log = logging.getLogger(__name__)

QUANTILES = [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95]
Q_NAMES = ["p05", "p10", "p25", "p50", "p75", "p90", "p95"]


def _fetch(symbol: str, source: str, interval: str, n_bars: int) -> pd.DataFrame:
    if source == "yahoo":
        from .sources import yahoo

        return yahoo.fetch_recent(symbol, interval)
    if source == "binance":
        from .sources import binance

        return binance.fetch_recent(symbol, interval, n_bars)
    raise MarketGPTError(f"--symbol is not supported for source {source!r}; use --csv")


def future_dates(last_ts: int, H: int, interval: str, calendar: str) -> list[str]:
    last = dt.datetime.fromtimestamp(int(last_ts), tz=dt.timezone.utc)
    if calendar == "weekdays" and interval == "1d":
        base = np.datetime64(last.date())
        return [str(np.busday_offset(base, k, roll="forward")) for k in range(1, H + 1)]
    if calendar == "24x7":
        step = dt.timedelta(seconds=INTERVAL_SECONDS[interval])
        fmt = "%Y-%m-%d" if interval in ("1d", "1wk") else "%Y-%m-%d %H:%M"
        return [(last + k * step).strftime(fmt) for k in range(1, H + 1)]
    return [""] * H


def run_forecast(model_name: str, symbol: str | None = None, csv: str | None = None,
                 horizon: int | None = None, n_paths: int = 200, temperature: float = 1.0,
                 seed: int = 0, source: str | None = None, interval: str | None = None,
                 asset_class: str | None = None, out: str | None = None,
                 device: str | None = None) -> Path:
    if temperature <= 0:
        raise MarketGPTError("temperature must be > 0")
    dev = resolve_device(device or "auto")
    model, tok, ckpt = load_model(model_name, dev)
    spec = model_spec_from_dict(ckpt["model_spec"])
    first = ckpt["datasets"][0]
    L = model.arch.context_len
    source = source or first["source"]
    interval = interval or first["interval"]
    calendar = first["calendar"]
    if interval not in INTERVALS:
        raise MarketGPTError(f"interval must be one of {INTERVALS}")
    ev = resolve_eval(spec, interval, L)
    H = horizon or ev.horizon
    if H > L - 64:
        raise MarketGPTError(f"horizon {H} too long for this model: max {L - 64}")

    # 1. history
    if csv:
        df = parse_user_csv(csv)
        name = Path(csv).stem
    else:
        df = _fetch(symbol, source, interval, tok.spec.warmup + L + 50)
        name = symbol

    # 2. asset class
    if asset_class is None:
        for d in ckpt["datasets"]:
            if name in d.get("symbols", {}):
                asset_class = d["symbols"][name]
                break
    if asset_class is None:
        log.warning("unknown asset class for %s; using 'other' (pass --asset-class)", name)
        asset_class = "other"
    if asset_class not in ASSET_CLASSES:
        raise MarketGPTError(f"asset class must be one of {ASSET_CLASSES}")
    trained_iv = {d["interval"] for d in ckpt["datasets"]}
    trained_ac = {ac for d in ckpt["datasets"] for ac in d.get("symbols", {}).values()}
    if interval not in trained_iv:
        log.warning("model never trained on interval %s; forecasts may be unreliable", interval)
    if trained_ac and asset_class not in trained_ac:
        log.warning("model never trained on asset class %s; forecasts may be unreliable", asset_class)

    # 3. encode the last segment
    segments = clean_bars(df, interval, 1, 0.2)
    if not segments:
        raise MarketGPTError("no usable bars in the history")
    seg = segments[-1]
    enc = tok.encode_series(seg.ts, seg.close, seg.volume, seg.has_volume)
    if len(enc) < 64:
        raise MarketGPTError("not enough history: need about 130+ bars")
    t0 = min(len(enc), L - H)
    m_last = float(enc.m[-1])
    ctx = {"ret": enc.ret_tok[-t0:].astype(np.int64), "vol": enc.vol_tok[-t0:].astype(np.int64),
           "interval_id": INTERVALS.index(interval), "asset_id": ASSET_CLASSES.index(asset_class),
           "price": float(enc.close[-1]), "sigma": float(enc.sigma[-1]), "m": m_last,
           "vol_active": bool(seg.has_volume and np.isfinite(m_last))}
    paths = sample_paths(model, tok, [ctx], H, n_paths, temperature, seed, dev)
    prices = paths.prices[0]  # [N, H]

    # 4. outputs
    last_ts = int(seg.ts[-1])
    last_date = dt.datetime.fromtimestamp(last_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(out) if out else Path(FORECASTS_DIR) / model_name / f"{sanitize_symbol(name)}_{last_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = future_dates(last_ts, H, interval, calendar)
    last_close = float(seg.close[-1])

    paths_df = pd.DataFrame(prices.T, columns=[f"path_{i}" for i in range(n_paths)])
    paths_df.insert(0, "step", np.arange(1, H + 1))
    paths_df.to_csv(out_dir / "paths.csv", index=False)
    q = np.quantile(prices, QUANTILES, axis=0)
    summary = pd.DataFrame({"step": np.arange(1, H + 1), "date_est": dates})
    for qn, row in zip(Q_NAMES, q):
        summary[qn] = row
    summary["mean"] = prices.mean(axis=0)
    summary["prob_up"] = (prices > last_close).mean(axis=0)
    summary.to_csv(out_dir / "summary.csv", index=False)
    hist = np.asarray(seg.close[-60:], dtype=float)
    plot_fan(hist, prices, out_dir / "fan_chart.png", f"{name} - {model_name} - from {last_date}")
    with open(out_dir / "forecast.json", "w") as fh:
        json.dump({"model": model_name, "symbol": name, "last_ts": last_date, "last_close": last_close,
                   "horizon": H, "n_paths": n_paths, "temperature": temperature, "seed": seed,
                   "asset_class": asset_class, "interval": interval}, fh, indent=2)

    # 5. terminal summary
    print(f"MarketGPT forecast - model: {model_name}  symbol: {name}")
    print(f"Last bar: {last_date}  close: {last_close:.2f}")
    for h in sorted({*[h for h in ev.report_horizons if h <= H], H}):
        r = summary.iloc[h - 1]
        when = r["date_est"] or f"step {h}"
        print(f"In {h} bars (~{when}): median {r['p50']:.2f} | 80% range {r['p10']:.2f}–{r['p90']:.2f} | "
              f"chance above today {r['prob_up']:.0%}")
    print("Probabilistic estimate, not financial advice.")
    print(f"Files written to {out_dir}")
    return out_dir
