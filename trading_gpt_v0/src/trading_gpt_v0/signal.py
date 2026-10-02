"""Live signal for the latest closed bar, and replay over any candle file (design §14)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backtest import NeuralPolicy, apply_kill_switch, run_days
from .cleaning import prepare_bars
from .config import TradingSpec, dataset_spec_from_dict
from .constants import (A, ASSET_CLASSES, ENTRY_ITEMS, MGMT_TYPES, MSL_ITEMS, MTP_ITEMS, SIGNALS_DIR, RUNS_DIR,
                        SL_FRACS, SL_ITEMS, TGPTError, TP_FRACS, TP_ITEMS)
from .dataset import DAY_DTYPE, day_table, series_arrays
from .env import DayEnv, Position, lot_commission_terms, make_day
from .metrics import daily_metrics, trade_metrics
from .plots import plot_equity
from .policy import masks_to_torch, stack_masks
from .registry import load_policy
from .sources.csv_import import parse_file
from .timeutil import label_to_date
from .train import resolve_device

ET = "America/New_York"


def _load_file(path, ckpt, fmt, tz):
    spec = dataset_spec_from_dict(ckpt["datasets"][0]["spec"])
    df = parse_file(path, fmt or spec.csv_format, tz or spec.data_tz, spec.spread_scale)
    return spec, df


def _symbol_info(ckpt, symbol, spec):
    for d in ckpt["datasets"]:
        if symbol in d["symbols"]:
            ac, pip, lot = d["symbols"][symbol]
            return ac, pip, lot
    return spec.default_asset_class, spec.default_pip_size, spec.default_lot_size


def _check_commission(costs: dict, symbol: str, ac: str, lot: float) -> None:
    """The model's training costs must convert for this file's instrument (DESIGN_lot_commission §3)."""
    try:
        lot_commission_terms(costs, symbol, ac, lot, warn=True)
    except TGPTError as e:
        raise TGPTError(f"{e}. The model was trained with these costs, so train it again with that setting, or run "
                        "it on the instruments it was trained on") from None


def _fmt_price(x, pip):
    digits = max(0, int(round(-np.log10(pip))) + 1)
    return f"{x:.{digits}f}"


def _position_from_json(env: DayEnv, pj: dict) -> None:
    s = 1 if pj["side"] == "long" else -1
    p = Position()
    p.side, p.fill, p.d0 = s, float(pj["fill"]), float(pj["d0"])
    p.f_eff = p.f_req = float(pj["size_pct"]) / 100
    p.q = p.f_eff / p.d0
    p.e = p.fill
    p.phi = float(pj.get("open_fraction", 1.0))
    p.realized = float(pj.get("realized_R", 0.0)) * p.f_eff
    p.gross = p.realized
    p.sl = (float(pj["stop"]["price"]), float(pj["stop"]["frac"])) if pj.get("stop") else None
    p.tp = (float(pj["target"]["price"]), float(pj["target"]["frac"])) if pj.get("target") else None
    p.initial_sl = p.fill - s * p.d0
    p.mode = pj.get("mode", "bracket")
    p.emergency = env.mgmt == "bar"
    fill_time = pd.Timestamp(pj["fill_time"])
    fill_time = fill_time.tz_localize("UTC") if fill_time.tz is None else fill_time.tz_convert("UTC")
    p.bars = int(max(0, (env.d.ts[env.i] - fill_time.timestamp()) // 300))
    p.fill_bar = p.decision_bar = env.i
    p.items, p.pieces, p.exits = {}, {}, []
    p.fees = 0.0
    env.pos = p
    env._recompute_hard()
    env.event = bool(pj.get("event", False))
    env.trades_today = int(pj.get("trades_today", 1))
    env.closed_pnl = float(pj.get("day_pnl_pct", 0.0)) / 100
    env.blocked = bool(pj.get("blocked", False))


def describe(env: DayEnv, a, capital: float, lot: float, ttl_end: str) -> list[str]:
    pip = env.d.pip
    fp = lambda x: _fmt_price(x, pip)  # noqa: E731
    if a is None:
        return ["HOLD"]
    if env.kind() == "entry":
        if a[A["type"]] == 0:
            setup = env.d.cand_up[env.i] or env.d.cand_dn[env.i]
            return ["DO NOTHING (setup seen, model passes)" if setup else "DO NOTHING (no setup)"]
        s = 1 if a[A["type"]] == 1 else -1
        C, at = env.d.C[env.i], env.d.atr[env.i]
        E = env.entry_price(s, int(a[A["entry"]]))
        e_ref = C if E is None else E
        size = env.t.size_menu[int(a[A["size"]])]
        if a[A["sl"]] >= 0:
            S = env.sl_price(s, int(a[A["sl"]]), e_ref)
            T = env.tp_price(s, int(a[A["tp"]]), e_ref, S)
            stop = f"stop {fp(S)} (closes {100 * SL_FRACS[int(a[A['slfrac']])]:.0f}%)"
            tgt = "no target" if T is None else f"target {fp(T)} (closes {100 * TP_FRACS[int(a[A['tpfrac']])]:.0f}%)"
        else:
            S = e_ref - s * env.t.emergency_stop_atr * at
            stop, tgt = f"emergency stop {fp(S)}", "managed bar by bar"
        units = size / 100 * capital / abs(e_ref - S)
        units = min(units, env.t.max_leverage * capital / e_ref)
        how = "buy" if s == 1 else "sell"
        order = (f"{how} at market (next open)" if E is None else
                 f"{how} limit {fp(E)} (valid until {ttl_end})")
        return [f"{'LONG' if s == 1 else 'SHORT'}: {order}, risk {size:.2f}% of K = {size / 100 * capital:,.0f} → "
                f"{units:,.0f} units ({units / lot:.2f} lots)",
                f"      {stop}, {tgt}  [entry: {ENTRY_ITEMS[int(a[A['entry']])]}"
                + (f", stop: {SL_ITEMS[int(a[A['sl']])]}, target: {TP_ITEMS[int(a[A['tp']])]}" if a[A["sl"]] >= 0 else "")
                + "]"]
    mt = MGMT_TYPES[int(a[A["mtype"]])]
    if mt == "hold":
        return ["HOLD"]
    if mt.startswith("close_"):
        return [f"CLOSE {mt.split('_')[1]}% at market"]
    if mt == "remove_levels":
        return [f"REMOVE stop and target (hard stop stays at {fp(env.pos.hard)}); manage bar by bar"]
    S = env.msl_price(int(a[A["msl"]]))
    T = env.mtp_price(int(a[A["mtp"]]))
    tgt = "no target" if T is None else f"TARGET to {fp(T)} (closes {100 * TP_FRACS[int(a[A['mtpfrac']])]:.0f}%)"
    return [f"MOVE STOP to {fp(S)} (closes {100 * SL_FRACS[int(a[A['mslfrac']])]:.0f}%), {tgt}  "
            f"[{MSL_ITEMS[int(a[A['msl']])]} / {MTP_ITEMS[int(a[A['mtp']])]}]"]


def run_signal(model_name: str, csv: str, position: str | None = None, drop_last: bool = False, fmt=None, tz=None,
               capital: float | None = None, device=None) -> dict:
    dev = resolve_device(device or "auto")
    model, ckpt = load_policy(model_name, dev)
    trading = TradingSpec(**ckpt["trading"])
    capital = capital or trading.capital
    spec, df = _load_file(csv, ckpt, fmt, tz)
    if drop_last:
        df = df.iloc[:-1]
    bars = prepare_bars(df, spec, live=True)
    if len(bars.days) < 6:
        raise TGPTError("need ≥ 6 days for previous-day and 4h context")
    symbol = Path(csv).stem
    ac, pip, lot = _symbol_info(ckpt, symbol, spec)
    arrays = series_arrays(bars, spec)
    last = bars.days.iloc[-1]
    start, end = int(last["first"]), len(bars)
    if bars.bar_in_day[-1] == bars.n_grid[-1] - 1:
        print("day is over: no new signal (positions are flat at the end of the trading day)")
        return {}
    costs = ckpt["costs"][0]
    _check_commission(costs, symbol, ac, lot)
    d = make_day(arrays, start, end, trading, costs, pip, symbol, int(last["label"]), asset_class=ac, lot_size=lot)
    env = DayEnv(d, trading, ckpt["management"], ckpt["shape"])
    env.i = end - start - 1
    if position:
        _position_from_json(env, json.loads(Path(position).read_text()))
    kind = env.kind()
    a = None
    if kind != "none":
        obs = env.observe()
        lo = max(0, start - model.arch.prefix_bars)
        x = torch.from_numpy(np.asarray(arrays["features"][lo:end], dtype=np.float32))[None].to(dev)
        aid = torch.tensor([ASSET_CLASSES.index(ac)], device=dev)
        with torch.no_grad():
            h = model.encode(x, aid)[:, -1]
            masks = masks_to_torch(stack_masks([obs["masks"]]), dev)
            acts, _, _, _ = model.run_heads(h, torch.from_numpy(obs["pos"])[None].to(dev),
                                            torch.from_numpy(obs["lv"])[None].to(dev), masks,
                                            torch.tensor([0 if kind == "entry" else 1], device=dev),
                                            ckpt["management"], greedy=True)
        a = acts[0].cpu().numpy()
    bar_close = pd.Timestamp(int(bars.ts[-1]) + 60 * spec.interval_min, unit="s", tz="UTC")
    ttl_end = (bar_close + pd.Timedelta(minutes=spec.interval_min * trading.order_ttl_bars)).tz_convert(ET)
    if kind == "none" and env.pos is not None:
        lines = ["HOLD (stop and target stay)"]
    elif kind == "none":
        lines = ["DO NOTHING (no setup)" if env._entries_allowed() else "DO NOTHING (no new entries allowed now)"]
    else:
        lines = describe(env, a, capital, lot, f"{ttl_end:%H:%M} ET")
    print(f"trading_gpt_v0 signal — model {model_name} — {symbol} — bar closed "
          f"{bar_close.tz_convert(ET):%Y-%m-%d %H:%M} ET")
    for line in lines:
        print(line)
    if kind == "entry" and a is not None and a[A["type"]] > 0:
        pc = env._pieces(1 if a[A["type"]] == 1 else -1)
        print(f"Shape: windows {', '.join(pc['windows']) or 'none'} · bias {'yes' if pc['bias_any'] else 'no'} · "
              f"swept {', '.join(pc['sweep_kinds']) or 'nothing'} · MSS {'yes' if pc['mss'] else 'no'} · "
              f"FVG {'yes' if pc['fvg'] else 'no'}")
    print("Not financial advice.")
    out = dict(model=model_name, symbol=symbol, bar_close_utc=str(bar_close), kind=kind, lines=lines,
               action=None if a is None else {k: int(a[A[k]]) for k in A})
    path = Path(SIGNALS_DIR) / model_name / f"{symbol}_{bar_close:%Y%m%dT%H%M}Z.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


class MemDataset:
    """A single in-memory series shaped like TGDataset (for replay)."""

    def __init__(self, name, spec, bars, arrays, symbol, ac, pip, lot):
        self.name, self.spec, self.a = name, spec, arrays
        self.days = day_table(bars, arrays, spec, 0, 0, False)
        self.days["split"] = 2
        self.series = [dict(symbol=symbol, asset_class=ac, pip_size=pip, lot_size=lot, offset=0, length=len(bars),
                            n_days=len(bars.days), holdout=False)]

    def asset_id(self, sid):
        return ASSET_CLASSES.index(self.series[sid]["asset_class"])

    def series_offset(self, sid):
        return 0


def run_replay(model_name: str, csv: str, start=None, end=None, fmt=None, tz=None, out=None, device=None) -> Path:
    dev = resolve_device(device or "auto")
    model, ckpt = load_policy(model_name, dev)
    trading = TradingSpec(**ckpt["trading"])
    spec, df = _load_file(csv, ckpt, fmt, tz)
    bars = prepare_bars(df, spec, live=False)
    symbol = Path(csv).stem
    ac, pip, lot = _symbol_info(ckpt, symbol, spec)
    ds = MemDataset(symbol, spec, bars, series_arrays(bars, spec), symbol, ac, pip, lot)
    _check_commission(ckpt["costs"][0], symbol, ac, lot)
    rows = [i for i, d in enumerate(ds.days) if d["usable"]
            and (start is None or label_to_date(d["label"]) >= start)
            and (end is None or label_to_date(d["label"]) <= end)]
    if not rows:
        raise TGPTError("no usable days in the requested range")
    picks = [(0, r) for r in rows]
    res = run_days(NeuralPolicy(model, ckpt["management"], dev), [ds], picks, trading, ckpt["management"],
                   ckpt["shape"], [ckpt["costs"][0]], record=True)
    daily, trades = apply_kill_switch(res.daily, res.trades, trading.max_drawdown_stop)
    out_dir = Path(out) if out else Path(RUNS_DIR) / model_name / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    sig = []
    for r in res.records:
        day = ds.days[rows[r["day"]]]
        ts = int(ds.a["ts"][int(day["first"]) + r["bar"]]) + 60 * spec.interval_min
        a = r["action"]
        if r["kind"] == 0:
            text = "do nothing" if a[A["type"]] == 0 else (
                f"{'long' if a[A['type']] == 1 else 'short'} via {ENTRY_ITEMS[a[A['entry']]]}"
                + (f", stop {SL_ITEMS[a[A['sl']]]}, target {TP_ITEMS[a[A['tp']]]}" if a[A["sl"]] >= 0 else ""))
        else:
            text = MGMT_TYPES[a[A["mtype"]]]
        sig.append(dict(bar_close_utc=pd.Timestamp(ts, unit="s", tz="UTC"),
                        kind="entry" if r["kind"] == 0 else "manage", action=text))
    pd.DataFrame(sig).sort_values("bar_close_utc", kind="stable").to_csv(out_dir / "signals.csv", index=False)
    pd.DataFrame(trades).to_csv(out_dir / "trades.csv", index=False)
    daily.to_csv(out_dir / "daily.csv", index=False)
    g = daily.groupby("date")["pnl_pct"].sum().sort_index()
    plot_equity({"model": (pd.to_datetime(g.index), g.cumsum().to_numpy())}, out_dir / "equity.png",
                f"{symbol}: replay of {model_name}")
    dm, tm = daily_metrics(daily), trade_metrics(trades, len(daily))
    summary = (f"Replay of {model_name} on {symbol}, {daily['date'].min()} to {daily['date'].max()} "
               f"({dm['n_days']} days): total {dm['total_pnl_pct']:+.2f}% of K, {tm['n_trades']} trades "
               f"({tm['trades_per_week']:.1f} per week), worst drop {dm['max_dd_pct']:.1f}%.\n"
               "Backtest on past data. Not financial advice.\n")
    (out_dir / "summary.txt").write_text(summary)
    print(summary)
    return out_dir
