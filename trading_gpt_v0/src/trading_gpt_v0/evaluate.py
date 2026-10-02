"""Out-of-sample evaluation: model vs textbook, random traders and doing nothing; plain-English report (§13.3–13.5)."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import NeuralPolicy, apply_kill_switch, run_days
from .baselines import RandomTrader, Textbook
from .config import TradingSpec, model_spec_from_dict, resolve_train
from .constants import TGPTError, WINDOW_NAMES
from .dataset import load_dataset
from .env import check_lot_commission
from .features import FI
from .metrics import block_bootstrap_ci, break_even_pips, cost_pips, daily_metrics, paired_diff_ci, trade_metrics
from .plots import plot_equity, plot_monthly, plot_pieces, plot_r_hist, plot_realization, plot_trade
from .registry import do_nothing_label, load_policy, model_dir, read_card, write_card
from .train import resolve_device

log = logging.getLogger(__name__)
SPLITS = {"val": 1, "test": 2}
N_RANDOM = 20
PIECES = ["session", "bias", "sweep", "mss", "fvg", "full chain"]


def _piece_flags_trade(t) -> dict:
    return {"session": t["in_window"], "bias": t["bias_any"], "sweep": t["sweep"], "mss": t["mss"],
            "fvg": t["fvg"], "full chain": t["chain_stage"] == 3}


def _piece_rates_bars(ds, picks) -> dict:
    """Share of all bars of the evaluated days on which each piece is present (either side, averaged)."""
    f = ds.a["features"]
    acc = Counter()
    n = 0
    win = [FI[f"win_{w}"] for w in WINDOW_NAMES]
    for _, row in picks:
        d = ds.days[row]
        x = np.asarray(f[int(d["first"]):int(d["first"]) + int(d["n"])])
        n += 2 * len(x)
        acc["session"] += 2 * (x[:, win].max(axis=1) > 0.5).sum()
        for s in ("up", "dn"):
            acc["bias"] += (x[:, [FI[f"bias_{s}_{r}"] for r in ("pd_1h", "pd_4h", "pd_day", "trend_1h")]].max(axis=1)
                            > 0.5).sum()
            acc["sweep"] += (x[:, FI[f"act_{s}"]] > 0.5).sum()
            acc["mss"] += (x[:, FI[f"mss_{s}_lvl_ok"]] > 0.5).sum()
            acc["fvg"] += (x[:, FI[f"fvgn_{s}_ok"]] > 0.5).sum()
            acc["full chain"] += (x[:, FI[f"chain_{s}_stage"]] > 0.99).sum()
    return {p: acc[p] / max(n, 1) for p in PIECES}


def _shares(values) -> dict:
    c = Counter(values)
    total = sum(c.values())
    return {str(k): v / total for k, v in c.items()} if total else {}


def _realization(trades: list) -> dict:
    return {
        "entry": _shares(t["entry_item"] for t in trades),
        "stop": _shares(t["sl_item"] for t in trades),
        "target": _shares(t["tp_item"] for t in trades),
        "size %": _shares(t["size_pct"] for t in trades),
        "mode": _shares(t["mode"] for t in trades),
        "window": _shares(w for t in trades for w in (t["windows"] or ["outside windows"])),
        "swept pool": _shares(k for t in trades for k in (t["sweep_kinds"] or ["none"])),
    }


def _top(shares: dict) -> str:
    if not shares:
        return "n/a"
    k, v = max(shares.items(), key=lambda kv: kv[1])
    return f"{k} ({100 * v:.0f}%)"


def evaluate_model(name: str, split: str = "test", device: str | None = None) -> Path:
    card = read_card(name)
    if card.get("final"):
        raise TGPTError("final models have no out-of-sample data; evaluate the parent")
    dev = resolve_device(device or "auto")
    model, ckpt = load_policy(name, dev)
    spec = model_spec_from_dict(ckpt["model_spec"])
    trading = TradingSpec(**ckpt["trading"])
    style, shape = ckpt["management"], ckpt["shape"]
    datasets = [load_dataset(r.name) for r in spec.datasets]
    costs = ckpt["costs"]
    check_lot_commission(datasets, costs)
    out = model_dir(name) / "eval" / split
    out.mkdir(parents=True, exist_ok=True)
    metrics, card_eval, report = {}, {}, [f"# trading_gpt_v0 report — {name} — {split} years\n",
                                          f"Shape **{shape}**, trade management **{style}**, "
                                          f"costs: {_costs_text(costs)}.\n",
                                          f"Learning: {_learning_text(resolve_train(spec))}\n"]
    all_daily, all_trades = [], []
    for di, ds in enumerate(datasets):
        metrics[ds.name], card_eval[ds.name] = {}, {}
        for group in ("seen", "unseen"):
            hold = group == "unseen"
            rows = [int(r) for r in np.flatnonzero(ds.days["usable"] & (ds.days["split"] == SPLITS[split])
                                                   & (ds.days["holdout"] == hold))]
            if not rows:
                metrics[ds.name][group] = "n/a"
                continue
            picks = [(di, r) for r in rows]
            res = _evaluate_group(model, dev, datasets, picks, trading, style, shape, costs, ds)
            metrics[ds.name][group] = res["metrics"]
            m = res["metrics"]
            card_eval[ds.name][group] = {k: m["model"][k] for k in ("total_pnl_pct", "ci_lo", "ci_hi",
                                                                     "trades_per_week", "win_rate", "max_dd_pct")}
            card_eval[ds.name][group].update(textbook_total_pnl_pct=m["textbook"]["total_pnl_pct"],
                                             random_percentile=m["random_percentile"],
                                             break_even_pips=m["break_even_pips_median"])
            report += _report_block(ds.name, group, res, trading, _costs_on(costs[di]))
            all_daily.append(res["daily"].assign(group=group))
            all_trades += [dict(t, group=group) for t in res["trades"]]
            if group == "seen" and di == 0:
                _charts(out, res, ds, shape)
    report.append("\n_Backtests on past data. Not financial advice._\n")
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    if all_daily:
        pd.concat(all_daily).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(all_trades).to_csv(out / "trades.csv", index=False)
    (out / "report.md").write_text("\n".join(report))
    card = read_card(name)
    card.setdefault("eval", {})[split] = card_eval
    write_card(name, card)
    return out


def _costs_on(c: dict) -> bool:
    return bool(c["spread_pips"] > 0 or c["spread_from_data"] or c["slippage_pips"] > 0 or c["commission_rate"] > 0
                or c["commission_per_lot"] > 0)


def _costs_text(costs) -> str:
    c = costs[0] if isinstance(costs, list) else costs
    if not _costs_on(c):
        return "none (switched off — results look better than real trading would)"
    parts = [f"spread {c['spread_pips']:g} pips{' (from data)' if c['spread_from_data'] else ''}",
             f"slippage {c['slippage_pips']:g} pips"]
    if c["commission_rate"] > 0:
        parts.append(f"commission {c['commission_rate']:g} of notional per fill")
    if c["commission_per_lot"] > 0:
        parts.append(f"commission {c['commission_per_lot']:g} {c['commission_currency']} per lot per side")
    return ", ".join(parts)


def _learning_text(t) -> str:
    """How doing nothing was treated while the model learned (DESIGN_do_nothing §5)."""
    if t.do_nothing != "punished":
        return "doing nothing was free (no punishment for days without a trade)."
    how = "fading to zero halfway through learning" if t.do_nothing_fade else "for the whole of learning"
    return (f"a day with a chance to trade but no trade was punished by {t.do_nothing_punishment:g}% of capital, "
            f"{how}. The results below are real profit; the punishment is not counted.")


def _break_even_lines(be: float) -> list[str]:
    if not np.isfinite(be):
        return []
    if be > 0:
        return [f"The average trade earned {be:.2f} pips before costs, so a round-trip cost above {be:.2f} pips "
                f"would erase the profit.\n"]
    return [f"Even before costs the average trade lost {-be:.2f} pips, so there was no profit for costs to erase.\n"]


def _median(d: dict) -> float:
    return float(np.median(list(d.values()))) if d else float("nan")


def _cost_lines(m: dict) -> list[str]:
    """Result before costs, what the costs took and the cost per round trip (only when the model traded)."""
    mm = m["model"]
    if not mm["n_trades"]:
        return []
    gross, net, comm = m["gross_total_pnl_pct"], mm["total_pnl_pct"], m["commission_total_pct"]
    line = (f"Before costs the model made {gross:+.1f}%; costs took {gross - net:.1f}% of capital, of which "
            f"commission {comm:.1f}%.")
    if np.isfinite(m["cost_pips_median"]):
        line += (f" A round trip cost {m['cost_pips_median']:.2f} pips on average (commission "
                 f"{m['commission_pips_median']:.2f} pips).")
    return [line + "\n"]


def _evaluate_group(model, dev, datasets, picks, trading, style, shape, costs, ds) -> dict:
    run = lambda pol: run_days(pol, datasets, picks, trading, style, shape, costs)  # noqa: E731
    mres = run(NeuralPolicy(model, style, dev))
    daily, trades = apply_kill_switch(mres.daily, mres.trades, trading.max_drawdown_stop)
    tres = run(Textbook(style))
    tdaily, ttrades = apply_kill_switch(tres.daily, tres.trades, trading.max_drawdown_stop)
    p = mres.entries / mres.opportunities if mres.opportunities else 0.0
    rnd_totals = []
    rnd_daily = []
    for seed in range(N_RANDOM):
        r = run(RandomTrader(style, p, seed))
        rd, _ = apply_kill_switch(r.daily, r.trades, trading.max_drawdown_stop)
        rnd_totals.append(float(rd["pnl_pct"].sum()))
        rnd_daily.append(rd)
    order = np.argsort(rnd_totals)
    median_daily = rnd_daily[int(order[len(order) // 2])]
    total = float(daily["pnl_pct"].sum())
    lo, hi = block_bootstrap_ci(daily)
    dlo, dhi = paired_diff_ci(daily, tdaily)
    pip_of = {s["symbol"]: s["pip_size"] for s in ds.series}
    be = break_even_pips(trades, pip_of)
    cp, mp = cost_pips(trades, pip_of)
    mm = dict(daily_metrics(daily), **trade_metrics(trades, len(daily)), ci_lo=lo, ci_hi=hi)
    tm = dict(daily_metrics(tdaily), **trade_metrics(ttrades, len(tdaily)))
    metrics = dict(model=mm, textbook=tm, random_median_total_pnl_pct=float(np.median(rnd_totals)),
                   random_totals=rnd_totals, random_percentile=float(np.mean(np.array(rnd_totals) < total)),
                   diff_vs_textbook_ci=[dlo, dhi], break_even_pips=be,
                   break_even_pips_median=float(np.median(list(be.values()))) if be else float("nan"),
                   gross_total_pnl_pct=float(daily["gross_pnl_pct"].sum()),
                   commission_total_pct=float(sum(t["commission_pct"] for t in trades)),
                   cost_pips=cp, commission_pips=mp, cost_pips_median=_median(cp),
                   commission_pips_median=_median(mp),
                   entry_rate=p, realization=_realization(trades),
                   pieces_trades={k: float(np.mean([_piece_flags_trade(t)[k] for t in trades])) if trades else 0.0
                                  for k in PIECES},
                   pieces_all=_piece_rates_bars(ds, picks))
    return dict(metrics=metrics, daily=daily, trades=trades, tdaily=tdaily, rdaily=median_daily)


def _report_block(ds_name, group, res, trading, costs_on: bool) -> list[str]:
    m = res["metrics"]
    mm, tm = m["model"], m["textbook"]
    d = res["daily"]
    first, last = d["date"].min(), d["date"].max()
    lo, hi = mm["ci_lo"], mm["ci_hi"]
    verdict = ("convincingly positive" if lo > 0 else "convincingly negative" if hi < 0
               else "we cannot tell it apart from luck")
    money = mm["total_pnl_pct"] / 100 * trading.capital
    lines = [f"\n## {ds_name} — {group} instruments\n",
             f"Over {mm['n_days']} trading days ({first}–{last}) the model made {mm['total_pnl_pct']:+.1f}% of your "
             f"starting capital ({money:+,.0f} on {trading.capital:,.0f}). The 95% range is {lo:+.2f}% to {hi:+.2f}% "
             f"per day on average: {verdict}.\n"]
    if mm["n_trades"]:
        lines.append(f"It traded {mm['trades_per_week']:.1f} times per week; {100 * mm['win_rate']:.0f} out of 100 "
                     f"trades were winners (95% range {100 * mm['win_lo']:.0f}–{100 * mm['win_hi']:.0f}).\n")
    else:
        lines.append("It did not trade at all: it learned that staying out was best on these days.\n")
    lines.append(f"The textbook Rule-Set A made {tm['total_pnl_pct']:+.1f}% on the same days; doing nothing makes 0%.\n")
    lines.append(f"Against {N_RANDOM} random traders who took the same number of trades, the model beat "
                 f"{100 * m['random_percentile']:.0f}% of them.\n")
    lines.append(f"Its worst drop from a peak was {mm['max_dd_pct']:.1f}% of capital.\n")
    lines += _break_even_lines(m["break_even_pips_median"])
    if costs_on:
        lines += _cost_lines(m)
    r = m["realization"]
    lines.append(f"Most used entry: {_top(r['entry'])}. Most used stop: {_top(r['stop'])}. Most used target: "
                 f"{_top(r['target'])}. Most traded window: {_top(r['window'])}. Most swept pool: "
                 f"{_top(r['swept pool'])}.\n")
    lines.append("| | model | textbook |\n|---|---|---|")
    for key, label in (("total_pnl_pct", "total % of K"), ("mean_daily_pct", "mean % per day"),
                       ("sharpe", "Sharpe (yearly)"), ("max_dd_pct", "worst drop %"), ("n_trades", "trades"),
                       ("win_rate", "win rate"), ("avg_R", "average R"), ("profit_factor", "profit factor")):
        lines.append(f"| {label} | {_num(mm[key])} | {_num(tm[key])} |")
    pt, pa = m["pieces_trades"], m["pieces_all"]
    lines.append("\n**Shape pieces present** (in the model's trades vs on all bars of these days):\n")
    lines.append("| piece | in trades | all bars |\n|---|---|---|")
    for p in PIECES:
        lines.append(f"| {p} | {100 * pt[p]:.0f}% | {100 * pa[p]:.0f}% |")
    if mm["n_trades"]:
        kept = [p for p in PIECES[:5] if pt[p] >= 0.8]
        dropped = [p for p in PIECES[:5] if pt[p] < 0.8]
        lines.append(f"\nPieces the model kept (present in ≥ 80% of its trades): {', '.join(kept) or 'none'}; "
                     f"pieces it dropped: {', '.join(dropped) or 'none'}.\n")
    return lines


def _num(v) -> str:
    if isinstance(v, float):
        return "n/a" if not np.isfinite(v) else f"{v:.3g}"
    return str(v)


def _curve(daily: pd.DataFrame):
    g = daily.groupby("date")["pnl_pct"].sum().sort_index()
    return pd.to_datetime(g.index), g.cumsum().to_numpy()


def _charts(out: Path, res: dict, ds, shape: str) -> None:
    try:
        plot_equity({"model": _curve(res["daily"]), "textbook Rule-Set A": _curve(res["tdaily"]),
                     "random trader (median)": _curve(res["rdaily"])}, out / "equity.png",
                    f"{ds.name}: cumulative profit on unseen years")
        R = np.array([t["R"] for t in res["trades"]])
        plot_r_hist(R, out / "r_hist.png")
        plot_monthly(res["daily"], out / "monthly.png")
        r = res["metrics"]["realization"]
        plot_realization({"entry": r["entry"], "stop": r["stop"], "target": r["target"], "window": r["window"]},
                         out / "realization.png")
        if shape == "flexible":
            plot_pieces(res["metrics"]["pieces_trades"], res["metrics"]["pieces_all"], out / "pieces.png")
        trades = res["trades"]
        if trades:
            rng = np.random.default_rng(0)
            for k, idx in enumerate(sorted(rng.choice(len(trades), size=min(6, len(trades)), replace=False))):
                t = trades[int(idx)]
                d = ds.days[(ds.days["series"] == t["series"]) & (ds.days["label"] == t["day"])][0]
                sl = slice(int(d["first"]), int(d["first"]) + int(d["n"]))
                day = dict(O=np.asarray(ds.a["open"][sl]), H=np.asarray(ds.a["high"][sl]),
                           L=np.asarray(ds.a["low"][sl]), C=np.asarray(ds.a["close"][sl]),
                           levels=np.asarray(ds.a["levels"][sl]))
                plot_trade(day, t, out / f"trade_{k + 1}.png")
    except Exception as e:  # noqa: BLE001
        log.warning("chart drawing failed: %s", e)


def compare_models(names: list[str], split: str = "test") -> str:
    rows = []
    for n in names:
        card = read_card(n)
        ev = card.get("eval", {}).get(split)
        dn = do_nothing_label(card)
        if not ev:
            rows.append(f"| {n} | {card.get('management')} | {card.get('shape')} | {dn} | not evaluated on {split} "
                        f"| | | | |")
            continue
        first = card["datasets"][0]["name"]
        s = (ev.get(first) or {}).get("seen") or {}
        rows.append(f"| {n} | {card.get('management')} | {card.get('shape')} | {dn} | "
                    f"{s.get('total_pnl_pct', float('nan')):+.2f} | "
                    f"[{s.get('ci_lo', float('nan')):+.3f}, {s.get('ci_hi', float('nan')):+.3f}] | "
                    f"{s.get('trades_per_week', float('nan')):.1f} | {s.get('max_dd_pct', float('nan')):.1f} | "
                    f"{s.get('textbook_total_pnl_pct', float('nan')):+.2f} |")
    table = ("| model | management | shape | doing nothing | total % of K | 95% range per day | trades/week | "
             "worst drop % | textbook % |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    from .constants import RUNS_DIR

    path = Path(RUNS_DIR) / f"compare_{split}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# Model comparison ({split} years)\n\n{table}\n\n_Not financial advice._\n")
    return table
