"""Out-of-sample evaluation: next-bar likelihood and multi-step path forecasts vs baselines (§12)."""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from .baselines import gaussian_random_walk, unigram_rollout
from .config import EvalSpec, model_spec_from_dict, resolve_eval
from .constants import MarketGPTError
from .dataset import GROUPS, TokenDataset, eval_windows, load_dataset, origin_context, select_origins
from .generate import sample_paths
from .metrics import coverage, crps_samples, direction_hits, interval_width, pit_values, vol_rank_corr, wilson
from .plots import plot_calibration, plot_fan, plot_pit
from .registry import load_model, model_dir, read_card, write_card
from .train import nll_over_windows, resolve_device

log = logging.getLogger(__name__)

METHODS = ("model", "unigram", "gaussian")
METHOD_LABELS = {"model": "MarketGPT", "unigram": "no-context baseline",
                 "gaussian": "random-walk baseline"}


def _model_paths(model, tok, contexts, ev: EvalSpec, device) -> np.ndarray:
    """Model price paths [M, N, H]; contexts grouped by length, batched by gen_batch_rows."""
    out = np.empty((len(contexts), ev.n_paths, ev.horizon))
    by_len = defaultdict(list)
    for i, c in enumerate(contexts):
        by_len[len(c["ret"])].append(i)
    per_batch = max(1, ev.gen_batch_rows // ev.n_paths)
    batch_no = 0
    for length in sorted(by_len):
        idx = by_len[length]
        for s in range(0, len(idx), per_batch):
            chunk = idx[s:s + per_batch]
            paths = sample_paths(model, tok, [contexts[i] for i in chunk], ev.horizon, ev.n_paths,
                                 ev.temperature, seed=ev.seed + batch_no, device=device)
            out[chunk] = paths.prices
            batch_no += 1
    return out


def _path_metrics(prices: dict, contexts, ev: EvalSpec) -> dict:
    p0 = np.array([c["price"] for c in contexts])
    sig = np.array([c["sigma"] for c in contexts])
    fut = np.stack([c["future"] for c in contexts])
    rng = np.random.default_rng(ev.seed)
    res = {}
    for h in ev.report_horizons:
        y = np.log(fut[:, h - 1] / p0)
        scale = sig * np.sqrt(h)
        per = {}
        for meth in METHODS:
            X = np.log(prices[meth][:, :, h - 1] / p0[:, None])
            k, n = direction_hits(X, y)
            lo, hi = wilson(k, n)
            pit = pit_values(X, y, rng)
            per[meth] = {
                "scaled_crps": float(np.mean(crps_samples(X, y) / scale)),
                "coverage": {str(c): float(np.mean(coverage(X, y, c))) for c in ev.interval_levels},
                "width_80_scaled": float(np.mean(interval_width(X, 0.8) / scale)),
                "pit_hist": np.histogram(pit, bins=10, range=(0, 1))[0].tolist(),
                "direction_acc": k / n if n else float("nan"),
                "direction_ci": [lo, hi],
                "direction_n": n,
                "vol_rank_corr": vol_rank_corr(X, y),
            }
        for meth in ("model", "unigram"):
            per[meth]["skill_vs_gaussian"] = 1 - per[meth]["scaled_crps"] / per["gaussian"]["scaled_crps"]
        per["model"]["skill_vs_unigram"] = 1 - per["model"]["scaled_crps"] / per["unigram"]["scaled_crps"]
        res[str(h)] = per
    return res


def _evaluate_group(model, tok, ds: TokenDataset, split, group, ev: EvalSpec, L, device):
    windows = eval_windows(ds, split, group, L)
    if not windows:
        return None, None
    nll = nll_over_windows(model, ds, windows, device, collect=True)
    ts, m_nll, u_nll = nll.pop("per_target")
    years = np.array([dt.datetime.fromtimestamp(int(t), tz=dt.timezone.utc).year for t in ts])
    by_year = [{"dataset": ds.name, "group": group, "year": int(y), "n_targets": int((years == y).sum()),
                "ce_model": float(m_nll[years == y].mean()), "ce_unigram": float(u_nll[years == y].mean())}
               for y in np.unique(years)]
    lik = {"n_targets": nll["n_r"], "ce_ret": nll["ce_ret"], "ce_vol": nll["ce_vol"],
           "ce_ret_unigram": nll["uni_ce_ret"], "ce_vol_unigram": nll["uni_ce_vol"],
           "edge_nats": nll["uni_ce_ret"] - nll["ce_ret"],
           "edge_bits": (nll["uni_ce_ret"] - nll["ce_ret"]) / np.log(2),
           "perplexity": float(np.exp(nll["ce_ret"])), "perplexity_unigram": float(np.exp(nll["uni_ce_ret"]))}
    result = {"likelihood": lik, "report_horizons": list(ev.report_horizons), "n_origins": 0,
              "horizons": {}}
    origins = select_origins(ds, split, group, ev.horizon, ev.origin_stride, ev.max_origins, ev.seed)
    if origins:
        contexts = [origin_context(ds, si, o, L, ev.horizon) for si, o in origins]
        prices = {
            "model": _model_paths(model, tok, contexts, ev, device),
            "unigram": unigram_rollout(tok, contexts, ds.unigram, ev.horizon, ev.n_paths, ev.seed).prices,
            "gaussian": gaussian_random_walk(contexts, ev.horizon, ev.n_paths, ev.seed),
        }
        result["n_origins"] = len(origins)
        result["horizons"] = _path_metrics(prices, contexts, ev)
        result["_plot"] = (origins, contexts, prices["model"])
    return result, by_year


def evaluate_model(name: str, split: str = "test", device: str | None = None) -> Path:
    card = read_card(name)
    if card.get("final"):
        raise MarketGPTError("final models have no out-of-sample data; evaluate the parent "
                             f"({card.get('parent')})")
    dev = resolve_device(device or "auto")
    model, tok, ckpt = load_model(name, dev)
    spec = model_spec_from_dict(ckpt["model_spec"])
    L = model.arch.context_len
    out = model_dir(name) / "eval" / split
    out.mkdir(parents=True, exist_ok=True)
    metrics, years, summary = {}, [], {}
    fan_done = False
    for info in ckpt["datasets"]:
        ds = load_dataset(info["name"])
        ev = resolve_eval(spec, ds.interval, L)
        metrics[ds.name], summary[ds.name] = {}, {}
        for group in GROUPS:
            log.info("evaluating %s on %s/%s/%s", name, ds.name, split, group)
            res, by_year = _evaluate_group(model, tok, ds, split, group, ev, L, dev)
            if res is None:
                metrics[ds.name][group] = None
                summary[ds.name][group] = None
                continue
            years.extend(by_year)
            plot_data = res.pop("_plot", None)
            metrics[ds.name][group] = res
            summary[ds.name][group] = _card_summary(res)
            if plot_data and group == "seen" and not fan_done:
                _plots(out, ds, plot_data, res, ev, name)
                fan_done = True
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)
    _write_years(out / "ce_by_year.csv", years)
    (out / "report.md").write_text(_report(name, split, metrics, years))
    card.setdefault("eval", {})[split] = summary
    write_card(name, card)
    return out


def _card_summary(res: dict) -> dict:
    lik = res["likelihood"]
    hz = {}
    for h, per in res["horizons"].items():
        m = per["model"]
        hz[h] = {"model_scaled_crps": m["scaled_crps"], "skill_vs_gaussian": m["skill_vs_gaussian"],
                 "skill_vs_unigram": m["skill_vs_unigram"], "coverage_80": m["coverage"].get("0.8"),
                 "direction_acc": m["direction_acc"]}
    return {"ce_ret": lik["ce_ret"], "edge_nats": lik["edge_nats"],
            "report_horizons": res["report_horizons"], "horizons": hz}


def _plots(out: Path, ds: TokenDataset, plot_data, res: dict, ev: EvalSpec, name: str) -> None:
    origins, contexts, model_prices = plot_data
    rng = np.random.default_rng(ev.seed)
    picks = sorted(rng.choice(len(origins), min(6, len(origins)), replace=False))
    for k, i in enumerate(picks, start=1):
        si, o = origins[i]
        s = ds.series[si]
        off = s["offset"]
        hist = np.asarray(ds.arrays["close"][off + max(0, o - 59): off + o + 1], dtype=float)
        date = dt.datetime.fromtimestamp(int(ds.arrays["ts"][off + o]), tz=dt.timezone.utc)
        plot_fan(hist, model_prices[i], out / f"fan_{k}.png",
                 f"{s['symbol']} from {date:%Y-%m-%d} - {name}", realized=contexts[i]["future"])
    top = str(max(ev.report_horizons))
    per = res["horizons"][top]
    levels = sorted(float(c) for c in ev.interval_levels)
    cov = {METHOD_LABELS[m]: [per[m]["coverage"][str(c)] for c in levels] for m in METHODS}
    plot_calibration(levels, cov, out / "calibration.png", f"Calibration at {top} bars ahead")
    plot_pit({METHOD_LABELS[m]: np.array(per[m]["pit_hist"]) for m in METHODS}, out / "pit.png",
             f"PIT histograms at {top} bars ahead")


def _write_years(path: Path, rows: list[dict]) -> None:
    fields = ["dataset", "group", "year", "n_targets", "ce_model", "ce_unigram"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _f(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _report(name: str, split: str, metrics: dict, years: list[dict]) -> str:
    L = [f"# Evaluation of `{name}` on the {split} split", ""]
    L += ["Everything here is **out of sample**: the model never trained on these bars. "
          "`seen` = instruments the model trained on (earlier periods); "
          "`unseen` = instruments it never saw at all.", ""]
    L += ["## 1. Next-bar likelihood (like an LLM's perplexity; lower is better)", "",
          "| dataset | group | targets | CE model | CE no-context baseline | edge (nats) | edge (bits) |",
          "|---|---|---|---|---|---|---|"]
    for dsn, groups in metrics.items():
        for g, res in groups.items():
            if res is None:
                L.append(f"| {dsn} | {g} | n/a | | | | |")
                continue
            lk = res["likelihood"]
            L.append(f"| {dsn} | {g} | {lk['n_targets']:,} | {_f(lk['ce_ret'])} | "
                     f"{_f(lk['ce_ret_unigram'])} | {_f(lk['edge_nats'])} | {_f(lk['edge_bits'])} |")
    L += ["", "## 2. Multi-step price forecasts", ""]
    for dsn, groups in metrics.items():
        for g, res in groups.items():
            if not res or not res["horizons"]:
                continue
            L += [f"### {dsn} / {g} ({res['n_origins']} forecast origins)", "",
                  "| horizon | method | scaled CRPS (lower better) | skill vs random walk | "
                  "50% cov | 80% cov | 90% cov | 80% width | direction acc (95% CI) | vol rank corr |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for h, per in res["horizons"].items():
                for meth in METHODS:
                    m = per[meth]
                    cov = m["coverage"]
                    ci = m["direction_ci"]
                    L.append(
                        f"| {h} | {METHOD_LABELS[meth]} | {_f(m['scaled_crps'])} | "
                        f"{_f(m.get('skill_vs_gaussian'), 3) if meth != 'gaussian' else '-'} | "
                        f"{_f(cov.get('0.5'), 3)} | {_f(cov.get('0.8'), 3)} | {_f(cov.get('0.9'), 3)} | "
                        f"{_f(m['width_80_scaled'], 3)} | {_f(m['direction_acc'], 3)} "
                        f"({_f(ci[0], 3)}-{_f(ci[1], 3)}) | {_f(m['vol_rank_corr'], 3)} |")
            L.append("")
            L += _plain_english(res)
    if years:
        L += ["## 3. Cross-entropy by year", "", "| dataset | group | year | targets | CE model | CE baseline |",
              "|---|---|---|---|---|---|"]
        for r in years:
            L.append(f"| {r['dataset']} | {r['group']} | {r['year']} | {r['n_targets']:,} | "
                     f"{_f(r['ce_model'])} | {_f(r['ce_unigram'])} |")
    L += ["", "## 4. Charts", "", "- `fan_*.png`: example forecasts vs what actually happened",
          "- `calibration.png`: promised vs actual coverage of forecast ranges",
          "- `pit.png`: calibration histograms (flat = honest probabilities)", "",
          "_Probabilistic estimates, not financial advice._", ""]
    return "\n".join(L)


def _plain_english(res: dict) -> list[str]:
    lines = ["**In plain words:**", ""]
    lk = res["likelihood"]
    better = "better" if lk["edge_nats"] > 0 else "worse"
    lines.append(f"- Predicting the very next bar, the model is {better} than a guess that ignores "
                 f"history (edge {_f(lk['edge_nats'])} nats per bar).")
    for h, per in res["horizons"].items():
        m = per["model"]
        k = round(100 * m["coverage"].get("0.8", float("nan"))) if "0.8" in m["coverage"] else None
        if k is not None:
            lines.append(f"- {h} bars ahead: out of every 100 cases, the model's 80% range contained the "
                         f"real outcome {k} times (ideal: 80).")
        skill = m["skill_vs_gaussian"]
        word = "lower" if skill >= 0 else "higher"
        lines.append(f"- {h} bars ahead: compared with a simple random-walk rule, the model's forecast "
                     f"error is {abs(skill) * 100:.1f}% {word}.")
        lines.append(f"- {h} bars ahead: it called the direction (up/down) right "
                     f"{_f(m['direction_acc'] * 100, 1)}% of the time (50% = coin flip).")
    lines.append("")
    return lines
