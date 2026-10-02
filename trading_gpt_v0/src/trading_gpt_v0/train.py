"""Training orchestration: pre-training, warm start, PPO, early stopping, checkpoints, final (design §12).

resolve_device, lr_at, make_optimizer, _prepare_dir and the checkpoint pattern are adapted from
marketgpt/train.py.
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import logging
import math
import os
import shutil
import time
from dataclasses import asdict, replace

import numpy as np
import torch

from . import __version__
from .backtest import NeuralPolicy, run_days
from .baselines import Textbook
from .config import (
    ArchSpec,
    ModelSpec,
    TradingSpec,
    dataset_costs,
    load_model_spec,
    model_spec_from_dict,
    resolve_arch,
    resolve_costs,
    resolve_trading,
    resolve_train,
)
from .constants import FEATURE_VERSION, N_POS, TGPTError
from .dataset import DaySampler, load_dataset, val_subset
from .env import check_lot_commission
from .features import FEATURE_NAMES
from .policy import TradingPolicy
from .ppo import bc_step, collect_demos, idle_share, pretrain_step, ppo_update, punishment_at, rollout
from .registry import check_n_pos, load_checkpoint, model_dir, read_card, save_checkpoint, write_card
from .timeutil import label_to_date

log = logging.getLogger(__name__)

LOG_FIELDS = ["iter", "stage", "lr", "train_utility", "val_utility", "val_pnl", "val_trades_per_day",
              "policy_loss", "value_loss", "entropy", "approx_kl", "aux_loss", "elapsed_s", "train_idle_share",
              "punishment"]


def resolve_device(pref: str) -> str:
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(it: int, t) -> float:
    if it < t.warmup_iters:
        return t.lr * (it + 1) / t.warmup_iters
    progress = min(1.0, (it - t.warmup_iters) / max(1, t.iters - t.warmup_iters))
    r = t.min_lr_ratio
    return t.lr * (r + (1 - r) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model, t, lr: float):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": t.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(t.beta1, t.beta2), eps=1e-8)


def _prepare_dir(name: str, resume: bool, overwrite: bool):
    out = model_dir(name)
    if out.exists():
        if overwrite:
            shutil.rmtree(out)
        elif not resume:
            raise TGPTError(f"{out} already exists; use --resume to continue or --overwrite")
    elif resume:
        raise TGPTError(f"nothing to resume: {out} does not exist")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_log_row(out, row: dict) -> None:
    path = out / "train_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def _read_log(out) -> list[dict]:
    path = out / "train_log.csv"
    if not path.exists():
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def load_datasets(spec: ModelSpec):
    datasets = [load_dataset(r.name) for r in spec.datasets]
    intervals = {ds.spec.interval for ds in datasets}
    if len(intervals) > 1:
        raise TGPTError(f"model {spec.name}: all datasets must share one interval, got {sorted(intervals)}")
    return datasets


class Context:
    """Everything a training run needs, resolved once."""

    def __init__(self, spec: ModelSpec, tspec, device, costs: list | None = None):
        self.spec, self.tspec = spec, tspec
        self.datasets = load_datasets(spec)
        self.weights = [r.weight for r in spec.datasets]
        self.arch = resolve_arch(spec, self.datasets[0].spec.interval)
        self.trading = resolve_trading(spec)
        if costs is not None:  # a final model reuses its parent's costs
            self.costs = copy.deepcopy(costs)
        else:
            self.costs = [resolve_costs(spec, dataset_costs(ds.name, ds.spec.costs)) for ds in self.datasets]
        check_lot_commission(self.datasets, self.costs)
        self.dev = resolve_device(device or tspec.device)
        self.style, self.shape = spec.management, spec.shape

    def run(self, policy, picks):
        return run_days(policy, self.datasets, picks, self.trading, self.style, self.shape, self.costs)

    def payload(self, model, it, best) -> dict:
        return {"model_state": model.state_dict(), "arch": asdict(self.arch), "model_spec": asdict(self.spec),
                "trading": asdict(self.trading), "costs": self.costs, "feature_version": FEATURE_VERSION,
                "n_pos": N_POS,
                "feature_names": FEATURE_NAMES, "management": self.style, "shape": self.shape,
                "datasets": [{"name": ds.name, "weight": w, "spec": ds.meta["spec"],
                              "symbols": {s["symbol"]: [s["asset_class"], s["pip_size"], s["lot_size"]]
                                          for s in ds.series}} for ds, w in zip(self.datasets, self.weights)],
                "iter": it, "best_val_utility": best}


def val_picks(ctx: Context, splits=(1,)):
    out = []
    for di, ds in enumerate(ctx.datasets):
        out.append([(di, int(r)) for r in val_subset(ds, ctx.tspec.val_days, splits)])
    return out


def val_score(ctx: Context, policy, vpicks) -> dict:
    util, pnl, tpd = 0.0, 0.0, 0.0
    for w, picks in zip(ctx.weights, vpicks):
        if not picks:
            continue
        d = ctx.run(policy, picks).daily
        util += w * float(d["utility"].mean())
        pnl += w * float(d["pnl_pct"].mean())
        tpd += w * float(d["n_trades"].mean())
    return dict(val_utility=util, val_pnl=pnl, val_trades_per_day=tpd)


# ------------------------------------------------------------------------------------------ main entry


def train_model(name: str, resume: bool = False, overwrite: bool = False, final: bool = False,
                iters: int | None = None, device: str | None = None) -> str:
    if final:
        return _train_final(name, resume, overwrite, device)
    spec = load_model_spec(name)
    tspec = resolve_train(spec)
    if iters is not None:
        tspec = replace(tspec, iters=iters)
    ctx = Context(spec, tspec, device)
    out = _prepare_dir(name, resume, overwrite)
    handler = logging.FileHandler(out / "train.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        _run(ctx, name, out, resume, splits=(0,), validate=True)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    return name


def _init_model(ctx: Context) -> TradingPolicy:
    model = TradingPolicy(ctx.arch, len(ctx.trading.size_menu)).to(ctx.dev)
    if ctx.spec.init_from:
        parent = load_checkpoint(model_dir(ctx.spec.init_from) / "best.pt")
        check_n_pos(parent, f"init_from {ctx.spec.init_from}")
        if (parent["arch"] != asdict(ctx.arch) or parent["feature_version"] != FEATURE_VERSION
                or parent["trading"]["size_menu"] != ctx.trading.size_menu):
            raise TGPTError(f"init_from {ctx.spec.init_from}: architecture, features or size_menu differ")
        model.load_state_dict(parent["model_state"])
    return model


def _run(ctx: Context, name: str, out, resume: bool, splits, validate: bool, fixed_iters: int | None = None,
         parent: str | None = None):
    t = ctx.tspec
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    model = _init_model(ctx)
    sampler = DaySampler(ctx.datasets, ctx.weights, rng, shape=ctx.shape, splits=splits)
    any_sampler = DaySampler(ctx.datasets, ctx.weights, rng, shape="flexible", splits=splits)
    iters = fixed_iters if fixed_iters is not None else t.iters
    stage, step, best, bad, best_iter = "pretrain", 0, -math.inf, 0, 0
    opt_state = None
    if resume and (out / "last.pt").exists():
        st = load_checkpoint(out / "last.pt")
        check_n_pos(st, f"the run in {out}")
        model.load_state_dict(st["model_state"])
        stage, step, best, bad, best_iter = st["stage"], st["stage_step"], st["best"], st["bad"], st["best_iter"]
        opt_state = st.get("optimizer_state")
        rng.bit_generator.state = st["np_rng_state"]
        torch.set_rng_state(st["torch_rng_state"])
        log.info("resumed at stage %s step %d", stage, step)
    vpicks = val_picks(ctx) if validate else None
    t0 = time.time()
    log.info("training %s (%s, %s) on %s: %d params, device %s", name, ctx.shape, ctx.style,
             [d.name for d in ctx.datasets], model.n_params(), ctx.dev)

    def save_last(stage_, step_, opt_):
        last = ctx.payload(model, step_, best)
        last.update(optimizer_state=opt_.state_dict() if opt_ is not None else None, stage=stage_,
                    stage_step=step_, bad=bad, best=best, best_iter=best_iter, np_rng_state=rng.bit_generator.state,
                    torch_rng_state=torch.get_rng_state())
        save_checkpoint(out / "last.pt", last)

    # stage 1: pre-training on the auxiliary forecast
    if stage == "pretrain":
        opt = make_optimizer(model, t, t.lr)
        for s in range(step, t.pretrain_steps):
            loss = pretrain_step(model, opt, any_sampler.sample(t.days_per_iter), ctx.datasets, ctx.dev, t.grad_clip)
            if (s + 1) % 50 == 0 or s + 1 == t.pretrain_steps:
                log.info("pretrain %d/%d aux loss %.4f", s + 1, t.pretrain_steps, loss)
                _write_log_row(out, dict(iter=s + 1, stage="pretrain", lr=t.lr, aux_loss=loss,
                                         elapsed_s=time.time() - t0))
        stage, step = "bc", 0
        save_last(stage, step, None)

    # stage 2: warm start by imitating the textbook rules
    if stage == "bc":
        bc_picks = sampler.sample(t.bc_days)
        demos = collect_demos(ctx.datasets, bc_picks, ctx.trading, ctx.style, ctx.shape, ctx.costs)
        by_day: dict[int, list[int]] = {}
        for k, r in enumerate(demos):
            by_day.setdefault(r["day"], []).append(k)
        log.info("warm start: %d demonstration decisions (%d entries) on %d days", len(demos),
                 sum(1 for r in demos if r["action"][0] > 0), len(bc_picks))
        opt = make_optimizer(model, t, t.lr)
        days = np.arange(len(bc_picks))
        for s in range(t.bc_steps):
            ids = [int(d) for d in rng.choice(days, size=min(t.days_per_iter, len(days)), replace=False)]
            loss = bc_step(model, opt, demos, by_day, bc_picks, ctx.datasets, ids, ctx.style, t, ctx.dev)
            if (s + 1) % 50 == 0 or s + 1 == t.bc_steps:
                log.info("warm start %d/%d loss %.4f", s + 1, t.bc_steps, loss)
                _write_log_row(out, dict(iter=s + 1, stage="bc", lr=t.lr, policy_loss=loss,
                                         elapsed_s=time.time() - t0))
        stage, step = "ppo", 0
        if validate:
            sc = val_score(ctx, NeuralPolicy(model, ctx.style, ctx.dev), vpicks)
            best, best_iter = sc["val_utility"], 0
            save_checkpoint(out / "best.pt", ctx.payload(model, 0, best))
            log.info("after warm start: val utility %.4f, pnl %.4f%%/day", sc["val_utility"], sc["val_pnl"])
        save_last(stage, step, None)

    # stage 3: PPO
    opt = make_optimizer(model, t, lr_at(0, replace(t, iters=iters)))
    if opt_state is not None and stage == "ppo" and step > 0:
        opt.load_state_dict(opt_state)
    tt = replace(t, iters=iters)
    it = step
    while it < iters:
        lr = lr_at(it, tt)
        for g in opt.param_groups:
            g["lr"] = lr
        ent_coef = t.entropy_start + (t.entropy_end - t.entropy_start) * it / max(1, iters - 1)
        punishment = punishment_at(t, it, iters)
        picks = sampler.sample(t.days_per_iter)
        gen = torch.Generator(device=ctx.dev).manual_seed(t.seed * 100003 + it)
        res = rollout(model, ctx.datasets, picks, ctx.trading, ctx.style, ctx.shape, ctx.costs, ctx.dev, gen)
        stats = ppo_update(model, opt, res, picks, ctx.datasets, ctx.style, t, ent_coef, ctx.dev, rng,
                           punishment=punishment)
        it += 1
        train_util = float(res.daily["utility"].mean())
        idle = idle_share(res.records, res.daily)
        if it % 10 == 0:
            log.info("iter %d/%d train utility %.4f trades/day %.2f idle %.0f%% punishment %.4f entropy %.3f "
                     "kl %.4f", it, iters, train_util, float(res.daily["n_trades"].mean()), 100 * idle, punishment,
                     stats["entropy"], stats["approx_kl"])
        if it % t.eval_every == 0 or it == iters:
            row = dict(iter=it, stage="ppo", lr=lr, train_utility=train_util, train_idle_share=idle,
                       punishment=punishment, elapsed_s=time.time() - t0, **stats)
            if validate:
                sc = val_score(ctx, NeuralPolicy(model, ctx.style, ctx.dev), vpicks)
                row.update(sc)
                if sc["val_utility"] > best + 1e-4:
                    best, bad, best_iter = sc["val_utility"], 0, it
                    save_checkpoint(out / "best.pt", ctx.payload(model, it, best))
                    log.info("iter %d: val utility %.4f (new best), pnl %.4f%%/day", it, best, sc["val_pnl"])
                else:
                    bad += 1
                    log.info("iter %d: val utility %.4f (best %.4f, %d/%d)", it, sc["val_utility"], best, bad,
                             t.patience)
            _write_log_row(out, row)
            save_last("ppo", it, opt)
            if validate and bad >= t.patience:
                log.info("early stopping at iteration %d", it)
                break
    if not validate:
        save_checkpoint(out / "best.pt", ctx.payload(model, it, None))
    wall = time.time() - t0
    _finish_card(ctx, name, out, model, it, best_iter, best, wall, validate, parent, vpicks)


def _finish_card(ctx, name, out, model, iters_run, best_iter, best, wall, validate, parent, vpicks):
    t = ctx.tspec
    ck = load_checkpoint(out / "best.pt")
    model.load_state_dict(ck["model_state"])
    tb_util = None
    if validate:
        tb_util = val_score(ctx, Textbook(ctx.style), vpicks)["val_utility"]
    card = {
        "name": name, "created_utc": _now(), "version": __version__, "preset": ctx.spec.architecture,
        "arch": asdict(ctx.arch), "n_params": model.n_params(), "feature_version": FEATURE_VERSION,
        "shape": ctx.shape, "management": ctx.style, "trading": asdict(ctx.trading), "costs": ctx.costs,
        "init_from": ctx.spec.init_from, "final": not validate, "parent": parent,
        "datasets": [{"name": ds.name, "weight": w, "n_series": len(ds.series),
                      "n_train_days": int(len(ds.day_rows((0,) if validate else (0, 1))))}
                     for ds, w in zip(ctx.datasets, ctx.weights)],
        "training": {"pretrain_steps": t.pretrain_steps, "bc_steps": t.bc_steps, "iters_run": iters_run,
                     "best_iter": best_iter, "best_val_utility": best if validate else None,
                     "textbook_val_utility": tb_util, "donothing_val_utility": 0.0 if validate else None,
                     "wall_time_s": wall, "device": ctx.dev, "do_nothing": t.do_nothing,
                     "do_nothing_punishment": t.do_nothing_punishment, "do_nothing_fade": t.do_nothing_fade},
        "notes": [],
        "eval": {},
    }
    if validate and best <= 0:
        card["notes"].append("did not beat doing nothing on validation")
    if not validate:
        last_label = max(int(ds.days["label"][ds.day_rows((0, 1))].max()) for ds in ctx.datasets)
        card["trained_through"] = label_to_date(last_label)
    write_card(name, card)
    try:
        from .plots import plot_training_curves

        plot_training_curves(_read_log(out), tb_util, out / "training_curves.png")
    except Exception as e:  # noqa: BLE001
        log.warning("could not draw training curves: %s", e)
    log.info("done: best iteration %d, val utility %s, textbook %s", best_iter,
             f"{best:.4f}" if validate else "n/a", f"{tb_util:.4f}" if tb_util is not None else "n/a")


def _train_final(parent: str, resume: bool, overwrite: bool, device) -> str:
    card = read_card(parent)
    if card.get("final"):
        raise TGPTError(f"{parent} is already a final model")
    pck = load_checkpoint(model_dir(parent) / "best.pt")
    check_n_pos(pck, f"model {parent}")
    spec = model_spec_from_dict(pck["model_spec"])
    tspec = resolve_train(spec)
    name = f"{parent}-final"
    spec = replace(spec, name=name, init_from=None)
    ctx = Context(spec, tspec, device, costs=pck["costs"])
    out = _prepare_dir(name, resume, overwrite)
    _run(ctx, name, out, resume, splits=(0, 1), validate=False,
         fixed_iters=max(1, int(card["training"]["best_iter"])), parent=parent)
    return name
