"""Training loop, early stopping, checkpoints, final retraining and model cards (§10)."""

from __future__ import annotations

import collections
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
from .config import (
    ModelArch,
    ModelSpec,
    TrainSpec,
    load_model_spec,
    model_spec_from_dict,
    resolve_arch,
    resolve_eval,
    resolve_train,
)
from .constants import MarketGPTError
from .dataset import TokenDataset, TrainSampler, collate_windows, eval_windows, load_dataset, quick_val_windows
from .model import MarketGPT, compute_loss
from .plots import plot_training_curves
from .registry import load_checkpoint, model_dir, read_card, save_checkpoint, write_card
from .tokenizer import TokenizerSpec, check_same_spec

log = logging.getLogger(__name__)

LOG_FIELDS = ["step", "lr", "train_loss", "train_ce_ret", "train_ce_vol", "val_ce_ret", "val_ce_vol",
              "tokens_seen", "elapsed_s"]
TORCH_KEYS = ("ret_in", "vol_in", "ret_tgt", "vol_tgt", "interval_id", "asset_id")


def resolve_device(pref: str) -> str:
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def batch_to_torch(batch: dict, device: str) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(batch[k])).to(device) for k in TORCH_KEYS}


def _autocast(device: str):
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


# --------------------------------------------------------------------------------------------
# Likelihood over evaluation windows (shared with evaluate.py)
# --------------------------------------------------------------------------------------------


@torch.no_grad()
def nll_over_windows(model: MarketGPT, ds: TokenDataset, windows, device: str, batch_size: int = 64,
                     collect: bool = False) -> dict:
    """Sums of model and unigram NLL over every scored target of `windows`."""
    model.eval()
    uni_r = np.log(np.asarray(ds.unigram["ret"]))
    uni_v = np.log(np.asarray(ds.unigram["vol"]))
    out = {"sum_r": 0.0, "n_r": 0, "sum_v": 0.0, "n_v": 0, "uni_r": 0.0, "uni_v": 0.0}
    per_ts, per_model, per_uni = [], [], []
    for i in range(0, len(windows), batch_size):
        batch = collate_windows(ds, windows[i:i + batch_size])
        tb = batch_to_torch(batch, device)
        with _autocast(device):
            nll_r, nll_v, mask_r, mask_v = compute_loss(model, tb, reduction="none")
        nll_r, nll_v = nll_r.float().cpu().numpy(), nll_v.float().cpu().numpy()
        mask_r, mask_v = mask_r.cpu().numpy(), mask_v.cpu().numpy()
        rt, vt = batch["ret_tgt"], batch["vol_tgt"]
        out["sum_r"] += float(nll_r[mask_r].sum())
        out["n_r"] += int(mask_r.sum())
        out["sum_v"] += float(nll_v[mask_v].sum())
        out["n_v"] += int(mask_v.sum())
        out["uni_r"] += float(-uni_r[rt[mask_r]].sum())
        out["uni_v"] += float(-uni_v[vt[mask_v]].sum())
        if collect:
            per_ts.append(batch["tgt_ts"][mask_r])
            per_model.append(nll_r[mask_r])
            per_uni.append(-uni_r[rt[mask_r]])
    out["ce_ret"] = out["sum_r"] / out["n_r"] if out["n_r"] else float("nan")
    out["ce_vol"] = out["sum_v"] / out["n_v"] if out["n_v"] else float("nan")
    out["uni_ce_ret"] = out["uni_r"] / out["n_r"] if out["n_r"] else float("nan")
    out["uni_ce_vol"] = out["uni_v"] / out["n_v"] if out["n_v"] else float("nan")
    if collect:
        out["per_target"] = (np.concatenate(per_ts) if per_ts else np.zeros(0, np.int64),
                             np.concatenate(per_model) if per_model else np.zeros(0),
                             np.concatenate(per_uni) if per_uni else np.zeros(0))
    return out


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def lr_at(step: int, t: TrainSpec) -> float:
    if step < t.warmup_steps:
        return t.lr * (step + 1) / t.warmup_steps
    progress = min(1.0, (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps))
    r = t.min_lr_ratio
    return t.lr * (r + (1 - r) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model: MarketGPT, t: TrainSpec, device: str) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": t.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    kwargs = {"fused": True} if device == "cuda" else {}
    return torch.optim.AdamW(groups, lr=t.lr, betas=(t.beta1, t.beta2), eps=1e-8, **kwargs)


def _dataset_info(ds: TokenDataset, weight: float) -> dict:
    spec = ds.meta["spec"]
    return {"name": ds.name, "weight": weight, "interval": spec["interval"],
            "calendar": spec["calendar"], "source": spec["source"], "unigram": ds.unigram,
            "symbols": {s["base_symbol"]: s["asset_class"] for s in ds.series}}


def _payload(model, arch, tok_dict, spec: ModelSpec, step, best, datasets, weights) -> dict:
    raw = getattr(model, "_orig_mod", model)
    return {"model_state": raw.state_dict(), "arch": asdict(arch), "tokenizer": tok_dict,
            "model_spec": asdict(spec), "step": step, "best_val_ce_ret": best,
            "datasets": [_dataset_info(ds, w) for ds, w in zip(datasets, weights)]}


def _attach_file_log(out_dir) -> logging.Handler:
    handler = logging.FileHandler(out_dir / "train.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def _prepare_dir(name: str, resume: bool, overwrite: bool):
    out = model_dir(name)
    if out.exists():
        if overwrite:
            shutil.rmtree(out)
        elif not resume:
            raise MarketGPTError(f"{out} already exists; use --resume to continue or --overwrite")
    elif resume:
        raise MarketGPTError(f"nothing to resume: {out} does not exist")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_datasets(spec: ModelSpec) -> list[TokenDataset]:
    datasets = [load_dataset(r.name) for r in spec.datasets]
    current = TokenizerSpec().to_dict()
    for ds in datasets:
        check_same_spec(ds.tokenizer_spec, current, f"dataset {ds.name}")
    return datasets


def _write_log_row(out_dir, row: dict) -> None:
    path = out_dir / "train_log.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in LOG_FIELDS})


def _read_log(out_dir) -> list[dict]:
    path = out_dir / "train_log.csv"
    if not path.exists():
        return []
    with open(path) as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------------


def train_model(name: str, resume: bool = False, overwrite: bool = False, final: bool = False,
                max_steps: int | None = None, device: str | None = None) -> str:
    if final:
        return _train_final(name, resume=resume, overwrite=overwrite, device=device)
    spec = load_model_spec(name)
    arch = resolve_arch(spec)
    tspec = resolve_train(spec)
    if max_steps is not None:
        tspec = replace(tspec, max_steps=max_steps)
    if device:
        tspec = replace(tspec, device=device)
    datasets = _load_datasets(spec)
    weights = [r.weight for r in spec.datasets]
    for ds in datasets:
        resolve_eval(spec, ds.interval, arch.context_len)  # fail early on bad horizons
    out = _prepare_dir(name, resume, overwrite)
    handler = _attach_file_log(out)
    try:
        _run_training(name, spec, arch, tspec, datasets, weights, out, resume)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    return name


def _run_training(name, spec, arch, tspec, datasets, weights, out, resume):
    dev = resolve_device(tspec.device)
    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(tspec.seed)
    rng = np.random.default_rng(tspec.seed)
    tok_dict = TokenizerSpec().to_dict()
    model = MarketGPT(arch, TokenizerSpec()).to(dev)
    if spec.init_from:
        parent = load_checkpoint(model_dir(spec.init_from) / "best.pt")
        if parent["arch"] != asdict(arch) or parent["tokenizer"] != tok_dict:
            raise MarketGPTError(f"init_from {spec.init_from}: architecture/tokenizer differ")
        model.load_state_dict(parent["model_state"])
    sampler = TrainSampler(datasets, weights, arch.context_len, rng, mode="train")
    qval = []
    for ds in datasets:
        wins = quick_val_windows(ds, arch.context_len, tspec.eval_windows)
        if not wins:
            raise MarketGPTError(f"dataset {ds.name} has no validation data (check split dates)")
        qval.append(wins)
    opt = make_optimizer(model, tspec, dev)
    step, best, bad, best_step = 0, float("inf"), 0, 0
    if resume and (out / "last.pt").exists():
        st = load_checkpoint(out / "last.pt")
        model.load_state_dict(st["model_state"])
        opt.load_state_dict(st["optimizer_state"])
        step, best, bad, best_step = st["step"], st["best"], st["bad"], st.get("best_step", 0)
        rng.bit_generator.state = st["np_rng_state"]
        torch.set_rng_state(st["torch_rng_state"])
        log.info("resumed from step %d", step)
    run_model = torch.compile(model) if tspec.compile else model

    log.info("training %s on %s: %d params, device %s", name, [d.name for d in datasets],
             model.n_params(), dev)
    t0 = time.time()
    recent = collections.deque(maxlen=10)
    tokens_step = tspec.batch_size * arch.context_len
    while step < tspec.max_steps:
        lr = lr_at(step, tspec)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = batch_to_torch(sampler.sample(tspec.batch_size), dev)
        run_model.train()
        with _autocast(dev):
            loss, ce_r, ce_v = compute_loss(run_model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tspec.grad_clip)
        opt.step()
        step += 1
        recent.append((loss.item(), ce_r.item(), ce_v.item()))
        if step % 10 == 0:
            m = np.mean(recent, axis=0)
            el = time.time() - t0
            log.info("step %d loss %.4f ce_ret %.4f ce_vol %.4f lr %.2e %.0f tok/s", step, m[0], m[1],
                     m[2], lr, step * tokens_step / max(el, 1e-9))
        if step % tspec.eval_every == 0 or step == tspec.max_steps:
            vr, vv = 0.0, 0.0
            for ds, wins, w in zip(datasets, qval, weights):
                res = nll_over_windows(model, ds, wins, dev)
                vr += w * res["ce_ret"]
                vv += w * res["ce_vol"] if np.isfinite(res["ce_vol"]) else 0.0
            m = np.mean(recent, axis=0)
            _write_log_row(out, {"step": step, "lr": lr, "train_loss": m[0], "train_ce_ret": m[1],
                                 "train_ce_vol": m[2], "val_ce_ret": vr, "val_ce_vol": vv,
                                 "tokens_seen": step * tokens_step, "elapsed_s": time.time() - t0})
            if vr < best - 1e-4:
                best, bad, best_step = vr, 0, step
                save_checkpoint(out / "best.pt", _payload(model, arch, tok_dict, spec, step, best,
                                                          datasets, weights))
                log.info("step %d: val ce_ret %.4f (new best)", step, vr)
            else:
                bad += 1
                log.info("step %d: val ce_ret %.4f (best %.4f, %d/%d)", step, vr, best, bad,
                         tspec.patience)
            last = _payload(model, arch, tok_dict, spec, step, best, datasets, weights)
            last.update({"optimizer_state": opt.state_dict(), "bad": bad, "best": best,
                         "best_step": best_step, "np_rng_state": rng.bit_generator.state,
                         "torch_rng_state": torch.get_rng_state()})
            save_checkpoint(out / "last.pt", last)
            if bad >= tspec.patience:
                log.info("early stopping at step %d", step)
                break
    wall = time.time() - t0

    # final full-validation report of the best checkpoint
    ck = load_checkpoint(out / "best.pt")
    model.load_state_dict(ck["model_state"])
    per_ds, val_r, uni_r = [], 0.0, 0.0
    for ds, w in zip(datasets, weights):
        res = nll_over_windows(model, ds, eval_windows(ds, "val", "seen", arch.context_len), dev)
        val_r += w * res["ce_ret"]
        uni_r += w * res["uni_ce_ret"]
        per_ds.append({"name": ds.name, "weight": w, "n_series": len(ds.series),
                       "n_train_tokens": int(sum(s["train_end"] for s in ds.series
                                                 if not s["holdout"]))})
    card = {
        "name": name, "created_utc": _now(), "marketgpt_version": __version__,
        "preset": spec.architecture, "arch": asdict(arch), "n_params": model.n_params(),
        "tokenizer": tok_dict, "init_from": spec.init_from, "final": False, "parent": None,
        "datasets": per_ds,
        "training": {"steps_run": step, "best_step": best_step, "best_val_ce_ret": val_r,
                     "unigram_val_ce_ret": uni_r, "edge_nats": uni_r - val_r,
                     "wall_time_s": wall, "device": dev},
        "eval": {},
    }
    write_card(name, card)
    plot_training_curves(_read_log(out), uni_r, out / "training_curves.png")
    log.info("done: best step %d, val ce_ret %.4f vs unigram %.4f (edge %.4f nats)", best_step, val_r,
             uni_r, uni_r - val_r)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _train_final(parent: str, resume: bool, overwrite: bool, device: str | None) -> str:
    card = read_card(parent)
    if card.get("final"):
        raise MarketGPTError(f"{parent} is already a final model")
    pck = load_checkpoint(model_dir(parent) / "best.pt")
    spec = model_spec_from_dict(pck["model_spec"])
    arch = ModelArch(**pck["arch"])
    tspec = resolve_train(spec)
    if device:
        tspec = replace(tspec, device=device)
    datasets = _load_datasets(spec)
    weights = [r.weight for r in spec.datasets]
    L = arch.context_len
    tokens_train = TrainSampler(datasets, weights, L, np.random.default_rng(0), "train").n_tokens()
    rng = np.random.default_rng(tspec.seed)
    sampler = TrainSampler(datasets, weights, L, rng, mode="all")
    best_step = max(1, int(card["training"]["best_step"]))
    steps = round(best_step * sampler.n_tokens() / tokens_train)
    steps = int(min(max(steps, best_step), 3 * best_step))
    tspec = replace(tspec, max_steps=steps, warmup_steps=min(tspec.warmup_steps, max(1, steps // 2)))
    name = f"{parent}-final"
    final_spec = replace(spec, name=name, init_from=None)
    out = _prepare_dir(name, resume, overwrite)
    handler = _attach_file_log(out)
    try:
        dev = resolve_device(tspec.device)
        torch.set_num_threads(os.cpu_count() or 1)
        torch.manual_seed(tspec.seed)
        tok_dict = TokenizerSpec().to_dict()
        model = MarketGPT(arch, TokenizerSpec()).to(dev)
        opt = make_optimizer(model, tspec, dev)
        step = 0
        if resume and (out / "last.pt").exists():
            st = load_checkpoint(out / "last.pt")
            model.load_state_dict(st["model_state"])
            opt.load_state_dict(st["optimizer_state"])
            step = st["step"]
            rng.bit_generator.state = st["np_rng_state"]
            torch.set_rng_state(st["torch_rng_state"])
        log.info("final retraining of %s on all data for %d steps", parent, steps)
        t0 = time.time()
        while step < steps:
            lr = lr_at(step, tspec)
            for g in opt.param_groups:
                g["lr"] = lr
            batch = batch_to_torch(sampler.sample(tspec.batch_size), dev)
            model.train()
            with _autocast(dev):
                loss, _, _ = compute_loss(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tspec.grad_clip)
            opt.step()
            step += 1
            if step % 10 == 0:
                log.info("final step %d/%d loss %.4f", step, steps, loss.item())
            if step % tspec.eval_every == 0:
                last = _payload(model, arch, tok_dict, final_spec, step, None, datasets, weights)
                last.update({"optimizer_state": opt.state_dict(), "np_rng_state": rng.bit_generator.state,
                             "torch_rng_state": torch.get_rng_state()})
                save_checkpoint(out / "last.pt", last)
        save_checkpoint(out / "best.pt", _payload(model, arch, tok_dict, final_spec, step, None,
                                                  datasets, weights))
        max_ts = max(int(np.asarray(ds.arrays["ts"]).max()) for ds in datasets)
        write_card(name, {
            "name": name, "created_utc": _now(), "marketgpt_version": __version__,
            "preset": spec.architecture, "arch": asdict(arch), "n_params": model.n_params(),
            "tokenizer": tok_dict, "init_from": None, "final": True, "parent": parent,
            "trained_through": dt.datetime.fromtimestamp(max_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d"),
            "datasets": [{"name": ds.name, "weight": w, "n_series": len(ds.series),
                          "n_train_tokens": sampler.n_tokens()} for ds, w in zip(datasets, weights)],
            "training": {"steps_run": step, "best_step": step, "wall_time_s": time.time() - t0,
                         "device": dev},
            "eval": {},
        })
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    return name
