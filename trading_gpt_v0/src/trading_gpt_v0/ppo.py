"""Rollouts, GAE, the PPO update, warm start (imitation) and auxiliary pre-training (design §12.2–12.4)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .backtest import NeuralPolicy, run_days
from .baselines import Textbook
from .dataset import make_windows, window_aux
from .policy import masks_to_torch, stack_masks


def gae(rewards: np.ndarray, values: np.ndarray, lam: float, gamma: float = 1.0):
    """Generalised advantage estimation over one day's decision rows (value 0 after the last row)."""
    n = len(rewards)
    adv = np.zeros(n)
    last = 0.0
    for k in range(n - 1, -1, -1):
        nxt = values[k + 1] if k + 1 < n else 0.0
        delta = rewards[k] + gamma * nxt - values[k]
        last = delta + gamma * lam * last
        adv[k] = last
    return adv, adv + values


def decision_rewards(records: list, rewards: list) -> np.ndarray:
    """Reward of each decision row = sum of bar rewards until the next decision of the same day."""
    out = np.zeros(len(records))
    by_day: dict[int, list[int]] = {}
    for k, r in enumerate(records):
        by_day.setdefault(r["day"], []).append(k)
    for day, ks in by_day.items():
        ks.sort(key=lambda k: records[k]["bar"])
        rew = rewards[day]
        for a, k in enumerate(ks):
            start = records[k]["bar"] + 1
            end = records[ks[a + 1]]["bar"] + 1 if a + 1 < len(ks) else len(rew)
            out[k] = rew[start:end].sum()
    return out, by_day


def punishment_at(tspec, it: int, iters: int) -> float:
    """The punishment for an idle day at PPO iteration `it` (0-based) of a run of `iters` iterations, in % of K
    (DESIGN_do_nothing §3). It is 0 when doing nothing is free. With do_nothing_fade it shrinks in a straight line
    from full strength at the first iteration to 0 at the halfway point and stays 0 after it, so the second half of
    learning can unlearn trades taken only to avoid the punishment; without fade it stays at full strength."""
    if tspec.do_nothing != "punished":
        return 0.0
    if not tspec.do_nothing_fade:
        return float(tspec.do_nothing_punishment)
    return float(tspec.do_nothing_punishment) * max(0.0, 1.0 - it / max(1.0, (iters - 1) / 2))


def idle_days(records: list, daily) -> list[int]:
    """Rollout days (indices into picks and daily) on which the model had at least one chance to trade, i.e. an
    entry decision, but opened no trade (DESIGN_do_nothing §3)."""
    chances = sorted({r["day"] for r in records if r["kind"] == 0})
    n_trades = daily["n_trades"].to_numpy()
    return [d for d in chances if n_trades[d] == 0]


def idle_share(records: list, daily) -> float:
    """Share of the days with a chance to trade on which the model opened no trade (0 when there was no chance)."""
    chances = {r["day"] for r in records if r["kind"] == 0}
    return len(idle_days(records, daily)) / len(chances) if chances else 0.0


def punish_idle_days(R: np.ndarray, by_day: dict, records: list, daily, punishment: float) -> np.ndarray:
    """A copy of the decision rewards R with `punishment` subtracted from the last decision of every idle day: the
    punishment arrives when the day ends without a trade (DESIGN_do_nothing §3)."""
    R = R.copy()
    for d in idle_days(records, daily):
        R[by_day[d][-1]] -= punishment
    return R


def collate_records(records: list, device) -> dict:
    return dict(
        pos=torch.from_numpy(np.stack([r["pos"] for r in records])).to(device),
        lv=torch.from_numpy(np.stack([r["lv"] for r in records])).to(device),
        kinds=torch.tensor([r["kind"] for r in records], device=device),
        masks=masks_to_torch(stack_masks([r["masks"] for r in records]), device),
        actions=torch.from_numpy(np.stack([r["action"] for r in records]).astype(np.int64)).to(device),
    )


def aux_loss(model, h, picks, datasets, mask) -> torch.Tensor:
    tgt = torch.from_numpy(window_aux(picks, datasets, model.arch.prefix_bars, h.shape[1])).to(h.device)
    ok = torch.isfinite(tgt) & mask[..., None]
    if not ok.any():
        return h.sum() * 0.0
    pred = model.aux(h)
    return F.smooth_l1_loss(pred[ok], tgt[ok], beta=1.0)


def encode_picks(model, picks, datasets, device):
    w = make_windows(picks, datasets, model.arch.prefix_bars)
    h = model.encode(torch.from_numpy(w["x"]).to(device), torch.from_numpy(w["asset_id"]).to(device))
    return h, w


def pretrain_step(model, opt, picks, datasets, device, grad_clip) -> float:
    model.train()
    h, w = encode_picks(model, picks, datasets, device)
    loss = aux_loss(model, h, picks, datasets, torch.from_numpy(w["mask"]).to(device))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return float(loss.item())


def rows_loss(model, records, idx, day_index, h, w, style, device):
    """Evaluate stored actions of records[idx] against freshly encoded windows h."""
    sub = [records[k] for k in idx]
    b = torch.tensor([day_index[r["day"]] for r in sub], device=device)
    t = torch.tensor([int(w["prefix"][day_index[r["day"]]]) + r["bar"] for r in sub], device=device)
    c = collate_records(sub, device)
    return model.run_heads(h[b, t], c["pos"], c["lv"], c["masks"], c["kinds"], style, actions=c["actions"])


def collect_demos(datasets, picks, trading, management, shape, costs_list):
    res = run_days(Textbook(management), datasets, picks, trading, management, shape, costs_list, record=True)
    return res.records


def bc_step(model, opt, demos, by_day, picks, datasets, day_ids, style, tspec, device) -> float:
    model.train()
    sub_picks = [picks[d] for d in day_ids]
    day_index = {d: i for i, d in enumerate(day_ids)}
    idx = [k for d in day_ids for k in by_day.get(d, [])]
    h, w = encode_picks(model, sub_picks, datasets, device)
    loss = tspec.aux_coef * aux_loss(model, h, sub_picks, datasets, torch.from_numpy(w["mask"]).to(device))
    if idx:
        _, logp, _, _ = rows_loss(model, demos, idx, day_index, h, w, style, device)
        acts = np.stack([demos[k]["action"] for k in idx])
        nontrivial = (acts[:, 0] > 0) | (acts[:, 8] > 0)
        wgt = torch.from_numpy(np.where(nontrivial, tspec.bc_entry_weight, 1.0)).float().to(device)
        loss = loss - (wgt * logp).sum() / wgt.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), tspec.grad_clip)
    opt.step()
    return float(loss.item())


def rollout(model, datasets, picks, trading, management, shape, costs_list, device, gen):
    pol = NeuralPolicy(model, management, device, greedy=False, gen=gen)
    res = run_days(pol, datasets, picks, trading, management, shape, costs_list, record=True)
    return res


def ppo_update(model, opt, res, picks, datasets, style, tspec, ent_coef, device, rng,
               punishment: float = 0.0) -> dict:
    records = res.records
    stats = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, approx_kl=0.0, aux_loss=0.0)
    if not records:
        return stats
    R, by_day = decision_rewards(records, res.rewards)
    if punishment > 0:
        R = punish_idle_days(R, by_day, records, res.daily, punishment)
    values = np.array([r["value"] for r in records])
    adv = np.zeros(len(records))
    ret = np.zeros(len(records))
    for day, ks in by_day.items():
        a, g = gae(R[ks], values[ks], tspec.gae_lambda, tspec.gamma)
        adv[ks], ret[ks] = a, g
    adv = (adv - adv.mean()) / max(adv.std(), 1e-8)
    logp_old = np.array([r["logp"] for r in records])
    days = np.array(sorted(by_day))
    n_mb = max(1, min(tspec.minibatches, len(days)))
    model.train()
    n_updates = 0
    for epoch in range(tspec.ppo_epochs):
        perm = rng.permutation(days)
        kls = []
        for group in np.array_split(perm, n_mb):
            if len(group) == 0:
                continue
            group = [int(d) for d in group]
            day_index = {d: i for i, d in enumerate(group)}
            idx = [k for d in group for k in by_day[d]]
            sub_picks = [picks[d] for d in group]
            h, w = encode_picks(model, sub_picks, datasets, device)
            _, logp, ent, val = rows_loss(model, records, idx, day_index, h, w, style, device)
            a_t = torch.from_numpy(adv[idx]).float().to(device)
            g_t = torch.from_numpy(ret[idx]).float().to(device)
            lo_t = torch.from_numpy(logp_old[idx]).float().to(device)
            ratio = torch.exp(logp - lo_t)
            l_pi = -torch.min(ratio * a_t, torch.clamp(ratio, 1 - tspec.clip, 1 + tspec.clip) * a_t).mean()
            l_v = 0.5 * ((val - g_t) ** 2).mean()
            l_ent = -ent.mean()
            l_aux = aux_loss(model, h, sub_picks, datasets, torch.from_numpy(w["mask"]).to(device))
            loss = l_pi + tspec.value_coef * l_v + ent_coef * l_ent + tspec.aux_coef * l_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tspec.grad_clip)
            opt.step()
            kls.append(float((lo_t - logp.detach()).mean()))
            for k, v in (("policy_loss", l_pi), ("value_loss", l_v), ("entropy", -l_ent), ("aux_loss", l_aux)):
                stats[k] += float(v.item())
            n_updates += 1
        stats["approx_kl"] = float(np.mean(kls)) if kls else 0.0
        if stats["approx_kl"] > 1.5 * tspec.target_kl:
            break
    for k in ("policy_loss", "value_loss", "entropy", "aux_loss"):
        stats[k] /= max(n_updates, 1)
    return stats
