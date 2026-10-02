"""Run any policy over many trading days in lockstep; daily results, trade log, kill switch (design §13.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from .dataset import make_windows
from .env import DayEnv, make_day, utility
from .policy import masks_to_torch, stack_masks
from .timeutil import label_to_date


class NeuralPolicy:
    """Wraps TradingPolicy in the shared policy interface. Encodes each batch of days once."""

    def __init__(self, model, management: str, device: str, greedy: bool = True, gen=None):
        self.model, self.mgmt, self.dev, self.greedy, self.gen = model, management, device, greedy, gen
        self.h = None
        self.prefix = None

    def prepare(self, picks, datasets):
        w = make_windows(picks, datasets, self.model.arch.prefix_bars)
        self.prefix = w["prefix"]
        with torch.no_grad():
            self.model.eval()
            self.h = self.model.encode(torch.from_numpy(w["x"]).to(self.dev),
                                       torch.from_numpy(w["asset_id"]).to(self.dev))

    def act(self, rows):
        b = torch.tensor([r[0] for r in rows], device=self.dev)
        t = torch.tensor([int(self.prefix[r[0]]) + r[2]["bar"] for r in rows], device=self.dev)
        pos = torch.from_numpy(np.stack([r[2]["pos"] for r in rows])).to(self.dev)
        lv = torch.from_numpy(np.stack([r[2]["lv"] for r in rows])).to(self.dev)
        kinds = torch.tensor([0 if r[2]["kind"] == "entry" else 1 for r in rows], device=self.dev)
        masks = masks_to_torch(stack_masks([r[2]["masks"] for r in rows]), self.dev)
        with torch.no_grad():
            acts, logp, _, value = self.model.run_heads(self.h[b, t], pos, lv, masks, kinds, self.mgmt,
                                                        greedy=self.greedy, gen=self.gen)
        return dict(actions=acts.cpu().numpy(), logp=logp.cpu().numpy(), value=value.cpu().numpy())


@dataclass
class DayRun:
    daily: pd.DataFrame
    trades: list
    opportunities: int
    entries: int = 0
    records: list = field(default_factory=list)  # decision rows (when record=True)
    rewards: list = field(default_factory=list)   # per-day per-bar reward arrays (when record=True)


def env_for(ds, row: int, trading, management: str, shape: str, costs: dict) -> DayEnv:
    day = ds.days[row]
    first, n = int(day["first"]), int(day["n"])
    sid = int(day["series"])
    ser = ds.series[sid]
    d = make_day(ds.a, first, first + n, trading, costs, ser["pip_size"], ser["symbol"], int(day["label"]), sid,
                 asset_class=ser["asset_class"], lot_size=ser["lot_size"])
    return DayEnv(d, trading, management, shape)


def run_days(policy, datasets, picks, trading, management: str, shape: str, costs_list, record: bool = False,
             batch: int = 64) -> DayRun:
    rows_out, trades, records, rewards = [], [], [], []
    opp = 0
    entries = 0
    for start in range(0, len(picks), batch):
        chunk = picks[start:start + batch]
        envs = [env_for(datasets[di], row, trading, management, shape, costs_list[di]) for di, row in chunk]
        policy.prepare(chunk, datasets)
        rew = [np.zeros(e.d.n) for e in envs]
        while True:
            live = [b for b, e in enumerate(envs) if not e.done]
            if not live:
                break
            rows = [(b, envs[b], envs[b].observe()) for b in live if envs[b].kind() != "none"]
            acts = {}
            if rows:
                res = policy.act(rows)
                for r, (b, env, obs) in enumerate(rows):
                    acts[b] = res["actions"][r]
                    if obs["kind"] == "entry" and res["actions"][r][0] > 0:
                        entries += 1
                    if record:
                        records.append(dict(day=start + b, bar=obs["bar"], kind=0 if obs["kind"] == "entry" else 1,
                                            pos=obs["pos"], lv=obs["lv"], masks=obs["masks"],
                                            action=res["actions"][r],
                                            logp=float(res["logp"][r]) if "logp" in res else 0.0,
                                            value=float(res["value"][r]) if "value" in res else 0.0))
            for b in live:
                i = envs[b].i
                rew[b][i + 1] = envs[b].step(acts.get(b))
        for (di, row), env in zip(chunk, envs):
            ds = datasets[di]
            P = env.day_pnl
            rows_out.append(dict(dataset=ds.name, series=env.d.series, symbol=env.d.symbol, label=env.d.label,
                                 date=label_to_date(env.d.label), pnl_pct=100 * P, gross_pnl_pct=100 * env.day_gross,
                                 utility=utility(P, trading.caution), n_trades=len(env.trades),
                                 traded=len(env.trades) > 0, split=int(ds.days["split"][row])))
            for t in env.trades:
                t["dataset"] = ds.name
                t["date"] = label_to_date(t["day"])
                trades.append(t)
            opp += env.opportunities
        if record:
            rewards.extend(rew)
    return DayRun(daily=pd.DataFrame(rows_out), trades=trades, opportunities=opp, entries=entries,
                  records=records, rewards=rewards)


def apply_kill_switch(daily: pd.DataFrame, trades: list, max_dd: float):
    """After cumulative P&L reaches -max_dd (% of K) a series stops trading: later days count as 0."""
    daily = daily.sort_values(["dataset", "series", "label"]).reset_index(drop=True)
    daily["stopped"] = False
    stop_from = {}
    for key, g in daily.groupby(["dataset", "series"], sort=False):
        eq = g["pnl_pct"].cumsum().to_numpy()
        hit = np.flatnonzero(eq <= -max_dd)
        if len(hit):
            idx = g.index[hit[0] + 1:]
            daily.loc[idx, ["pnl_pct", "gross_pnl_pct", "utility", "n_trades"]] = 0
            daily.loc[idx, "traded"] = False
            daily.loc[idx, "stopped"] = True
            if hit[0] + 1 < len(g):
                stop_from[key] = int(g["label"].iloc[hit[0] + 1])
    if stop_from:
        trades = [t for t in trades if not ((t["dataset"], t["series"]) in stop_from
                                            and t["day"] >= stop_from[(t["dataset"], t["series"])])]
    return daily, trades
