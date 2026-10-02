"""Baseline policies sharing the policy interface: textbook Rule-Set A, random trader, do nothing (design §11).

Interface: prepare(picks, datasets) once per batch of days; act(rows) -> dict(actions=[n,13]) where
rows = [(b, env, obs)].
"""

from __future__ import annotations

import numpy as np

from .constants import A, ACTION_FIELDS, TP_ITEMS
from .features import FI

TEXTBOOK_WINDOWS = ("ny_am_kz", "ny_sb_am", "ny_sb_pm")


def blank(n: int) -> np.ndarray:
    return np.full((n, len(ACTION_FIELDS)), -1, dtype=np.int64)


class DoNothing:
    def prepare(self, picks, datasets):
        pass

    def act(self, rows):
        a = blank(len(rows))
        for r, (_, env, obs) in enumerate(rows):
            if obs["kind"] == "entry":
                a[r, A["type"]] = 0
            else:
                allowed = np.flatnonzero(obs["masks"]["mtype"])
                a[r, A["mtype"]] = 0 if obs["masks"]["mtype"][0] else allowed[-1]
        return dict(actions=a)


class Textbook:
    """Rule-Set A taken literally, expressed in the shared action menu (design §11.1)."""

    def __init__(self, management: str):
        self.mgmt = management
        self.memory: dict[int, tuple[float, float]] = {}

    def prepare(self, picks, datasets):
        self.memory = {}

    def _candidate(self, env, s: int, masks) -> bool:
        f = env.d.feats[env.i]
        si = 0 if s == 1 else 1
        p = "up" if s == 1 else "dn"
        if not env.side_allowed(s) or not (env.d.cand_up[env.i] if s == 1 else env.d.cand_dn[env.i]):
            return False
        if not any(f[FI[f"win_{w}"]] > 0.5 for w in TEXTBOOK_WINDOWS):
            return False
        pd_ok = f[FI["pd_1h_ok"]] > 0.5
        pd = f[FI["pd_1h"]]
        if not pd_ok or not (pd < 0.5 if s == 1 else pd > 0.5):
            return False
        if not (f[FI[f"act_{p}_asia"]] > 0.5 or f[FI[f"act_{p}_ltf_swing"]] > 0.5):
            return False
        return bool(masks["entry"][si, 1])

    def _entry(self, env, s: int, masks, size_idx: int) -> np.ndarray | None:
        si = 0 if s == 1 else 1
        a = blank(1)[0]
        sl_item = 0 if masks["sl"][si, 1, 0] else (1 if masks["sl"][si, 1, 1] else None)
        if sl_item is None:
            return None
        E = env.entry_price(s, 1)
        S = env.sl_price(s, sl_item, E)
        tp_item = TP_ITEMS.index("r2")
        if masks["tp"][si, 1, TP_ITEMS.index("pool_1")]:
            T = env.tp_price(s, TP_ITEMS.index("pool_1"), E, S)
            if T is not None and np.isfinite(T) and s * (T - E) >= 2 * s * (E - S):
                tp_item = TP_ITEMS.index("pool_1")
        T = env.tp_price(s, tp_item, E, S)
        a[A["type"]] = 1 if s == 1 else 2
        a[A["entry"]] = 1
        a[A["size"]] = size_idx
        if self.mgmt in ("bracket", "mixed"):
            a[A["sl"]], a[A["slfrac"]], a[A["tp"]], a[A["tpfrac"]] = sl_item, 1, tp_item, 2
        if self.mgmt == "mixed":
            a[A["mode"]] = 1
        self.memory[id(env)] = (S, T)
        return a

    def act(self, rows):
        out = blank(len(rows))
        for r, (_, env, obs) in enumerate(rows):
            m = obs["masks"]
            if obs["kind"] == "entry":
                out[r, A["type"]] = 0
                menu = np.asarray(env.t.size_menu)
                size_idx = int(np.argmin(np.abs(menu - 1.0)))
                cands = [s for s in (1, -1) if self._candidate(env, s, m)]
                if len(cands) == 1:
                    a = self._entry(env, cands[0], m, size_idx)
                    if a is not None:
                        out[r] = a
            else:
                if self.mgmt == "bar":
                    S, T = self.memory.get(id(env), (None, None))
                    C, s = env.d.C[env.i], env.pos.side
                    close = S is not None and (s * (C - S) <= 0 or (T is not None and s * (C - T) >= 0))
                    out[r, A["mtype"]] = 3 if close else 0
                elif self.mgmt == "mixed":
                    out[r, A["mtype"]] = 0
                else:
                    out[r, A["mtype"]] = 3
        return dict(actions=out)


class RandomTrader:
    """Takes the same share of opportunities as the model, with uniformly random choices (design §11.2)."""

    def __init__(self, management: str, p_enter: float, seed: int):
        self.mgmt, self.p = management, p_enter
        self.rng = np.random.default_rng(seed)

    def prepare(self, picks, datasets):
        pass

    def _pick(self, mask) -> int:
        idx = np.flatnonzero(mask)
        return int(self.rng.choice(idx))

    def act(self, rows):
        out = blank(len(rows))
        rng = self.rng
        for r, (_, env, obs) in enumerate(rows):
            m = obs["masks"]
            if obs["kind"] == "entry":
                out[r, A["type"]] = 0
                if rng.random() >= self.p:
                    continue
                sides = [k for k in (1, 2) if m["type"][k]]
                if env.shape == "firm":
                    sides = [k for k in sides if (env.d.cand_up if k == 1 else env.d.cand_dn)[env.i]]
                if not sides:
                    continue
                t = int(rng.choice(sides))
                si = t - 1
                a = out[r]
                a[A["type"]] = t
                e = self._pick(m["entry"][si])
                a[A["entry"]] = e
                a[A["size"]] = self._pick(m["size"][si])
                need = self.mgmt == "bracket"
                if self.mgmt == "mixed":
                    a[A["mode"]] = self._pick(m["mode"][si])
                    need = a[A["mode"]] == 1
                if need:
                    a[A["sl"]] = self._pick(m["sl"][si, e])
                    a[A["slfrac"]] = self._pick(m["slfrac"][si])
                    a[A["tp"]] = self._pick(m["tp"][si, e])
                    a[A["tpfrac"]] = self._pick(m["tpfrac"][si])
            else:
                a = out[r]
                allowed = np.flatnonzero(m["mtype"])
                if self.mgmt == "bar":
                    a[A["mtype"]] = 3 if rng.random() < 1 / 24 else 0
                    continue
                if self.mgmt == "mixed":
                    others = [x for x in allowed if x != 0]
                    mt = 0 if (rng.random() < 0.9 or not others) else int(rng.choice(others))
                else:
                    mt = int(rng.choice(allowed))
                a[A["mtype"]] = mt
                if mt == 4:
                    a[A["msl"]] = self._pick(m["msl"])
                    a[A["mslfrac"]] = self._pick(m["mslfrac"])
                    a[A["mtp"]] = self._pick(m["mtp"])
                    a[A["mtpfrac"]] = self._pick(m["mtpfrac"])
        return dict(actions=out)
