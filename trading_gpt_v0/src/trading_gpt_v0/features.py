"""Feature vector f1, level columns and auxiliary targets (design §8.1–8.3)."""

from __future__ import annotations

import numpy as np

from .config import parse_hhmm
from .constants import BIAS_RULES, N_FEATURES, N_LEVELS, POOL_KINDS, WINDOW_NAMES, scaled_detector
from .detectors import compute_shape

NAMED_POOLS = ["asia_hi", "asia_lo", "london_hi", "london_lo", "nyam_hi", "nyam_lo", "pdh", "pdl"]
SWING_POOLS = ["ltf_hi", "ltf_lo", "htf_hi", "htf_lo"]


def _feature_names() -> list[str]:
    names = ["ret", "body", "upper_wick", "lower_wick", "range", "vol_regime", "filled", "spread_atr",
             "tod_sin", "tod_cos", "dow_sin", "dow_cos", "day_progress"]
    names += [f"win_{w}" for w in WINDOW_NAMES]
    names += ["pd_1h", "pd_1h_ok", "pd_4h", "pd_4h_ok", "pd_day", "pd_day_ok", "trend_1h", "trend_4h"]
    for p in NAMED_POOLS:
        names += [f"{p}_dist", f"{p}_ok", f"{p}_taken"]
    for p in SWING_POOLS:
        names += [f"{p}_dist", f"{p}_ok"]
    for s in ("up", "dn"):
        names += [f"sweep_{s}"] + [f"sweep_{s}_{k}" for k in POOL_KINDS] + [f"sweep_{s}_closeback", f"sweep_{s}_depth"]
        names += [f"mss_{s}", f"mss_{s}_o1", f"mss_{s}_o2", f"mss_{s}_o3", f"mss_{s}_margin", f"mss_{s}_choch"]
        names += [f"fvg_{s}", f"fvg_{s}_size", f"fvg_{s}_disp", f"fvg_{s}_c2body"]
    for s in ("up", "dn"):
        names += [f"act_{s}", f"act_{s}_age"] + [f"act_{s}_{k}" for k in POOL_KINDS] + [f"act_{s}_depth",
                                                                                      f"act_{s}_ext_dist"]
        names += [f"mss_{s}_since_sweep", f"mss_{s}_bars_since", f"mss_{s}_lvl_dist", f"mss_{s}_lvl_ok"]
        names += [f"fvgn_{s}_ok", f"fvgn_{s}_dist", f"fvgn_{s}_size", f"fvgn_{s}_age", f"chain_{s}_stage"]
    names += ["chain_event_up", "chain_event_dn"]
    names += [f"bias_up_{r}" for r in BIAS_RULES] + [f"bias_dn_{r}" for r in BIAS_RULES]
    return names


FEATURE_NAMES = _feature_names()
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
assert len(FEATURE_NAMES) == N_FEATURES, len(FEATURE_NAMES)

LEVEL_NAMES = ["up_sweep_ext", "up_fvg_near", "up_fvg_mid", "up_fvg_far", "up_fvg_c1", "up_mss_lvl", "swing_lo",
               "pool_above_1", "pool_above_2",
               "dn_sweep_ext", "dn_fvg_near", "dn_fvg_mid", "dn_fvg_far", "dn_fvg_c1", "dn_mss_lvl", "swing_hi",
               "pool_below_1", "pool_below_2"]
LI = {n: i for i, n in enumerate(LEVEL_NAMES)}
assert len(LEVEL_NAMES) == N_LEVELS


def _dist(x, C, a):
    d = np.clip((x - C) / a, -10, 10)
    return np.where(np.isfinite(x), d, 0.0)


def _nz(x):
    return np.where(np.isfinite(x), x, 0.0)


def build_features(bars, spec) -> dict:
    """Run the detectors and assemble features [N,145], levels [N,18], atr and aux targets [N,3]."""
    det = scaled_detector(spec.interval)
    sh = compute_shape(bars, spec, det)
    n = len(bars)
    C, O, H, L = bars.close, bars.open, bars.high, bars.low
    a = sh["atr"]
    up, dn = sh["up"], sh["dn"]
    F = np.zeros((n, N_FEATURES), dtype=np.float64)

    def put(name, val):
        F[:, FI[name]] = val

    a_prev = np.concatenate([[a[0]], a[:-1]])
    ret = np.zeros(n)
    ret[1:] = (C[1:] - C[:-1]) / a_prev[1:]
    put("ret", np.clip(ret, -10, 10))
    put("body", np.clip((C - O) / a, -10, 10))
    put("upper_wick", np.clip((H - np.maximum(O, C)) / a, 0, 10))
    put("lower_wick", np.clip((np.minimum(O, C) - L) / a, 0, 10))
    put("range", np.clip((H - L) / a, 0, 10))
    put("vol_regime", np.clip(np.log(a / sh["atr_slow"]), -3, 3))
    put("filled", bars.filled.astype(float))
    put("spread_atr", np.clip(_nz(bars.spread) / a, 0, 5))
    minute = bars.minute.astype(np.int64)
    put("tod_sin", np.sin(2 * np.pi * minute / 1440))
    put("tod_cos", np.cos(2 * np.pi * minute / 1440))
    put("dow_sin", np.sin(2 * np.pi * bars.dow / 7))
    put("dow_cos", np.cos(2 * np.pi * bars.dow / 7))
    put("day_progress", bars.bar_in_day / bars.n_grid)
    for w in WINDOW_NAMES:
        lo_, hi_ = (parse_hhmm(x) for x in spec.windows[w])
        put(f"win_{w}", ((minute >= lo_) & (minute < hi_)).astype(float))
    for key in ("pd_1h", "pd_4h", "pd_day"):
        v = sh[key]
        put(key, np.where(np.isfinite(v), np.clip(v, -1, 2), 0.5))
        put(f"{key}_ok", np.isfinite(v).astype(float))
    put("trend_1h", sh["trend_1h"])
    put("trend_4h", sh["trend_4h"])

    real = {"up": lambda x: x, "dn": lambda x: -x}
    for name, side, key in (("asia_hi", "dn", "asia"), ("asia_lo", "up", "asia"), ("london_hi", "dn", "london"),
                            ("london_lo", "up", "london"), ("nyam_hi", "dn", "ny_am"), ("nyam_lo", "up", "ny_am"),
                            ("pdh", "dn", "pd"), ("pdl", "up", "pd")):
        o = sh[side]
        lvl = real[side](o[f"{key}_lvl"])
        put(f"{name}_dist", _dist(lvl, C, a))
        put(f"{name}_ok", np.isfinite(lvl).astype(float))
        put(f"{name}_taken", o[f"{key}_taken"])
    for name, side, key in (("ltf_hi", "dn", "ltf_near"), ("ltf_lo", "up", "ltf_near"),
                            ("htf_hi", "dn", "htf_near"), ("htf_lo", "up", "htf_near")):
        lvl = real[side](sh[side][key])
        put(f"{name}_dist", _dist(lvl, C, a))
        put(f"{name}_ok", np.isfinite(lvl).astype(float))

    det = scaled_detector(spec.interval)
    b24 = 1440 // spec.interval_min
    for s in ("up", "dn"):
        o, r = sh[s], real[s]
        put(f"sweep_{s}", o["sweep"])
        for k, kind in enumerate(POOL_KINDS):
            put(f"sweep_{s}_{kind}", o["sw_kinds"][:, k])
            put(f"act_{s}_{kind}", o["act_kinds"][:, k])
        put(f"sweep_{s}_closeback", _nz(o["sw_closeback"]) / 3)
        put(f"sweep_{s}_depth", np.clip(_nz(o["sw_depth"]), 0, 5))
        put(f"mss_{s}", o["mss"])
        for k in range(3):
            put(f"mss_{s}_o{k + 1}", o["mss_orders"][:, k])
        put(f"mss_{s}_margin", np.clip(_nz(o["mss_margin"]), 0, 5))
        put(f"mss_{s}_choch", o["choch"])
        put(f"fvg_{s}", o["fvg"])
        put(f"fvg_{s}_size", np.clip(_nz(o["fvg_size"]), 0, 5))
        put(f"fvg_{s}_disp", np.clip(_nz(o["fvg_disp"]), 0, 10))
        put(f"fvg_{s}_c2body", np.clip(_nz(r(o["fvg_c2body"])), -10, 10))
        put(f"act_{s}", o["act"])
        put(f"act_{s}_age", _nz(o["act_age"]))
        put(f"act_{s}_depth", np.clip(_nz(o["act_depth"]), 0, 5))
        put(f"act_{s}_ext_dist", _dist(r(o["act_ext"]), C, a))
        put(f"mss_{s}_since_sweep", o["mss_since_sweep"])
        b = o["mss_bars"]
        put(f"mss_{s}_bars_since", np.where(np.isfinite(b), np.log1p(np.minimum(_nz(b), b24)) / np.log1p(b24), 1.0))
        lvl = r(o["mss_lvl"])
        put(f"mss_{s}_lvl_dist", _dist(lvl, C, a))
        put(f"mss_{s}_lvl_ok", np.isfinite(lvl).astype(float))
        near = r(o["fvgn_near"])
        put(f"fvgn_{s}_ok", np.isfinite(near).astype(float))
        put(f"fvgn_{s}_dist", _dist(near, C, a))
        put(f"fvgn_{s}_size", np.clip(_nz(o["fvgn_size"]), 0, 5))
        put(f"fvgn_{s}_age", _nz(o["fvgn_age"]))
        put(f"chain_{s}_stage", o["chain_stage"] / 3)
    put("chain_event_up", up["chain_event"])
    put("chain_event_dn", dn["chain_event"])
    for s, sign in (("up", 1), ("dn", -1)):
        for key in ("pd_1h", "pd_4h", "pd_day"):
            v = sh[key]
            flag = np.isfinite(v) & ((v < 0.5) if sign > 0 else (v > 0.5))
            put(f"bias_{s}_{key}", flag.astype(float))
        put(f"bias_{s}_trend_1h", (sh["trend_1h"] == sign).astype(float))

    lv = np.full((n, len(LEVEL_NAMES)), np.nan)
    for s in ("up", "dn"):
        o, r = sh[s], real[s]
        lv[:, LI[f"{s}_sweep_ext"]] = r(o["act_ext"])
        for k in ("near", "mid", "far", "c1"):
            lv[:, LI[f"{s}_fvg_{k}"]] = r(o[f"fvgn_{k}"])
        lv[:, LI[f"{s}_mss_lvl"]] = r(o["mss_lvl"])
    lv[:, LI["swing_lo"]] = up["swing"]
    lv[:, LI["swing_hi"]] = -dn["swing"]
    lv[:, LI["pool_above_1"]] = -dn["pool_1"]
    lv[:, LI["pool_above_2"]] = -dn["pool_2"]
    lv[:, LI["pool_below_1"]] = up["pool_1"]
    lv[:, LI["pool_below_2"]] = up["pool_2"]

    h = det["aux_horizon"]
    aux = np.full((n, 3), np.nan)
    if n > h:
        fut_hi = np.lib.stride_tricks.sliding_window_view(H[1:], h).max(axis=1)
        fut_lo = np.lib.stride_tricks.sliding_window_view(L[1:], h).min(axis=1)
        m = n - h
        aux[:m, 0] = np.clip((C[h:] - C[:m]) / a[:m], -10, 10)
        aux[:m, 1] = np.clip((fut_hi[:m] - C[:m]) / a[:m], 0, 10)
        aux[:m, 2] = np.clip((C[:m] - fut_lo[:m]) / a[:m], 0, 10)
    return dict(features=F.astype(np.float32), levels=lv, atr=a, aux=aux.astype(np.float32))
