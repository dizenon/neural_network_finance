"""Shape detectors: ATR, swings, HTF bias, liquidity pools, sweeps, MSS, FVG and chains (design §7).

Every output at bar t uses only bars <= t. Bearish logic is the bullish logic run on negated prices
(the "mirror trick"): a bearish sweep of a high pool is a bullish sweep of a low pool on -price.
"""

from __future__ import annotations

import math

import numpy as np

from .config import parse_hhmm
from .constants import POOL_KINDS, POOL_SESSION_NAMES

KIND = {k: i for i, k in enumerate(POOL_KINDS)}


# ------------------------------------------------------------------------------------------ primitives


def wilder_atr(H, L, C, period: int) -> np.ndarray:
    n = len(C)
    out = np.empty(n)
    if n == 0:
        return out
    a = max(H[0] - L[0], 1e-5 * C[0])
    out[0] = a
    for t in range(1, n):
        tr = max(H[t] - L[t], abs(H[t] - C[t - 1]), abs(L[t] - C[t - 1]))
        a = max(a + (tr - a) / period, 1e-5 * C[t])
        out[t] = a
    return out


def pivot_high(H: np.ndarray, k: int) -> np.ndarray:
    """Swing high at pivot i: H_i > H_{i-j} and H_i >= H_{i+j} for j=1..k. Known at i+k."""
    n = len(H)
    out = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return out
    core = np.ones(n - 2 * k, dtype=bool)
    mid = H[k:n - k]
    for j in range(1, k + 1):
        core &= mid > H[k - j:n - k - j]
        core &= mid >= H[k + j:n - k + j]
    out[k:n - k] = core
    return out


def pivot_low(L: np.ndarray, k: int) -> np.ndarray:
    return pivot_high(-L, k)


# ------------------------------------------------------------------------------------------ HTF


def build_htf(bars, minutes: int):
    """Completed HTF bars aligned to the trading-day start. Returns dict of arrays incl. done_at."""
    m = minutes // int(bars.interval_min)
    bid = bars.bar_in_day.astype(np.int64)
    ends = np.flatnonzero((bid + 1) % m == 0)
    ends = ends[ends - (m - 1) >= 0]
    ok = bars.day_label[ends - (m - 1)] == bars.day_label[ends]
    ends = ends[ok]
    o = bars.open[ends - (m - 1)]
    h = np.array([bars.high[e - m + 1:e + 1].max() for e in ends]) if len(ends) else np.zeros(0)
    lo = np.array([bars.low[e - m + 1:e + 1].min() for e in ends]) if len(ends) else np.zeros(0)
    c = bars.close[ends]
    return dict(open=o, high=h, low=lo, close=c, done_at=ends)


def htf_bias(bars, htf: dict, n: int):
    """Dealing-range position pd and HTF trend per LTF bar (real price space)."""
    sh = pivot_high(htf["high"], 2)
    sl = pivot_low(htf["low"], 2)
    done = htf["done_at"]
    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)
    trend = np.zeros(n)
    ref_hi = ref_lo = None  # [level, broken]
    cur_sh = cur_sl = np.nan
    cur_trend = 0.0
    events = []  # (ltf index, sh, sl, trend)
    for j in range(len(done)):
        c = done[j]
        cj = htf["close"][j]
        if ref_hi is not None and not ref_hi[1] and cj > ref_hi[0]:
            cur_trend, ref_hi[1] = 1.0, True
        if ref_lo is not None and not ref_lo[1] and cj < ref_lo[0]:
            cur_trend, ref_lo[1] = -1.0, True
        p = j - 2
        if p >= 2:
            if sh[p]:
                ref_hi = [htf["high"][p], False]
                cur_sh = htf["high"][p]
            if sl[p]:
                ref_lo = [htf["low"][p], False]
                cur_sl = htf["low"][p]
        events.append((c, cur_sh, cur_sl, cur_trend))
    idx = 0
    vals = (np.nan, np.nan, 0.0)
    for t in range(n):
        while idx < len(events) and events[idx][0] <= t:
            vals = events[idx][1:]
            idx += 1
        last_sh[t], last_sl[t], trend[t] = vals
    C = bars.close
    ok = np.isfinite(last_sh) & np.isfinite(last_sl) & (last_sh > last_sl)
    pd_ = np.full(n, np.nan)
    pd_[ok] = (C[ok] - last_sl[ok]) / (last_sh[ok] - last_sl[ok])
    return pd_, trend, sh, sl


def htf_pool_confirms(htf: dict, pivots: np.ndarray, levels: np.ndarray) -> dict:
    """LTF index -> list of HTF swing levels confirmed there (order 2: pivot j confirmed at j+2)."""
    out: dict[int, list] = {}
    done = htf["done_at"]
    for p in np.flatnonzero(pivots):
        if p + 2 < len(done):
            out.setdefault(int(done[p + 2]), []).append(float(levels[p]))
    return out


# ------------------------------------------------------------------------------------------ one side


def run_side(H, L, C, O, atr, ctx: dict, det: dict) -> dict:
    """Bullish-side detection in the given price space (pass negated prices for the bearish side)."""
    n = len(C)
    orders = det["swing_orders"]
    cw, fl, lb = det["chain_window"], det["fvg_lookback"], det["ltf_pool_lookback"]
    htf_keep = det["htf_pool_days"] * ctx["bars_per_24h"]
    shp = {k: pivot_high(H, k) for k in orders}
    sl2 = pivot_low(L, det["pool_swing_order"])
    new_day, contig = ctx["new_day"], ctx["contig"]
    in_sess, last_sess = ctx["in_sess"], ctx["last_sess"]
    htf_conf = ctx["htf_low_confirms"]
    nan = math.nan

    o = {k: np.full(n, nan) for k in (
        "asia_lvl", "london_lvl", "ny_am_lvl", "pd_lvl", "ltf_near", "htf_near",
        "sw_closeback", "sw_depth", "mss_margin", "mss_level", "fvg_size", "fvg_disp", "fvg_c2body",
        "act_age", "act_depth", "act_ext", "mss_lvl", "fvgn_near", "fvgn_mid", "fvgn_far", "fvgn_c1",
        "fvgn_size", "fvgn_age", "swing", "pool_1", "pool_2", "mss_bars")}
    for k in ("asia_taken", "london_taken", "ny_am_taken", "pd_taken", "sweep", "mss", "mss_o2", "fvg",
              "act", "mss_since_sweep", "chain_stage", "chain_event"):
        o[k] = np.zeros(n)
    o["sw_kinds"] = np.zeros((n, len(POOL_KINDS)))
    o["act_kinds"] = np.zeros((n, len(POOL_KINDS)))
    o["mss_orders"] = np.zeros((n, 3))

    sess = {nm: [nan, None, False] for nm in POOL_SESSION_NAMES}  # level, valid_from, taken
    sess_lo = {nm: math.inf for nm in POOL_SESSION_NAMES}
    pdp = [nan, None, False]
    cur_low, prev_low = math.inf, None
    ltf_pools, htf_pools, swing_lows = [], [], []
    refs = {k: None for k in orders}
    pending = []
    active = None
    last_mss, mss_level = None, nan
    fvgs = []

    for t in range(n):
        lt, ct, at = L[t], C[t], atr[t]
        # 1. new trading day
        if new_day[t]:
            if t > 0:
                prev_low = cur_low
            cur_low = math.inf
            for nm in POOL_SESSION_NAMES:
                sess[nm] = [nan, None, False]
                sess_lo[nm] = math.inf
            pdp = [prev_low, t, False] if prev_low is not None else [nan, None, False]
        cur_low = min(cur_low, lt)
        # 2. session ranges
        for nm in POOL_SESSION_NAMES:
            if in_sess[nm][t]:
                sess_lo[nm] = min(sess_lo[nm], lt)
            if last_sess[nm][t] and sess_lo[nm] < math.inf:
                sess[nm] = [sess_lo[nm], t + 1, False]
        # 3. LTF swing confirmations
        for k in orders:
            i = t - k
            if i >= k and shp[k][i]:
                refs[k] = [H[i], False]
        i = t - det["pool_swing_order"]
        if i >= det["pool_swing_order"] and sl2[i]:
            ltf_pools.append([L[i], i, t + 1])
            swing_lows.append((L[i], i))
        # 4. HTF swing pools
        for lvl in htf_conf.get(t, ()):
            htf_pools.append([lvl, t, t + 1])
        ltf_pools = [p for p in ltf_pools if t - p[1] <= lb]
        htf_pools = [p for p in htf_pools if t - p[1] <= htf_keep]
        swing_lows = [p for p in swing_lows if t - p[1] <= lb]
        # 5. breaches and sweeps
        for nm in POOL_SESSION_NAMES:
            p = sess[nm]
            if p[1] is not None and p[1] <= t and not p[2] and lt < p[0]:
                p[2] = True
                pending.append([KIND[nm], p[0], t, lt])
        if pdp[1] is not None and pdp[1] <= t and not pdp[2] and lt < pdp[0]:
            pdp[2] = True
            pending.append([KIND["prev_day"], pdp[0], t, lt])
        keep = []
        for p in ltf_pools:
            if p[2] <= t and lt < p[0]:
                pending.append([KIND["ltf_swing"], p[0], t, lt])
            else:
                keep.append(p)
        ltf_pools = keep
        keep = []
        for p in htf_pools:
            if p[2] <= t and lt < p[0]:
                pending.append([KIND["htf_swing"], p[0], t, lt])
            else:
                keep.append(p)
        htf_pools = keep
        confirmed, still = [], []
        for p in pending:
            p[3] = min(p[3], lt)
            if ct > p[1]:
                confirmed.append(p)
            elif t - p[2] + 1 < det["sweep_closeback_max"]:
                still.append(p)
        pending = still
        if confirmed:
            kinds = np.zeros(len(POOL_KINDS))
            for p in confirmed:
                kinds[p[0]] = 1.0
            j = min(p[2] for p in confirmed)
            ext = min(p[3] for p in confirmed)
            depth = (min(p[1] for p in confirmed) - ext) / at
            o["sweep"][t] = 1.0
            o["sw_kinds"][t] = kinds
            o["sw_closeback"][t] = t - j + 1
            o["sw_depth"][t] = depth
            active = dict(j=j, c=t, ext=ext, kinds=kinds, depth=depth)
        # 6. MSS (close-based)
        fired = [k for k in orders if refs[k] is not None and not refs[k][1] and ct > refs[k][0]]
        for k in fired:
            refs[k][1] = True
        if fired:
            kmax = max(fired)
            level = refs[kmax][0]
            o["mss"][t] = 1.0
            for k in fired:
                o["mss_orders"][t, k - 1] = 1.0
            o["mss_o2"][t] = 1.0 if 2 in fired else 0.0
            o["mss_margin"][t] = (ct - level) / at
            o["mss_level"][t] = level
            last_mss, mss_level = t, level
        # 7. FVG: mitigation, then formation
        fvgs = [f for f in fvgs if not lt <= f[0]]
        if t >= 2 and contig[t] and lt > H[t - 2]:
            near, far = lt, H[t - 2]
            f = (near, far, (near + far) / 2, L[t - 2], (near - far) / at, t)
            fvgs.append(f)
            if len(fvgs) > det["fvg_keep"]:
                fvgs.pop(0)
            o["fvg"][t] = 1.0
            o["fvg_size"][t] = f[4]
            o["fvg_disp"][t] = (H[t - 1] - L[t - 1]) / at
            o["fvg_c2body"][t] = (C[t - 1] - O[t - 1]) / at
        # 8. active sweep deactivation, chain
        if active is not None and ((t > active["c"] and lt < active["ext"]) or t - active["j"] > cw):
            active = None
        stage = 0
        if active is not None:
            stage = 1
            o["act"][t] = 1.0
            o["act_age"][t] = (t - active["c"]) / cw
            o["act_kinds"][t] = active["kinds"]
            o["act_depth"][t] = active["depth"]
            o["act_ext"][t] = active["ext"]
            if last_mss is not None and last_mss >= active["j"]:
                stage += 1
                o["mss_since_sweep"][t] = 1.0
            if any(f[5] >= active["j"] for f in fvgs):
                stage += 1
        o["chain_stage"][t] = stage
        if stage == 3 and (o["sweep"][t] or o["mss"][t] or o["fvg"][t]):
            o["chain_event"][t] = 1.0
        # 9. state outputs
        if last_mss is not None:
            o["mss_bars"][t] = t - last_mss
            if t - last_mss <= cw:
                o["mss_lvl"][t] = mss_level
        for f in reversed(fvgs):
            if t - f[5] <= fl:
                o["fvgn_near"][t], o["fvgn_far"][t], o["fvgn_mid"][t], o["fvgn_c1"][t] = f[0], f[1], f[2], f[3]
                o["fvgn_size"][t], o["fvgn_age"][t] = f[4], (t - f[5]) / fl
            break
        for nm in POOL_SESSION_NAMES:
            p = sess[nm]
            if p[1] is not None and p[1] <= t:
                o[f"{nm}_lvl"][t] = p[0]
                o[f"{nm}_taken"][t] = float(p[2])
        if pdp[1] is not None and pdp[1] <= t:
            o["pd_lvl"][t] = pdp[0]
            o["pd_taken"][t] = float(pdp[2])
        best = -math.inf
        for p in ltf_pools:
            if p[2] <= t and best < p[0] < ct:
                best = p[0]
        if best > -math.inf:
            o["ltf_near"][t] = best
        best = -math.inf
        for p in htf_pools:
            if p[2] <= t and best < p[0] < ct:
                best = p[0]
        if best > -math.inf:
            o["htf_near"][t] = best
        for lvl, piv in reversed(swing_lows):
            if lvl < ct:
                o["swing"][t] = lvl
                break
        cands = [p[0] for p in ltf_pools if p[2] <= t] + [p[0] for p in htf_pools if p[2] <= t]
        for nm in POOL_SESSION_NAMES:
            p = sess[nm]
            if p[1] is not None and p[1] <= t and not p[2]:
                cands.append(p[0])
        if pdp[1] is not None and pdp[1] <= t and not pdp[2]:
            cands.append(pdp[0])
        below = sorted({x for x in cands if x < ct}, reverse=True)
        if below:
            o["pool_1"][t] = below[0]
        if len(below) > 1:
            o["pool_2"][t] = below[1]
    return o


# ------------------------------------------------------------------------------------------ both sides


def compute_shape(bars, spec, det: dict) -> dict:
    """Run every detector on one series. Returns raw per-bar arrays used by features.py."""
    n = len(bars)
    H, L, C, O = bars.high, bars.low, bars.close, bars.open
    im = spec.interval_min
    bars.interval_min = im
    atr = wilder_atr(H, L, C, det["atr_period"])
    atr_slow = wilder_atr(H, L, C, 1440 // im)
    new_day = np.ones(n, dtype=bool)
    new_day[1:] = bars.day_label[1:] != bars.day_label[:-1]
    contig = np.zeros(n, dtype=bool)
    contig[2:] = (~bars.filled[2:]) & (~bars.filled[1:-1]) & (~bars.filled[:-2]) & \
        (bars.ts[2:] - bars.ts[:-2] == 2 * im * 60)
    minute = bars.minute.astype(np.int64)
    in_sess, last_sess = {}, {}
    for nm in POOL_SESSION_NAMES:
        a, b = (parse_hhmm(x) for x in spec.pool_sessions[nm])
        in_sess[nm] = (minute >= a) & (minute < b)
        last_sess[nm] = in_sess[nm] & (minute + im >= b)

    htf = {m: build_htf(bars, m) for m in det["htf_minutes"]}
    pd1, tr1, sh1, sl1 = htf_bias(bars, htf[60], n)
    pd4, tr4, _, _ = htf_bias(bars, htf[240], n)
    # previous-day range in real space
    labels, first_idx = np.unique(bars.day_label, return_index=True)
    order = np.argsort(first_idx)
    labels, first_idx = labels[order], first_idx[order]
    day_hi = np.maximum.reduceat(H, first_idx)
    day_lo = np.minimum.reduceat(L, first_idx)
    day_of_bar = np.searchsorted(first_idx, np.arange(n), side="right") - 1
    pdh = np.where(day_of_bar > 0, day_hi[np.maximum(day_of_bar - 1, 0)], np.nan)
    pdl = np.where(day_of_bar > 0, day_lo[np.maximum(day_of_bar - 1, 0)], np.nan)
    okd = np.isfinite(pdh) & (pdh > pdl)
    pdd = np.full(n, np.nan)
    pdd[okd] = (C[okd] - pdl[okd]) / (pdh[okd] - pdl[okd])

    base = dict(new_day=new_day, contig=contig, in_sess=in_sess, last_sess=last_sess,
                bars_per_24h=1440 // im)
    up = run_side(H, L, C, O, atr, dict(base, htf_low_confirms=htf_pool_confirms(htf[60], sl1, htf[60]["low"])),
                  det)
    dn = run_side(-L, -H, -C, -O, atr,
                  dict(base, htf_low_confirms=htf_pool_confirms(htf[60], sh1, -htf[60]["high"])), det)
    # LTF trend from order-2 MSS events of either side (for CHoCH)
    trend_before = np.zeros(n)
    tr = 0.0
    for t in range(n):
        trend_before[t] = tr
        if up["mss_o2"][t] and not dn["mss_o2"][t]:
            tr = 1.0
        elif dn["mss_o2"][t] and not up["mss_o2"][t]:
            tr = -1.0
    up["choch"] = up["mss"] * (trend_before == -1)
    dn["choch"] = dn["mss"] * (trend_before == 1)
    return dict(atr=atr, atr_slow=atr_slow, pd_1h=pd1, pd_4h=pd4, pd_day=pdd, trend_1h=tr1, trend_4h=tr4,
                up=up, dn=dn)
