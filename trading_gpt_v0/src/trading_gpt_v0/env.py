"""One trading day as an environment: orders, worst-case fills, management, risk limits, reward (design §9).

Money is kept as a fraction of K (K = 1). Long is shown in the design; here every rule is written with the
trade side s = +1 (long) or -1 (short): "adverse" means s*(price - level) <= 0.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

import numpy as np

from .constants import (
    A,
    CURRENCIES,
    ENTRY_ITEMS,
    MGMT_TYPES,
    MSL_ITEMS,
    MTP_ITEMS,
    N_LV,
    N_POS,
    POOL_KINDS,
    SL_FRACS,
    SL_ITEMS,
    TP_FRACS,
    TP_ITEMS,
    WINDOW_NAMES,
    TGPTError,
)
from .features import FI, LI

log = logging.getLogger(__name__)

SIDE_PREFIX = {1: "up", -1: "dn"}
LONG, SHORT = 1, 2  # type head indices (0 = none)
STOP_REASONS = ("sl", "hard", "market", "daily_limit", "day_end")
WIN_IDX = [FI[f"win_{w}"] for w in WINDOW_NAMES]


def utility(P: float, caution: float) -> float:
    if caution < 1e-9:
        return 100.0 * P
    return 100.0 / caution * math.log(max(1.0 + caution * P, 1e-3))


@dataclass
class DayData:
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    spread: np.ndarray   # price units used for fills (already resolved from costs)
    atr: np.ndarray
    levels: np.ndarray   # [n, 18]
    feats: np.ndarray    # [n, 145]
    cand_up: np.ndarray
    cand_dn: np.ndarray
    ts: np.ndarray
    slippage: float
    commission: float
    symbol: str = ""
    label: int = 0
    pip: float = 0.0001
    series: int = 0
    n_grid: int = 0      # calendar length of the day (the live day may have fewer bars so far)
    lot_comm_rate: float = 0.0  # per-lot commission that scales with price (fraction of notional per fill)
    lot_comm_unit: float = 0.0  # per-lot commission per unit, in price units, per fill

    @property
    def n(self) -> int:
        return len(self.C)

    @property
    def last(self) -> int:
        """Index of the day's final bar on the calendar (flatten there)."""
        return (self.n_grid or self.n) - 1


def firm_candidates(feats: np.ndarray, trading) -> tuple[np.ndarray, np.ndarray]:
    win = np.zeros(len(feats), dtype=bool)
    for w in trading.firm_windows:
        win |= feats[:, FI[f"win_{w}"]] > 0.5
    out = []
    for s in ("up", "dn"):
        bias = np.zeros(len(feats), dtype=bool)
        for r in trading.firm_bias_rules:
            bias |= feats[:, FI[f"bias_{s}_{r}"]] > 0.5
        out.append((feats[:, FI[f"chain_event_{s}"]] > 0.5) & win & bias)
    return out[0], out[1]


def fx_pair(symbol: str):
    """(base, quote) of a forex symbol such as EURUSD, eurusd_5m or DAT_ASCII_USDJPY_M1; None if none is found."""
    s = re.sub("[^A-Z]", "", str(symbol).upper())
    for k in range(len(s) - 5):
        base, quote = s[k:k + 3], s[k + 3:k + 6]
        if base in CURRENCIES and quote in CURRENCIES and base != quote:
            return base, quote
    return None


def lot_commission_terms(costs: dict, symbol: str, asset_class: str, lot_size: float,
                         warn: bool = False) -> tuple[float, float]:
    """The per-lot commission of one instrument as (lot_comm_rate, lot_comm_unit), in its price currency.

    A fill of u units (per K) at price y pays u * (lot_comm_rate * y + lot_comm_unit) on top of the percentage
    commission (DESIGN_lot_commission §3).
    """
    c = float(costs.get("commission_per_lot", 0.0))
    if c <= 0:
        return 0.0, 0.0
    per_unit = c / float(lot_size)
    if asset_class != "fx":
        return 0.0, per_unit
    pair = fx_pair(symbol)
    if pair is None:
        if warn:
            log.warning("%s: no currency pair found in the symbol; commission_per_lot is taken to be in its price "
                        "currency", symbol)
        return 0.0, per_unit
    base, quote = pair
    ccy = costs.get("commission_currency", "USD")
    if quote == ccy:
        return 0.0, per_unit
    if base == ccy:
        return per_unit, 0.0
    fx = costs.get("commission_fx") or {}
    if quote in fx:
        return 0.0, per_unit * float(fx[quote])
    raise TGPTError(f"{symbol} is priced in {quote} but commission_per_lot is in {ccy}: add "
                    f"commission_fx: {{{quote}: <{quote} per 1 {ccy}>}} to the costs")


def check_lot_commission(datasets, costs_list) -> None:
    """Fail before any work starts if a per-lot commission cannot be converted for some instrument."""
    for ds, c in zip(datasets, costs_list):
        for s in ds.series:
            lot_commission_terms(c, s["symbol"], s["asset_class"], s["lot_size"], warn=True)


def make_day(arrays: dict, start: int, end: int, trading, costs: dict, pip: float, symbol="", label=0,
             series=0, asset_class: str = "fx", lot_size: float = 100000.0) -> DayData:
    """Slice one day [start, end) of series arrays (dataset mmaps or live arrays) into a DayData."""
    sl = slice(start, end)
    feats = np.asarray(arrays["features"][sl], dtype=np.float32)
    raw_spread = np.asarray(arrays["spread"][sl], dtype=float)
    const = costs["spread_pips"] * pip
    spread = np.where(np.isfinite(raw_spread), raw_spread, const) if costs["spread_from_data"] else \
        np.full(end - start, const)
    cu, cd = firm_candidates(feats, trading)
    lot_rate, lot_unit = lot_commission_terms(costs, symbol, asset_class, lot_size)
    return DayData(O=np.asarray(arrays["open"][sl], dtype=float), H=np.asarray(arrays["high"][sl], dtype=float),
                   L=np.asarray(arrays["low"][sl], dtype=float), C=np.asarray(arrays["close"][sl], dtype=float),
                   spread=spread, atr=np.asarray(arrays["atr"][sl], dtype=float),
                   levels=np.asarray(arrays["levels"][sl], dtype=float), feats=feats, cand_up=cu, cand_dn=cd,
                   ts=np.asarray(arrays["ts"][sl]), slippage=costs["slippage_pips"] * pip,
                   commission=costs["commission_rate"], symbol=symbol, label=label, pip=pip, series=series,
                   n_grid=int(arrays["n_grid"][start]), lot_comm_rate=lot_rate, lot_comm_unit=lot_unit)


class Position:
    __slots__ = ("side", "fill", "e", "d0", "q", "f_eff", "f_req", "phi", "realized", "gross", "sl", "tp", "hard",
                 "initial_sl", "mode", "emergency", "bars", "fill_bar", "decision_bar", "items", "pieces", "exits",
                 "fees")


class DayEnv:
    def __init__(self, day: DayData, trading, management: str, shape: str):
        self.d, self.t, self.mgmt, self.shape = day, trading, management, shape
        self.nS = len(trading.size_menu)
        self.i = 0
        self.pos: Position | None = None
        self.order: dict | None = None
        self.pending_close = 0.0
        self.blocked = False
        self.trades_today = 0
        self.closed_pnl = 0.0
        self.closed_gross = 0.0
        self.P_prev = 0.0
        self.event = False
        self.trades: list[dict] = []
        self.opportunities = 0
        self.done = day.n < 2

    # ------------------------------------------------------------------ helpers

    def _lv(self, name):
        return self.d.levels[self.i, LI[name]]

    def _entries_allowed(self) -> bool:
        return (not self.blocked and self.trades_today < self.t.max_trades_per_day
                and self.i <= self.d.last - self.t.no_entry_last_bars and self.pos is None and self.order is None)

    def side_allowed(self, s: int) -> bool:
        if not self._entries_allowed():
            return False
        if self.shape == "flexible":
            return True
        return bool(self.d.cand_up[self.i] if s == 1 else self.d.cand_dn[self.i])

    def kind(self) -> str:
        if self.done or self.i >= self.d.last:
            return "none"
        if self.pos is None and self.order is None:
            return "entry" if (self.side_allowed(1) or self.side_allowed(-1)) else "none"
        if self.order is not None:
            return "none"
        if self.mgmt in ("bar", "mixed"):
            return "mgmt"
        return "mgmt" if self.event else "none"

    # ------------------------------------------------------------------ menus (prices)

    def entry_price(self, s: int, item: int):
        C, a = self.d.C[self.i], self.d.atr[self.i]
        name = ENTRY_ITEMS[item]
        p = SIDE_PREFIX[s]
        if name == "market":
            return None
        if name.startswith("fvg_"):
            lvl = self._lv(f"{p}_fvg_{name[4:]}")
        elif name == "mss_retest":
            lvl = self._lv(f"{p}_mss_lvl")
        else:
            lvl = C - s * float(name.split("_")[1]) * a
        return lvl if np.isfinite(lvl) and s * (C - lvl) > 0 else math.nan

    def sl_price(self, s: int, item: int, e_ref: float):
        a = self.d.atr[self.i]
        b = self.t.stop_buffer_atr * a
        name = SL_ITEMS[item]
        p = SIDE_PREFIX[s]
        if name == "sweep":
            lvl = self._lv(f"{p}_sweep_ext") - s * b
        elif name == "fvg_c1":
            lvl = self._lv(f"{p}_fvg_c1") - s * b
        elif name == "swing":
            lvl = self._lv("swing_lo" if s == 1 else "swing_hi") - s * b
        else:
            lvl = e_ref - s * float(name.split("_")[1]) * a
        ok = np.isfinite(lvl) and s * (e_ref - lvl) >= self.t.min_stop_atr * a
        return lvl if ok else math.nan

    def tp_price(self, s: int, item: int, e_ref: float, sl: float):
        a = self.d.atr[self.i]
        name = TP_ITEMS[item]
        if name == "none":
            return None
        if name.startswith("r"):
            return e_ref + s * float(name[1:]) * abs(e_ref - sl)
        k = name.split("_")[1]
        lvl = self._lv(f"pool_{'above' if s == 1 else 'below'}_{k}")
        return lvl if np.isfinite(lvl) and s * (lvl - e_ref) > 0.1 * a else math.nan

    def tp_pool_ok(self, s: int, item: int, e_ref: float) -> bool:
        a = self.d.atr[self.i]
        k = TP_ITEMS[item].split("_")[1]
        lvl = self._lv(f"pool_{'above' if s == 1 else 'below'}_{k}")
        return bool(np.isfinite(lvl) and s * (lvl - e_ref) > 0.1 * a)

    def msl_price(self, item: int):
        pos, C, a = self.pos, self.d.C[self.i], self.d.atr[self.i]
        s = pos.side
        name = MSL_ITEMS[item]
        if name == "keep":
            lvl = pos.sl[0] if pos.sl is not None else math.nan
        elif name == "breakeven":
            lvl = pos.fill
        elif name == "swing":
            lvl = self._lv("swing_lo" if s == 1 else "swing_hi") - s * self.t.stop_buffer_atr * a
        elif name == "initial":
            lvl = pos.initial_sl
        else:
            lvl = C - s * float(name.split("_")[1]) * a
        ok = (np.isfinite(lvl) and s * (C - lvl) >= self.t.min_stop_atr * a and s * (lvl - pos.hard) > 0)
        return lvl if ok else math.nan

    def mtp_price(self, item: int):
        pos, C, a = self.pos, self.d.C[self.i], self.d.atr[self.i]
        s = pos.side
        name = MTP_ITEMS[item]
        if name == "none":
            return None
        if name == "keep":
            lvl = pos.tp[0] if pos.tp is not None else math.nan
        elif name.startswith("r"):
            lvl = pos.fill + s * float(name[1:]) * pos.d0
        else:
            lvl = self._lv(f"pool_{'above' if s == 1 else 'below'}_{name.split('_')[1]}")
        return lvl if np.isfinite(lvl) and s * (lvl - C) >= self.t.min_stop_atr * a else math.nan

    # ------------------------------------------------------------------ observation

    def masks(self) -> dict:
        nS = self.nS
        m = dict(type=np.zeros(3, bool), entry=np.zeros((2, 8), bool), size=np.ones((2, nS), bool),
                 mode=np.ones((2, 2), bool), sl=np.zeros((2, 8, 9), bool), slfrac=np.ones((2, 2), bool),
                 tp=np.zeros((2, 8, 9), bool), tpfrac=np.ones((2, 3), bool), mtype=np.zeros(6, bool),
                 msl=np.zeros(8, bool), mslfrac=np.ones(2, bool), mtp=np.zeros(8, bool), mtpfrac=np.ones(3, bool))
        m["type"][0] = True
        k = self.kind()
        if k == "entry":
            C = self.d.C[self.i]
            for si, s in enumerate((1, -1)):
                if not self.side_allowed(s):
                    continue
                for e in range(8):
                    E = self.entry_price(s, e)
                    if E is not None and not np.isfinite(E):
                        continue
                    e_ref = C if E is None else E
                    for j in range(9):
                        m["sl"][si, e, j] = np.isfinite(self.sl_price(s, j, e_ref))
                    if not m["sl"][si, e].any():
                        continue
                    m["entry"][si, e] = True
                    for j in range(9):
                        name = TP_ITEMS[j]
                        m["tp"][si, e, j] = self.tp_pool_ok(s, j, e_ref) if name.startswith("pool") else True
                if m["entry"][si].any():
                    m["type"][1 + si] = True
        elif k == "mgmt":
            pos = self.pos
            for j in range(8):
                m["msl"][j] = np.isfinite(self.msl_price(j))
                p = self.mtp_price(j)
                m["mtp"][j] = p is None or np.isfinite(p)
            can_set = bool(m["msl"].any())
            if self.mgmt == "bar":
                m["mtype"][:4] = True
            elif self.mgmt == "bracket":
                m["mtype"][3] = True
                m["mtype"][4] = can_set
            else:
                m["mtype"][:4] = True
                m["mtype"][4] = can_set
                m["mtype"][5] = pos.sl is not None or pos.tp is not None
        return m

    def pos_features(self) -> np.ndarray:
        f = np.zeros(N_POS, dtype=np.float32)
        i, C, a = self.i, self.d.C[self.i], self.d.atr[self.i]
        pos, o = self.pos, self.order
        if o is not None:
            f[1], f[2] = 1.0, o["side"]
        if pos is not None:
            s = pos.side
            f[0] = s
            f[3] = pos.phi
            open_pnl = pos.q * pos.phi * s * (C - pos.e)
            f[4] = np.clip((pos.realized + open_pnl) / pos.f_eff, -10, 10)
            f[5] = np.clip(pos.realized / pos.f_eff, -10, 10)
            f[6] = min(pos.bars / 48, 6)
            if pos.sl is not None:
                f[7], f[8] = np.clip((pos.sl[0] - C) / a, -10, 10), 1.0
            if pos.tp is not None:
                f[9], f[10] = np.clip((pos.tp[0] - C) / a, -10, 10), 1.0
            f[11] = np.clip((pos.hard - C) / a, -10, 10)
            f[12] = np.clip((pos.fill - C) / a, -10, 10)
            f[13] = 1.0 if pos.mode == "bracket" else 0.0
            f[17] = 100 * pos.f_eff / max(self.t.size_menu)
        P = self.mark(C)
        f[14] = np.clip(100 * P / self.t.daily_loss_limit, -3, 3)
        f[15] = self.trades_today / self.t.max_trades_per_day
        f[16] = float(self._entries_allowed())
        f[18] = float(self.d.cand_up[i])
        f[19] = float(self.d.cand_dn[i])
        f[20] = np.clip(self.round_trip_cost(i) / a, 0, 5)
        return f

    def lv_features(self) -> np.ndarray:
        lv = self.d.levels[self.i]
        C, a = self.d.C[self.i], self.d.atr[self.i]
        ok = np.isfinite(lv)
        dist = np.where(ok, np.clip((np.where(ok, lv, C) - C) / a, -10, 10), 0.0)
        out = np.empty(N_LV, dtype=np.float32)
        out[0::2] = ok
        out[1::2] = dist
        return out

    def observe(self) -> dict:
        k = self.kind()
        if k == "entry":
            self.opportunities += 1
        return dict(kind=k, pos=self.pos_features(), lv=self.lv_features(), masks=self.masks(), bar=self.i)

    # ------------------------------------------------------------------ money

    def _fee(self, price: float, units: float) -> float:
        """Commission of a fill of `units` (per K) at `price`, as a fraction of K: percentage + per lot."""
        d = self.d
        return units * ((d.commission + d.lot_comm_rate) * price + d.lot_comm_unit)

    def round_trip_cost(self, i: int) -> float:
        """Cost of opening and closing one unit around bar i's close, in price units: the spread, slippage on
        both sides and commission on both sides (DESIGN_lot_commission §4)."""
        d = self.d
        return float(d.spread[i] + 2 * d.slippage + 2 * self._fee(d.C[i], 1.0))

    def mark(self, price: float) -> float:
        P = self.closed_pnl
        if self.pos is not None:
            p = self.pos
            P += p.realized + p.q * p.phi * p.side * (price - p.e)
        return P

    def _pieces(self, s: int) -> dict:
        f = self.d.feats[self.i]
        p = SIDE_PREFIX[s]
        wins = [w for w, k in zip(WINDOW_NAMES, WIN_IDX) if f[k] > 0.5]
        kinds = [k for k in POOL_KINDS if f[FI[f"act_{p}_{k}"]] > 0.5]
        bias = any(f[FI[f"bias_{p}_{r}"]] > 0.5 for r in ("pd_1h", "pd_4h", "pd_day", "trend_1h"))
        return dict(in_window=bool(wins), windows=wins, bias_any=bool(bias), sweep=bool(f[FI[f"act_{p}"]] > 0.5),
                    sweep_kinds=kinds, mss=bool(f[FI[f"mss_{p}_lvl_ok"]] > 0.5),
                    fvg=bool(f[FI[f"fvgn_{p}_ok"]] > 0.5), chain_stage=int(round(3 * f[FI[f"chain_{p}_stage"]])),
                    firm_candidate=bool(self.d.cand_up[self.i] if s == 1 else self.d.cand_dn[self.i]))

    # ------------------------------------------------------------------ actions

    def _place_order(self, a: np.ndarray) -> None:
        s = 1 if a[A["type"]] == LONG else -1
        C, at = self.d.C[self.i], self.d.atr[self.i]
        e_item = int(a[A["entry"]])
        E = self.entry_price(s, e_item)
        e_ref = C if E is None else E
        bracket = self.mgmt == "bracket" or (self.mgmt == "mixed" and a[A["mode"]] == 1)
        if bracket:
            S = self.sl_price(s, int(a[A["sl"]]), e_ref)
            T = self.tp_price(s, int(a[A["tp"]]), e_ref, S)
            sl = (S, SL_FRACS[int(a[A["slfrac"]])])
            tp = None if T is None else (T, TP_FRACS[int(a[A["tpfrac"]])])
        else:
            S = e_ref - s * self.t.emergency_stop_atr * at
            sl, tp = (S, 1.0), None
        items = dict(entry_item=ENTRY_ITEMS[e_item], size_pct=self.t.size_menu[int(a[A["size"]])],
                     sl_item=SL_ITEMS[int(a[A["sl"]])] if bracket else "emergency",
                     slfrac=sl[1], tp_item=TP_ITEMS[int(a[A["tp"]])] if bracket else "none",
                     tpfrac=tp[1] if tp else None, mode="bracket" if bracket else "bar")
        self.order = dict(side=s, market=E is None, E=E, sl=sl, tp=tp, mode=items["mode"],
                          f_req=self.t.size_menu[int(a[A["size"]])] / 100.0, placed=self.i, items=items,
                          pieces=self._pieces(s), decision_bar=self.i)

    def _apply_mgmt(self, a: np.ndarray) -> None:
        pos = self.pos
        mt = MGMT_TYPES[int(a[A["mtype"]])]
        if mt.startswith("close_"):
            self.pending_close = int(mt.split("_")[1]) / 100.0
        elif mt == "set_levels":
            S = self.msl_price(int(a[A["msl"]]))
            T = self.mtp_price(int(a[A["mtp"]]))
            pos.sl = (S, SL_FRACS[int(a[A["mslfrac"]])])
            pos.tp = None if T is None else (T, TP_FRACS[int(a[A["mtpfrac"]])])
            pos.mode = "bracket"
            pos.emergency = False
        elif mt == "remove_levels":
            pos.sl = pos.tp = None
            pos.mode = "bar"
            pos.emergency = False

    def apply(self, a) -> None:
        k = self.kind()
        if k == "entry" and a is not None and a[A["type"]] in (LONG, SHORT):
            self._place_order(np.asarray(a))
        elif k == "mgmt" and a is not None:
            self._apply_mgmt(np.asarray(a))

    # ------------------------------------------------------------------ fills

    def _open(self, price: float, j: int, market: bool) -> bool:
        o = self.order
        s = o["side"]
        S = o["sl"][0]
        d0 = abs(price - S)
        if d0 < 1e-12:
            return False
        half = self.d.spread[j] / 2
        pos = Position()
        pos.side, pos.fill, pos.d0 = s, price, d0
        pos.q = min(o["f_req"] / d0, self.t.max_leverage / price)
        pos.f_eff = pos.q * d0
        pos.f_req = o["f_req"]
        pos.e = price + s * (half + (self.d.slippage if market else 0.0))
        pos.phi = 1.0
        pos.fees = self._fee(price, pos.q)
        pos.realized = -pos.fees
        pos.gross = 0.0
        pos.sl, pos.tp = o["sl"], o["tp"]
        pos.initial_sl = S
        pos.mode = o["mode"]
        pos.emergency = o["mode"] == "bar"
        pos.bars = 0
        pos.fill_bar, pos.decision_bar = j, o["decision_bar"]
        pos.items, pos.pieces = o["items"], o["pieces"]
        pos.exits = []
        self.pos = pos
        self._recompute_hard()
        self.trades_today += 1
        self.order = None
        return True

    def _recompute_hard(self) -> None:
        p = self.pos
        p.hard = p.e + p.side * (-self.t.risk_budget_mult * p.f_eff - p.realized) / (p.q * p.phi)

    def _close(self, frac: float, y: float, j: int, reason: str) -> None:
        p = self.pos
        g = min(frac * p.phi, p.phi)
        if p.phi - g < 1e-9:
            g = p.phi
        slip = self.d.slippage if reason in STOP_REASONS else 0.0
        y_eff = y - p.side * (self.d.spread[j] / 2 + slip)
        fee = self._fee(y, p.q * g)
        p.realized += p.q * g * p.side * (y_eff - p.e) - fee
        p.fees += fee
        p.gross += p.q * g * p.side * (y - p.fill)
        p.phi -= g
        p.exits.append(dict(bar=int(j), price=float(y), frac=float(g), reason=reason))
        if p.phi <= 1e-9:
            self._finish(j)
        else:
            self._recompute_hard()

    def _finish(self, j: int) -> None:
        p = self.pos
        self.closed_pnl += p.realized
        self.closed_gross += p.gross
        rec = dict(series=self.d.series, symbol=self.d.symbol, day=int(self.d.label), side=int(p.side),
                   decision_bar=int(p.decision_bar), fill_bar=int(p.fill_bar), exit_bar=int(j),
                   fill_ts=int(self.d.ts[p.fill_bar]), fill=float(p.fill), e=float(p.e), d0=float(p.d0),
                   f_eff_pct=100 * p.f_eff, q=float(p.q), R=float(p.realized / p.f_eff),
                   pnl_pct=100 * p.realized, gross_pnl_pct=100 * p.gross, commission_pct=100 * p.fees,
                   hold_bars=int(j - p.fill_bar),
                   exits=list(p.exits), partial=len(p.exits) > 1)
        rec.update(p.items)
        rec.update(p.pieces)
        self.trades.append(rec)
        self.pos = None
        self.event = False

    def _levels(self, j: int, entry_bar: bool) -> None:
        """Adverse levels first (stop, hard stop); the target only if nothing adverse happened (§9.4 B/C)."""
        p = self.pos
        if p is None:
            return
        s = p.side
        O = self.d.O[j]
        worst = self.d.L[j] if s == 1 else self.d.H[j]
        best = self.d.H[j] if s == 1 else self.d.L[j]
        level_fill = False
        adverse = False

        def adv(x, lvl):
            return s * (x - lvl) <= 0

        if not entry_bar:
            if adv(O, p.hard):
                self._close(1.0, O, j, "hard")
                return
            if p.sl is not None and adv(O, p.sl[0]):
                frac = p.sl[1]
                p.sl = None
                self._close(frac, O, j, "sl")
                adverse = level_fill = True
                if self.pos is None:
                    return
                if adv(O, p.hard):
                    self._close(1.0, O, j, "hard")
                    return
        if not adverse:
            if p.sl is not None and adv(worst, p.sl[0]):
                lvl, frac = p.sl
                p.sl = None
                self._close(frac, lvl, j, "sl")
                adverse = level_fill = True
                if self.pos is None:
                    return
            elif p.sl is None and adv(worst, p.hard):
                self._close(1.0, p.hard, j, "hard")
                return
        if adverse and self.pos is not None and adv(worst, p.hard):
            self._close(1.0, p.hard, j, "hard")
            return
        if not adverse and not entry_bar and p.tp is not None and s * (best - p.tp[0]) >= 0:
            lvl, frac = p.tp
            p.tp = None
            self._close(frac, lvl, j, "tp")
            level_fill = True
        if level_fill and self.pos is not None:
            self.event = True

    def _simulate_bar(self, j: int) -> None:
        d = self.d
        self.event = False
        o = self.order
        if o is not None:
            s = o["side"]
            S = o["sl"][0]
            if j == d.last:
                self.order = None
            elif s * (d.O[j] - S) <= 0:
                self.order = None
            elif o["market"]:
                if self._open(d.O[j], j, market=True):
                    self._levels(j, entry_bar=False)
                else:
                    self.order = None
            else:
                touched = d.L[j] <= o["E"] if s == 1 else d.H[j] >= o["E"]
                if touched:
                    if self._open(o["E"], j, market=False):
                        self._levels(j, entry_bar=True)
                    else:
                        self.order = None
                elif j - o["placed"] >= self.t.order_ttl_bars:
                    self.order = None
        elif self.pos is not None:
            if self.pending_close > 0:
                frac, self.pending_close = self.pending_close, 0.0
                self._close(frac, d.O[j], j, "market")
            self._levels(j, entry_bar=False)
        self.pending_close = 0.0
        if self.pos is not None:
            self.pos.bars += 1
        # day limits and end of day
        P = self.mark(d.C[j])
        if self.pos is not None and P <= -self.t.daily_loss_limit / 100:
            self._close(1.0, d.C[j], j, "daily_limit")
            self.order = None
            self.blocked = True
        elif P <= -self.t.daily_loss_limit / 100:
            self.order = None
            self.blocked = True
        if j == d.last:
            if self.pos is not None:
                self._close(1.0, d.C[j], j, "day_end")
            self.order = None

    def step(self, a=None) -> float:
        """Apply the decision taken at the close of bar i, simulate bar i+1, return the reward."""
        if self.done:
            return 0.0
        self.apply(a)
        j = self.i + 1
        self._simulate_bar(j)
        P = self.mark(self.d.C[j])
        r = utility(P, self.t.caution) - utility(self.P_prev, self.t.caution)
        self.P_prev = P
        self.i = j
        if j >= self.d.n - 1:  # end of the day, or of the data available so far
            self.done = True
        return r

    @property
    def day_pnl(self) -> float:
        return self.mark(self.d.C[self.i])

    @property
    def day_gross(self) -> float:
        g = self.closed_gross
        if self.pos is not None:
            p = self.pos
            g += p.gross + p.q * p.phi * p.side * (self.d.C[self.i] - p.fill)
        return g
