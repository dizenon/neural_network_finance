import math

import numpy as np
import pytest

from trading_gpt_v0.config import TRADING_DEFAULTS, TradingSpec
from trading_gpt_v0.constants import (ACTION_FIELDS, ENTRY_ITEMS, MGMT_TYPES, MSL_ITEMS, MTP_ITEMS, N_POS, SL_ITEMS,
                                      TP_ITEMS)
from trading_gpt_v0.env import DayData, DayEnv, utility

ATR = 0.001


def trading(**kw):
    d = dict(TRADING_DEFAULTS)
    d.update(kw)
    return TradingSpec(**d)


def day(rows, n=40, spread=0.0, slippage=0.0, commission=0.0, cand=None, lot_rate=0.0, lot_unit=0.0):
    """rows: {bar: (O, H, L, C)}; other bars are flat at the previous close."""
    O, H, L, C = (np.full(n, 1.1) for _ in range(4))
    last = 1.1
    for t in range(n):
        if t in rows:
            O[t], H[t], L[t], C[t] = rows[t]
        else:
            O[t] = H[t] = L[t] = C[t] = last
        last = C[t]
    cu = np.zeros(n, bool) if cand is None else cand
    return DayData(O=O, H=H, L=L, C=C, spread=np.full(n, spread), atr=np.full(n, ATR),
                   levels=np.full((n, 18), np.nan), feats=np.zeros((n, 145), np.float32), cand_up=cu,
                   cand_dn=np.zeros(n, bool), ts=np.arange(n) * 300, slippage=slippage, commission=commission,
                   lot_comm_rate=lot_rate, lot_comm_unit=lot_unit)


def act(**kw):
    a = np.full(len(ACTION_FIELDS), -1)
    names = dict(entry=ENTRY_ITEMS, sl=SL_ITEMS, tp=TP_ITEMS, mtype=MGMT_TYPES, msl=MSL_ITEMS, mtp=MTP_ITEMS)
    for k, v in kw.items():
        a[ACTION_FIELDS.index(k)] = names[k].index(v) if k in names else v
    return a


def long_bracket(entry="market", sl="atr_1", tp="r2", slfrac=1, tpfrac=2, size=2):
    return act(type=1, entry=entry, size=size, sl=sl, slfrac=slfrac, tp=tp, tpfrac=tpfrac)


def run(env, actions):
    """actions: {bar: action}; returns total reward."""
    total = 0.0
    while not env.done:
        a = actions.get(env.i)
        total += env.step(a)
    return total


def test_market_entry_fills_next_open():
    env = DayEnv(day({1: (1.1001, 1.1002, 1.1000, 1.1001)}), trading(), "bracket", "flexible")
    env.step(long_bracket())
    p = env.pos
    assert p.fill == 1.1001 and p.d0 == pytest.approx(1.1001 - 1.099)
    assert p.tp[0] == pytest.approx(1.1 + 2 * 0.001)


def test_limit_fill_expiry_and_gap_cancel():
    env = DayEnv(day({3: (1.1, 1.1, 1.0994, 1.0996)}), trading(), "bracket", "flexible")
    env.step(long_bracket(entry="pull_0.5"))  # buy limit at 1.0995
    assert env.order is not None
    env.step()
    env.step()
    assert env.pos is not None and env.pos.fill == pytest.approx(1.0995)
    env = DayEnv(day({}), trading(order_ttl_bars=6), "bracket", "flexible")
    env.step(long_bracket(entry="pull_0.5"))
    for _ in range(4):  # bars 2..5: still waiting (active for bars 1..6)
        env.step()
    assert env.order is not None
    env.step()  # bar 6: expires
    assert env.order is None and env.pos is None
    env = DayEnv(day({1: (1.0980, 1.0985, 1.0975, 1.0980)}), trading(), "bracket", "flexible")
    env.step(long_bracket(entry="pull_0.5"))  # opens below the stop (1.0985): cancelled
    assert env.order is None and env.pos is None and not env.trades


def test_limit_fill_and_stop_in_same_bar():
    env = DayEnv(day({1: (1.1, 1.1, 1.0980, 1.0990)}), trading(), "bracket", "flexible")
    run(env, {0: long_bracket(entry="pull_0.5")})  # E 1.0995, stop 1.0985
    t = env.trades[0]
    assert t["R"] == pytest.approx(-1.0) and t["exits"][0]["reason"] == "sl"


def test_stop_beats_target_in_one_bar():
    env = DayEnv(day({1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.104, 1.098, 1.1)}), trading(), "bracket", "flexible")
    run(env, {0: long_bracket()})
    assert env.trades[0]["exits"][0]["reason"] == "sl" and env.trades[0]["R"] == pytest.approx(-1.0)


def test_partial_target_then_breakeven():
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1012, 1.1, 1.1008), 4: (1.1008, 1.1008, 1.0995, 1.1)}
    env = DayEnv(day(rows), trading(), "bracket", "flexible")
    env.step(long_bracket(tp="r1", tpfrac=1))  # fills at bar 1; target 1.101 closes 50%
    assert env.kind() == "none"
    env.step()  # bar 2 reaches the target
    assert env.pos.phi == pytest.approx(0.5) and env.kind() == "mgmt"
    m = env.masks()
    assert list(np.flatnonzero(m["mtype"])) == [3, 4]  # bracket: close all or set new levels
    env.step(act(mtype="set_levels", msl="breakeven", mslfrac=1, mtp="none"))
    run(env, {})
    t = env.trades[0]
    assert [e["reason"] for e in t["exits"]] == ["tp", "sl"]
    assert t["R"] == pytest.approx(0.5)


def test_partial_stop_and_hard_ceiling():
    env = DayEnv(day({1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1, 1.090, 1.091)}), trading(), "bracket", "flexible")
    run(env, {0: long_bracket(slfrac=0)})  # stop closes 50%
    t = env.trades[0]
    assert [e["reason"] for e in t["exits"]] == ["sl", "hard"]
    assert t["R"] == pytest.approx(-1.5)


def test_bar_close_50_next_open_and_masks():
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.101, 1.1, 1.101), 3: (1.102, 1.102, 1.102, 1.102)}
    env = DayEnv(day(rows), trading(), "bar", "flexible")
    env.step(act(type=1, entry="market", size=2))
    assert env.pos.sl[0] == pytest.approx(1.1 - 3 * ATR)
    env.step()
    m = env.masks()
    assert list(np.flatnonzero(m["mtype"])) == [0, 1, 2, 3]  # pure bar: no set/remove
    env.step(act(mtype="close_50"))
    assert env.pos.exits[0]["price"] == 1.102 and env.pos.phi == pytest.approx(0.5)


def test_mixed_remove_levels_leaves_hard_stop():
    env = DayEnv(day({1: (1.1, 1.1, 1.1, 1.1)}), trading(), "mixed", "flexible")
    env.step(act(type=1, entry="market", size=2, mode=1, sl="atr_1", slfrac=1, tp="r2", tpfrac=2))
    assert env.kind() == "mgmt" and env.masks()["mtype"][5]
    env.step(act(mtype="remove_levels"))
    assert env.pos.sl is None and env.pos.tp is None
    assert env.pos.hard == pytest.approx(1.1 - 1.5 * 0.001)


def test_daily_limit_and_day_end():
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1, 1.0995, 1.0996)}
    env = DayEnv(day(rows), trading(daily_loss_limit=0.2), "bar", "flexible")
    run(env, {0: act(type=1, entry="market", size=2)})  # 1% risk over 3 ATR; a 0.4 ATR drop loses 0.13%..
    assert not env.blocked
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1, 1.0985, 1.0986)}
    env = DayEnv(day(rows), trading(daily_loss_limit=0.4), "bar", "flexible")
    run(env, {0: act(type=1, entry="market", size=2)})
    assert env.blocked and env.trades[0]["exits"][0]["reason"] == "daily_limit"
    env = DayEnv(day({1: (1.1, 1.1, 1.1, 1.1)}), trading(), "bar", "flexible")
    run(env, {0: act(type=1, entry="market", size=2)})
    assert env.trades[0]["exits"][-1]["reason"] == "day_end"


def test_leverage_cap():
    env = DayEnv(day({1: (1.1, 1.1, 1.1, 1.1)}), trading(min_stop_atr=0.01), "bracket", "flexible")
    env.d.atr[:] = 0.00001
    env.step(long_bracket(sl="atr_4", size=3))  # 2% over 0.4 pip: capped by 30x leverage
    p = env.pos
    assert p.q == pytest.approx(30 / 1.1) and p.f_eff < 0.02


def test_costs_exact_and_gross_unchanged():
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1025, 1.1, 1.1)}
    env = DayEnv(day(rows, spread=0.0002, slippage=0.0001, commission=1e-5), trading(), "bracket", "flexible")
    run(env, {0: long_bracket()})
    t = env.trades[0]
    q = 0.01 / 0.001
    e = 1.1 + 0.0001 + 0.0001
    y = 1.102 - 0.0001  # target fill: half spread, no slippage
    expected = q * (y - e) - 1e-5 * 1.1 * q - 1e-5 * 1.102 * q
    assert t["pnl_pct"] == pytest.approx(100 * expected)
    assert t["gross_pnl_pct"] == pytest.approx(100 * q * 0.002)


def test_lot_commission_exact_and_gross_unchanged():
    # $2.5 per lot on a dollar-priced pair: 2.5 / 100000 per unit, on the entry fill and on the exit fill
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1025, 1.1, 1.1)}
    env = DayEnv(day(rows, lot_unit=2.5e-5), trading(), "bracket", "flexible")
    run(env, {0: long_bracket()})
    t = env.trades[0]
    q = 0.01 / 0.001  # 1% risk over a 1-ATR stop: 10 units per K (= 1 lot on a 10,000 account)
    assert t["commission_pct"] == pytest.approx(100 * 2 * q * 2.5e-5)  # 0.05% of K = $5 on $10,000
    assert t["pnl_pct"] == pytest.approx(100 * (q * 0.002 - 2 * q * 2.5e-5))
    assert t["gross_pnl_pct"] == pytest.approx(100 * q * 0.002)


def test_lot_commission_partial_closes_pay_their_share():
    # price-scaled per-lot commission (a USD/JPY-style pair): each fill pays units * rate * price
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1012, 1.1, 1.1008), 4: (1.1008, 1.1008, 1.0995, 1.1)}
    env = DayEnv(day(rows, lot_rate=2.5e-5), trading(), "bracket", "flexible")
    run(env, {0: long_bracket(tp="r1", tpfrac=1)})  # target 1.101 closes 50%; the rest closes at the day's end
    t = env.trades[0]
    assert [e["reason"] for e in t["exits"]] == ["tp", "day_end"]
    q = 10.0
    fees = q * 2.5e-5 * (1.1 + 0.5 * 1.101 + 0.5 * 1.1)
    assert t["commission_pct"] == pytest.approx(100 * fees)
    assert t["pnl_pct"] == pytest.approx(100 * (q * 0.5 * 0.001 - fees))


def test_cost_input():
    env = DayEnv(day({}, spread=0.0002, slippage=0.0001, commission=1e-5, lot_unit=2.5e-5), trading(), "bracket",
                 "flexible")
    f = env.pos_features()
    assert len(f) == N_POS
    # (spread + 2 slippage + 2 commission per unit) / ATR = (0.0002 + 0.0002 + 2 * (1.1e-5 + 2.5e-5)) / 0.001
    assert f[20] == pytest.approx(0.472)
    assert DayEnv(day({}), trading(), "bracket", "flexible").pos_features()[20] == 0.0
    assert DayEnv(day({}, spread=0.01), trading(), "bracket", "flexible").pos_features()[20] == 5.0


def test_rewards_telescope():
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1, 1.0995, 1.0996), 5: (1.0996, 1.1012, 1.0996, 1.101)}
    env = DayEnv(day(rows), trading(), "bracket", "flexible")
    total = run(env, {0: long_bracket(tp="r1")})
    assert total == pytest.approx(utility(env.day_pnl, 10.0))
    assert math.isclose(env.day_pnl, env.trades[0]["pnl_pct"] / 100)


def test_firm_masks_only_on_candidates():
    cand = np.zeros(40, bool)
    cand[5] = True
    env = DayEnv(day({}, cand=cand), trading(), "bracket", "firm")
    kinds = []
    while not env.done:
        kinds.append(env.kind())
        env.step()
    assert [i for i, k in enumerate(kinds) if k == "entry"] == [5]
    env = DayEnv(day({}), trading(), "bracket", "flexible")
    assert env.kind() == "entry" and env.masks()["type"].all()
