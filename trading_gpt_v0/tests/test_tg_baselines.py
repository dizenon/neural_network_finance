import numpy as np
import pandas as pd
import pytest

from trading_gpt_v0.backtest import apply_kill_switch, run_days
from trading_gpt_v0.baselines import DoNothing, RandomTrader, Textbook
from trading_gpt_v0.cli import main
from trading_gpt_v0.config import COSTS_DEFAULT, TRADING_DEFAULTS, TradingSpec
from trading_gpt_v0.dataset import load_dataset
from trading_gpt_v0.metrics import (block_bootstrap_ci, break_even_pips, max_drawdown, profit_factor,
                                    trade_metrics, wilson)


@pytest.fixture
def syn(workdir):
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    return load_dataset("syn_small")


def picks_all(ds):
    return [(0, int(r)) for r in ds.day_rows((0, 1, 2))]


def test_textbook_follows_rule_set_a(syn):
    tr = TradingSpec(**TRADING_DEFAULTS)
    for mgmt in ("bracket", "bar", "mixed"):
        res = run_days(Textbook(mgmt), [syn], picks_all(syn), tr, mgmt, "firm", [COSTS_DEFAULT])
        assert res.trades, "the textbook should find some setups in 30 synthetic days"
        for t in res.trades:
            assert t["firm_candidate"] and t["entry_item"] == "fvg_near"
            assert set(t["windows"]) & {"ny_am_kz", "ny_sb_am", "ny_sb_pm"}
            assert set(t["sweep_kinds"]) & {"asia", "ltf_swing"}
            if mgmt != "bar":
                assert t["sl_item"] in ("sweep", "fvg_c1") and t["tp_item"] in ("pool_1", "r2")


def test_random_and_nothing(syn):
    tr = TradingSpec(**TRADING_DEFAULTS)
    a = run_days(RandomTrader("mixed", 0.3, seed=3), [syn], picks_all(syn), tr, "mixed", "flexible", [COSTS_DEFAULT])
    b = run_days(RandomTrader("mixed", 0.3, seed=3), [syn], picks_all(syn), tr, "mixed", "flexible", [COSTS_DEFAULT])
    assert len(a.trades) > 0 and a.daily["pnl_pct"].equals(b.daily["pnl_pct"])
    z = run_days(DoNothing(), [syn], picks_all(syn), tr, "bracket", "flexible", [COSTS_DEFAULT])
    assert (z.daily["pnl_pct"] == 0).all() and not z.trades


def test_metrics_basics():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3) and hi == pytest.approx(0.596, abs=1e-3)
    assert max_drawdown(np.array([1.0, -2.0, 0.5, -1.0, 3.0])) == pytest.approx(2.5)
    assert profit_factor(np.array([2.0, -1.0])) == 2.0 and profit_factor(np.array([1.0])) == 99.0
    assert profit_factor(np.array([])) == 0.0
    trades = [dict(symbol="X", q=10.0, gross_pnl_pct=0.3), dict(symbol="X", q=10.0, gross_pnl_pct=-0.1)]
    assert break_even_pips(trades, {"X": 0.0001})["X"] == pytest.approx(0.002 / 20 / 0.0001)
    d = pd.DataFrame(dict(dataset="d", series=0, label=np.arange(40), pnl_pct=0.25))
    lo, hi = block_bootstrap_ci(d)
    assert lo == pytest.approx(0.25) and hi == pytest.approx(0.25)
    tm = trade_metrics([dict(R=1.0, pnl_pct=1.0, hold_bars=3, partial=False, f_eff_pct=1.0)], 5)
    assert tm["trades_per_week"] == 1.0 and tm["win_rate"] == 1.0


def test_kill_switch():
    d = pd.DataFrame(dict(dataset="d", series=0, label=np.arange(5), pnl_pct=[-15.0, -6.0, 3.0, 2.0, 1.0],
                          gross_pnl_pct=0.0, utility=0.0, n_trades=1, traded=True))
    out, _ = apply_kill_switch(d, [], 20.0)
    assert list(out["pnl_pct"]) == [-15.0, -6.0, 0, 0, 0] and out["stopped"].sum() == 3
