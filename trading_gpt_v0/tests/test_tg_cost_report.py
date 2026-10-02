"""Addition 1: dataset costs without a rebuild, and the cost lines of the report."""

import pytest

from conftest import SYN_SMALL, write_yaml
from trading_gpt_v0.cli import main
from trading_gpt_v0.config import COSTS_DEFAULT, dataset_costs
from trading_gpt_v0.dataset import load_dataset
from trading_gpt_v0.evaluate import _break_even_lines, _cost_lines, _costs_text
from trading_gpt_v0.metrics import cost_pips


def test_dataset_yaml_costs_apply_without_rebuild(workdir):
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    built = load_dataset("syn_small").spec.costs
    write_yaml(workdir / "configs/datasets/syn_small.yaml", {**SYN_SMALL, "costs": {"commission_per_lot": 2.5}})
    assert dataset_costs("syn_small", built)["commission_per_lot"] == 2.5
    (workdir / "configs/datasets/syn_small.yaml").unlink()
    assert dataset_costs("syn_small", built)["commission_per_lot"] == 0.0


def test_cost_pips_and_report_lines():
    trades = [dict(symbol="X", q=10.0, gross_pnl_pct=0.3, pnl_pct=0.25, commission_pct=0.02),
              dict(symbol="X", q=10.0, gross_pnl_pct=-0.1, pnl_pct=-0.15, commission_pct=0.02)]
    allc, comm = cost_pips(trades, {"X": 0.0001})
    assert allc["X"] == pytest.approx(0.5) and comm["X"] == pytest.approx(0.2)
    assert _costs_text([dict(COSTS_DEFAULT)]).startswith("none (switched off")
    assert _costs_text({**COSTS_DEFAULT, "commission_per_lot": 2.5}) == \
        "spread 0 pips, slippage 0 pips, commission 2.5 USD per lot per side"
    m = {"model": {"n_trades": 3, "total_pnl_pct": 4.0}, "gross_total_pnl_pct": 6.5, "commission_total_pct": 1.0,
         "cost_pips_median": 1.25, "commission_pips_median": 0.5}
    assert _cost_lines(m) == ["Before costs the model made +6.5%; costs took 2.5% of capital, of which commission "
                              "1.0%. A round trip cost 1.25 pips on average (commission 0.50 pips).\n"]
    assert _cost_lines({**m, "model": {"n_trades": 0, "total_pnl_pct": 0.0}}) == []
    assert _break_even_lines(2.0) == ["The average trade earned 2.00 pips before costs, so a round-trip cost above "
                                      "2.00 pips would erase the profit.\n"]
    assert _break_even_lines(-8.49) == ["Even before costs the average trade lost 8.49 pips, so there was no profit "
                                        "for costs to erase.\n"]
    assert _break_even_lines(float("nan")) == []
