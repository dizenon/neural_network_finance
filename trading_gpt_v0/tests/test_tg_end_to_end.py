"""End-to-end checks on synthetic forex data. Run with `python -m pytest -m slow` (~45 min on 4 CPUs)."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from trading_gpt_v0.cli import main

pytestmark = pytest.mark.slow
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        shutil.copytree(REPO / "configs", root / "configs")
        for ds in ("synthetic_fx", "synthetic_noedge"):
            main(["data", "import", "--dataset", ds])
            main(["data", "build", "--dataset", ds])
        yield root


def seen_metrics(root, model, split="test"):
    m = json.loads((root / f"models/{model}/eval/{split}/metrics.json").read_text())
    return next(iter(m.values()))["seen"]


def test_learns_planted_edge(built):
    main(["train", "--model", "syn_firm_bracket"])
    main(["evaluate", "--model", "syn_firm_bracket", "--split", "test"])
    m = seen_metrics(built, "syn_firm_bracket")
    assert m["model"]["ci_lo"] > 0, m["model"]
    assert m["model"]["total_pnl_pct"] > m["random_median_total_pnl_pct"]
    trades = pd.read_csv(built / "models/syn_firm_bracket/eval/test/trades.csv")
    assert len(trades) > 0 and trades["firm_candidate"].all()  # firm mode never drops a piece


def test_no_phantom_profit_on_noise(built):
    main(["train", "--model", "syn_noedge_bracket"])
    main(["evaluate", "--model", "syn_noedge_bracket", "--split", "test"])
    m = seen_metrics(built, "syn_noedge_bracket")
    assert m["model"]["ci_lo"] <= 0, m["model"]  # a significant profit on pure noise would mean look-ahead


@pytest.mark.parametrize("model", ["syn_firm_bar", "syn_firm_mixed", "syn_flex_bracket"])
def test_smoke_all_styles(built, model):
    main(["train", "--model", model])
    main(["evaluate", "--model", model, "--split", "test"])
    out = built / f"models/{model}/eval/test"
    for f in ("report.md", "metrics.json", "trades.csv", "daily.csv", "equity.png"):
        assert (out / f).exists(), f
    if model == "syn_firm_bar":  # this smoke model trades with costs switched on
        assert "commission 2.5 USD per lot per side" in (out / "report.md").read_text()
    raw = pd.read_csv(built / "data/raw/synthetic_fx/SYN000.csv")
    recent = built / "SYN000.csv"
    raw.iloc[-288 * 8 - 100:-100].to_csv(recent, index=False)  # ends mid-day, so a signal is due
    main(["replay", "--model", model, "--csv", str(recent), "--out", str(built / f"replay_{model}")])
    assert (built / f"replay_{model}/signals.csv").exists()
    main(["signal", "--model", model, "--csv", str(recent)])
    assert any((built / "signals" / model).glob("*.json"))
    main(["compare", "--models", model])
    if model == "syn_flex_bracket":  # this smoke model learned with doing nothing punished
        assert "no trade was punished by 0.05% of capital, fading" in (out / "report.md").read_text()
        assert "| punished 0.05%, fades |" in (built / "runs/compare_test.md").read_text()
