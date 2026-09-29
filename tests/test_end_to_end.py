"""End-to-end checks on synthetic data with known structure. Run with `pytest -m slow`."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import write_yaml
from marketgpt.cli import main
from marketgpt.dataset import compute_unigram, dataset_dir
from marketgpt.registry import read_card
from marketgpt.tokenizer import TokenizerSpec

pytestmark = pytest.mark.slow

SYNTH = {
    "name": "synthetic_hourly", "source": "synthetic", "interval": "1h", "start": "2015-01-01",
    "synthetic": {"n_series": 24, "n_bars": 6000, "seed": 0},
    "split": {"train_end": "2015-06-30", "val_end": "2015-07-31", "holdout_mod": 4},
}
TINY = {"name": "synthetic_tiny", "datasets": [{"name": "synthetic_hourly", "weight": 1.0}],
        "architecture": "tiny", "evaluation": {"origin_stride": 10, "max_origins": 500}}
IID = {"name": "iid_tiny", "datasets": [{"name": "synthetic_iid", "weight": 1.0}],
       "architecture": "tiny", "training": {"max_steps": 400}}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root)
        write_yaml(root / "configs/datasets/synthetic_hourly.yaml", SYNTH)
        write_yaml(root / "configs/models/synthetic_tiny.yaml", TINY)
        write_yaml(root / "configs/models/iid_tiny.yaml", IID)
        main(["data", "download", "--dataset", "synthetic_hourly"])
        main(["data", "build", "--dataset", "synthetic_hourly"])
        main(["train", "--model", "synthetic_tiny"])
        yield root


def test_model_learns_known_structure(trained):
    tr = read_card("synthetic_tiny")["training"]
    assert tr["best_val_ce_ret"] <= tr["unigram_val_ce_ret"] - 0.02


def test_no_lookahead_leakage_on_iid_tokens(trained):
    src, dst = dataset_dir("synthetic_hourly"), dataset_dir("synthetic_iid")
    shutil.copytree(src, dst)
    meta = json.loads((dst / "meta.json").read_text())
    n = len(np.load(dst / "ret_tok.npy"))
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.ones(129))
    ret = rng.choice(129, size=n, p=p).astype(np.uint8)
    vol = rng.integers(0, 16, size=n).astype(np.uint8)
    np.save(dst / "ret_tok.npy", ret)
    np.save(dst / "vol_tok.npy", vol)
    meta["name"] = "synthetic_iid"
    meta["unigram"] = compute_unigram(ret, vol, meta["series"], TokenizerSpec())
    (dst / "meta.json").write_text(json.dumps(meta))
    main(["train", "--model", "iid_tiny"])
    tr = read_card("iid_tiny")["training"]
    assert tr["best_val_ce_ret"] >= tr["unigram_val_ce_ret"] - 0.002


def test_evaluation_calibrated(trained):
    main(["evaluate", "--model", "synthetic_tiny", "--split", "test"])
    out = trained / "models/synthetic_tiny/eval/test"
    metrics = json.loads((out / "metrics.json").read_text())
    h1 = metrics["synthetic_hourly"]["seen"]["horizons"]["1"]
    assert 0.70 <= h1["model"]["coverage"]["0.8"] <= 0.90
    assert h1["model"]["scaled_crps"] <= 1.02 * h1["unigram"]["scaled_crps"]
    for f in ("report.md", "calibration.png", "pit.png", "fan_1.png", "ce_by_year.csv"):
        assert (out / f).exists()


def test_forecast_from_csv(trained):
    csv = trained / "data/raw/synthetic/synthetic_hourly/SYN001.csv"
    main(["forecast", "--model", "synthetic_tiny", "--csv", str(csv), "--horizon", "24",
          "--out", "fc"])
    out = trained / "fc"
    for f in ("paths.csv", "summary.csv", "fan_chart.png", "forecast.json"):
        assert (out / f).exists()
    s = pd.read_csv(out / "summary.csv")
    assert len(s) == 24
    q = s[["p05", "p10", "p25", "p50", "p75", "p90", "p95"]].to_numpy()
    assert np.all(np.diff(q, axis=1) >= 0)
