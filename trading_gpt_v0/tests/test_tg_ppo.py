import json

import numpy as np
import pytest

from conftest import write_yaml
from trading_gpt_v0.cli import main
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.dataset import DaySampler, load_dataset
from trading_gpt_v0.ppo import gae

SMOKE = {"name": "smoke", "datasets": [{"name": "syn_small", "weight": 1.0}], "architecture": "tiny",
         "shape": "flexible", "management": "bracket", "costs": {"spread_pips": 0.5, "commission_per_lot": 2.5},
         "training": {"iters": 2, "pretrain_steps": 5, "bc_steps": 5, "bc_days": 4, "val_days": 2,
                      "days_per_iter": 4, "eval_every": 1}}


def test_gae_hand_example():
    adv, ret = gae(np.array([1.0, 0.0, 2.0]), np.array([0.5, 0.2, 1.0]), 0.95)
    np.testing.assert_allclose(adv, [2.3625, 1.75, 1.0])
    np.testing.assert_allclose(ret, adv + [0.5, 0.2, 1.0])


def test_training_smoke(workdir):
    write_yaml(workdir / "configs/models/smoke.yaml", SMOKE)
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    main(["train", "--model", "smoke"])
    out = workdir / "models/smoke"
    for f in ("train_log.csv", "best.pt", "last.pt", "model_card.json", "training_curves.png"):
        assert (out / f).exists(), f
    card = json.loads((out / "model_card.json").read_text())
    assert card["management"] == "bracket" and card["training"]["iters_run"] == 2
    assert card["costs"][0]["commission_per_lot"] == 2.5
    with pytest.raises(SystemExit):
        main(["train", "--model", "smoke"])  # refuses to overwrite


def test_firm_without_candidates_raises(workdir):
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    ds = load_dataset("syn_small")
    ds.days["cand_hint"] = False
    with pytest.raises(TGPTError, match="no firm candidates"):
        DaySampler([ds], [1.0], np.random.default_rng(0), shape="firm")
