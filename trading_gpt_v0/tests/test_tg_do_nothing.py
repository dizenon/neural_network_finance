"""Addition 2: the learning toggle that can punish doing nothing (DESIGN_do_nothing §7)."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import write_yaml
from trading_gpt_v0.cli import main
from trading_gpt_v0.config import model_spec_from_dict, resolve_train
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.evaluate import _learning_text
from trading_gpt_v0.ppo import decision_rewards, idle_days, idle_share, punish_idle_days, punishment_at
from trading_gpt_v0.registry import do_nothing_label

BASE = {"name": "m", "datasets": [{"name": "syn_small", "weight": 1.0}], "architecture": "tiny"}
PUNISHED = {"name": "pun", "datasets": [{"name": "syn_small", "weight": 1.0}], "architecture": "tiny",
            "shape": "flexible", "management": "bracket",
            "training": {"iters": 2, "pretrain_steps": 5, "bc_steps": 5, "bc_days": 4, "val_days": 2,
                         "days_per_iter": 4, "eval_every": 1, "do_nothing": "punished"}}


def train_spec(**training):
    return resolve_train(model_spec_from_dict(dict(BASE, training=training)))


def test_do_nothing_settings_defaults_and_validation():
    t = train_spec()
    assert (t.do_nothing, t.do_nothing_punishment, t.do_nothing_fade) == ("free", 0.05, True)
    t = train_spec(do_nothing="punished", do_nothing_punishment=1, do_nothing_fade=False)
    assert (t.do_nothing, t.do_nothing_punishment, t.do_nothing_fade) == ("punished", 1.0, False)
    assert isinstance(t.do_nothing_punishment, float)
    for bad, msg in ((dict(do_nothing="sometimes"), "do_nothing must be one of"),
                     (dict(do_nothing_punishment=0), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=-0.1), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=1.5), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=True), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment="0.05"), "do_nothing_punishment must be"),
                     (dict(do_nothing_fade="yes"), "do_nothing_fade must be"),
                     (dict(do_nothing_level=0.1), "unknown keys")):
        with pytest.raises(TGPTError, match=msg):
            train_spec(**bad)


def test_punishment_schedule():
    free = train_spec(do_nothing_punishment=0.2)
    stay = train_spec(do_nothing="punished", do_nothing_punishment=0.2, do_nothing_fade=False)
    fade = train_spec(do_nothing="punished", do_nothing_punishment=0.2)
    assert [punishment_at(free, it, 300) for it in (0, 150, 299)] == [0.0, 0.0, 0.0]
    assert [punishment_at(stay, it, 300) for it in (0, 150, 299)] == [0.2, 0.2, 0.2]
    assert punishment_at(fade, 0, 300) == 0.2
    assert punishment_at(fade, 75, 300) == pytest.approx(0.2 * (1 - 75 / 149.5))
    assert [punishment_at(fade, it, 300) for it in (150, 200, 299)] == [0.0, 0.0, 0.0]  # the second half is free
    assert punishment_at(fade, 0, 1) == 0.2  # a one-iteration run (a short final model) gets full strength


def test_idle_days_get_the_punishment_on_their_last_decision():
    # day 0: two entry decisions, no trade -> idle; day 1: traded -> not idle; day 2: no chance -> not idle;
    # day 3: entry decisions listed out of bar order, no trade -> idle, and its last decision is the one at bar 10
    def rec(day, bar, kind):
        return dict(day=day, bar=bar, kind=kind)

    records = [rec(0, 3, 0), rec(0, 7, 0), rec(1, 5, 0), rec(1, 6, 1), rec(1, 8, 1), rec(3, 10, 0), rec(3, 2, 0)]
    daily = pd.DataFrame({"n_trades": [0, 1, 0, 0]})
    rewards = [np.zeros(12), np.array([0, 0, 0, 0, 0, 0, 0, 0.5, 0, -0.25, 0, 0]), np.zeros(12), np.zeros(12)]
    assert idle_days(records, daily) == [0, 3]
    assert idle_share(records, daily) == pytest.approx(2 / 3)
    assert idle_share([rec(1, 6, 1)], daily) == 0.0  # no entry decision at all: no chance, so not idle
    R, by_day = decision_rewards(records, rewards)
    np.testing.assert_allclose(R, [0, 0, 0, 0.5, -0.25, 0, 0])
    out = punish_idle_days(R, by_day, records, daily, 0.05)
    np.testing.assert_allclose(out, [0, -0.05, 0, 0.5, -0.25, -0.05, 0])  # day 0 at bar 7, day 3 at bar 10
    np.testing.assert_allclose(R, [0, 0, 0, 0.5, -0.25, 0, 0])  # the input is left unchanged


def test_report_and_list_labels():
    free, fade = train_spec(), train_spec(do_nothing="punished")
    stay = train_spec(do_nothing="punished", do_nothing_punishment=0.1, do_nothing_fade=False)
    assert _learning_text(free) == "doing nothing was free (no punishment for days without a trade)."
    assert _learning_text(fade) == ("a day with a chance to trade but no trade was punished by 0.05% of capital, "
                                    "fading to zero halfway through learning. The results below are real profit; the "
                                    "punishment is not counted.")
    assert "punished by 0.1% of capital, for the whole of learning." in _learning_text(stay)
    assert do_nothing_label({"training": {}}) == "free"  # a card from before this setting existed
    assert do_nothing_label({"training": {"do_nothing": "punished", "do_nothing_punishment": 0.05,
                                          "do_nothing_fade": True}}) == "punished 0.05%, fades"
    assert do_nothing_label({"training": {"do_nothing": "punished", "do_nothing_punishment": 0.1,
                                          "do_nothing_fade": False}}) == "punished 0.1%, stays"


def test_new_model_flag(workdir):
    main(["new-model", "--name", "pun", "--datasets", "syn_small:1", "--preset", "tiny", "--do-nothing", "punished"])
    assert yaml.safe_load((workdir / "configs/models/pun.yaml").read_text())["training"] == {"do_nothing": "punished"}
    main(["new-model", "--name", "fre", "--datasets", "syn_small:1", "--preset", "tiny"])
    assert "training" not in yaml.safe_load((workdir / "configs/models/fre.yaml").read_text())


def test_training_with_punishment(workdir):
    write_yaml(workdir / "configs/models/pun.yaml", PUNISHED)
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    main(["train", "--model", "pun"])
    card = json.loads((workdir / "models/pun/model_card.json").read_text())
    tr = card["training"]
    assert (tr["do_nothing"], tr["do_nothing_punishment"], tr["do_nothing_fade"]) == ("punished", 0.05, True)
    ppo = pd.read_csv(workdir / "models/pun/train_log.csv").query("stage == 'ppo'")
    assert ppo["punishment"].tolist() == [0.05, 0.0]  # full strength in the first iteration, 0 in the last
    assert ppo["train_idle_share"].between(0, 1).all()
