"""Addition 1: commission-per-lot settings, the currency rule and older checkpoints."""

from dataclasses import asdict

import pytest

from trading_gpt_v0.config import (COSTS_DEFAULT, PRESETS, TRADING_DEFAULTS, ArchSpec, dataset_spec_from_dict,
                                   model_spec_from_dict)
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.env import fx_pair, lot_commission_terms
from trading_gpt_v0.registry import load_policy, model_dir, save_checkpoint

CSV = {"name": "h", "source": "csv", "csv_dir": "x", "split": {"train_end": "2024-01-15", "val_end": "2024-01-19"}}


def test_cost_settings_defaults_and_validation():
    c = dataset_spec_from_dict({**CSV, "costs": {"commission_per_lot": 2.5}}).costs
    assert c["commission_per_lot"] == 2.5 and c["commission_currency"] == "USD" and c["commission_fx"] == {}
    assert c["commission_rate"] == 0.0
    for bad in ({"commission_per_lot": -1}, {"commission_per_lot": "2.5"}, {"commission_per_lot": True},
                {"commission_currency": "usd"}, {"commission_fx": {"JPY": 0}}, {"commission_fx": {"yen": 150}},
                {"commission_fx": [150]}, {"commision_per_lot": 2.5}):
        with pytest.raises(TGPTError):
            dataset_spec_from_dict({**CSV, "costs": bad})
    m = model_spec_from_dict({"name": "m", "datasets": [{"name": "d", "weight": 1}], "architecture": "tiny",
                              "costs": {"commission_per_lot": 3, "commission_fx": {"JPY": 150}}})
    assert m.costs["commission_per_lot"] == 3.0 and m.costs["commission_fx"] == {"JPY": 150.0}


def test_fx_pair():
    assert fx_pair("EURUSD") == ("EUR", "USD")
    assert fx_pair("my_latest_eurusd_5m") == ("EUR", "USD")
    assert fx_pair("DAT_ASCII_USDJPY_M1") == ("USD", "JPY")
    assert fx_pair("EURUSDm") == ("EUR", "USD")
    assert fx_pair("SYN000") is None and fx_pair("GER40") is None


def test_lot_commission_terms():
    c = {**COSTS_DEFAULT, "commission_per_lot": 2.5}
    assert lot_commission_terms(c, "EURUSD", "fx", 100000) == (0.0, pytest.approx(2.5e-5))  # priced in dollars
    assert lot_commission_terms(c, "USDJPY", "fx", 100000) == (pytest.approx(2.5e-5), 0.0)  # starts with dollars
    with pytest.raises(TGPTError, match="commission_fx"):
        lot_commission_terms(c, "EURJPY", "fx", 100000)  # a cross needs a rate
    jpy = {**c, "commission_fx": {"JPY": 150.0}}
    assert lot_commission_terms(jpy, "EURJPY", "fx", 100000) == (0.0, pytest.approx(2.5e-5 * 150))
    assert lot_commission_terms(c, "SYN000", "fx", 100000) == (0.0, pytest.approx(2.5e-5))
    assert lot_commission_terms(c, "BTCUSDT", "crypto", 1) == (0.0, pytest.approx(2.5))
    eur = {**c, "commission_currency": "EUR"}
    assert lot_commission_terms(eur, "EURUSD", "fx", 100000) == (pytest.approx(2.5e-5), 0.0)
    assert lot_commission_terms(COSTS_DEFAULT, "EURJPY", "fx", 100000) == (0.0, 0.0)  # off: never an error


def test_older_checkpoint_refused(workdir):
    save_checkpoint(model_dir("old") / "best.pt", {"arch": asdict(ArchSpec(**PRESETS["tiny"])), "model_state": {},
                                                  "trading": dict(TRADING_DEFAULTS), "costs": [dict(COSTS_DEFAULT)]})
    with pytest.raises(TGPTError, match="older version"):
        load_policy("old")
