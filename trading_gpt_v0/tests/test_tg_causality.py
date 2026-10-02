"""The look-ahead guard: features at bar t must not change when later bars are removed."""

import numpy as np

from trading_gpt_v0.cleaning import prepare_bars
from trading_gpt_v0.config import dataset_spec_from_dict
from trading_gpt_v0.features import build_features
from trading_gpt_v0.sources import synthetic


def test_features_are_causal():
    spec = dataset_spec_from_dict({"name": "s", "source": "synthetic",
                                   "split": {"train_end": "2021-01-15", "val_end": "2021-01-19"},
                                   "synthetic": {"n_series": 1, "n_days": 15}})
    raw = synthetic.generate_series(0, spec.synthetic)
    full_bars = prepare_bars(raw, spec, live=True)
    full = build_features(full_bars, spec)
    rng = np.random.default_rng(0)
    for cut in sorted(rng.integers(300, len(raw) - 10, size=5)):
        bars = prepare_bars(raw.iloc[:cut], spec, live=True)
        part = build_features(bars, spec)
        assert len(bars) == cut
        np.testing.assert_array_equal(part["features"], full["features"][:cut])
        np.testing.assert_array_equal(part["levels"], full["levels"][:cut])
        np.testing.assert_array_equal(part["atr"], full["atr"][:cut])
