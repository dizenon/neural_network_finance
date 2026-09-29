import numpy as np
import pytest

from marketgpt.config import load_dataset_spec
from marketgpt.constants import IGNORE, MarketGPTError
from marketgpt.dataset import (
    TokenDataset,
    TrainSampler,
    build_dataset,
    collate_windows,
    cut_seconds,
    eval_windows,
    is_holdout,
    load_dataset,
    select_origins,
)
from marketgpt.sources import synthetic


@pytest.fixture
def ds(workdir):
    synthetic.download(load_dataset_spec("synth_small"))
    build_dataset("synth_small")
    return load_dataset("synth_small")


def series_of(ds, start):
    for i, s in enumerate(ds.series):
        if s["offset"] <= start < s["offset"] + s["length"]:
            return i
    raise AssertionError("start outside every series")


def test_arrays_consistent(ds):
    total = sum(s["length"] for s in ds.series)
    for k, a in ds.arrays.items():
        assert len(a) == total, k
    off = 0
    for s in ds.series:
        assert s["offset"] == off
        off += s["length"]


def test_split_boundaries(ds):
    tc, vc = cut_seconds("2015-02-10"), cut_seconds("2015-02-20")
    ts = ds.arrays["ts"]
    for s in ds.series:
        o, te, ve, n = s["offset"], s["train_end"], s["val_end"], s["length"]
        assert np.all(ts[o:o + te] < tc) and np.all(ts[o + te:o + n] >= tc)
        assert np.all(ts[o:o + ve] < vc) and np.all(ts[o + ve:o + n] >= vc)


def test_holdout_rule_and_sampler_excludes_holdout(ds):
    assert is_holdout("SYN001", 3) == is_holdout("SYN001", 3)
    assert not is_holdout("SYN001", 0)
    for s in ds.series:
        assert s["holdout"] == is_holdout(s["base_symbol"], 3)
    L = 64
    sampler = TrainSampler([ds], [1.0], L, np.random.default_rng(0))
    b = sampler.sample(10_000)
    for start in b["start"]:
        s = ds.series[series_of(ds, start)]
        assert not s["holdout"]
        # the whole window lies inside the series' training range
        assert start - s["offset"] + L <= s["train_end"] - 1
    # inputs/targets are the shifted window
    i = 0
    st = b["start"][i]
    np.testing.assert_array_equal(b["ret_in"][i], ds.arrays["ret_tok"][st:st + L])
    np.testing.assert_array_equal(b["ret_tgt"][i], ds.arrays["ret_tok"][st + 1:st + L + 1])


def fake_dataset(name, lengths, train_ends):
    series, off = [], 0
    for i, (n, te) in enumerate(zip(lengths, train_ends)):
        series.append({"symbol": f"S{i}", "base_symbol": f"S{i}", "asset_class": "other",
                       "interval": "1d", "has_volume": True, "offset": off, "length": n,
                       "train_end": te, "val_end": n, "holdout": False})
        off += n
    arrays = {"ret_tok": np.zeros(off, dtype=np.uint8), "vol_tok": np.zeros(off, dtype=np.uint8),
              "ts": np.arange(off, dtype=np.int64)}
    meta = {"name": name, "series": series, "tokenizer": {}, "unigram": {}, "spec": {"interval": "1d"}}
    return TokenDataset(meta, arrays)


def test_window_distribution_uniform():
    ds = fake_dataset("f", [1000, 3000], [1000, 3000])
    sampler = TrainSampler([ds], [1.0], 100, np.random.default_rng(0))
    starts = sampler.sample(20_000)["start"]
    frac0 = np.mean(starts < 1000)
    assert abs(frac0 - 900 / 3800) < 0.05 * (900 / 3800)


def test_mixture_weights():
    a = fake_dataset("a", [500], [500])
    b = fake_dataset("b", [500], [500])
    sampler = TrainSampler([a, b], [0.8, 0.2], 50, np.random.default_rng(1))
    d = sampler.sample(20_000)["dataset"]
    assert abs(np.mean(d == 0) - 0.8) < 0.02


def test_sampler_errors_when_no_eligible_series():
    ds = fake_dataset("f", [100], [100])
    with pytest.raises(MarketGPTError):
        TrainSampler([ds], [1.0], 200, np.random.default_rng(0))


def test_eval_windows_score_each_target_once(ds):
    L = 64
    stride = L // 2
    for split in ("val", "test"):
        for group in ("seen", "unseen"):
            wins = eval_windows(ds, split, group, L)
            scored = {}
            for w in wins:
                assert w.e - w.a <= L
                for j in range(w.score_from, w.e + 1):
                    key = (w.series, j)
                    assert key not in scored
                    scored[key] = j - w.a  # context length
            for si in ds.group_indices(group):
                lo, hi = ds.split_range(ds.series[si], split)
                for j in range(max(1, lo), hi):
                    assert (si, j) in scored
                    assert scored[(si, j)] >= min(j, L - stride + 1)
            if wins:
                batch = collate_windows(ds, wins[:8])
                n_scored = sum(w.e - w.score_from + 1 for w in wins[:8])
                assert (batch["ret_tgt"] != IGNORE).sum() == n_scored


def test_origins_respect_bounds(ds):
    H = 24
    origins = select_origins(ds, "test", "seen", H, 10, 10_000, 0)
    assert origins
    for si, o in origins:
        lo, hi = ds.split_range(ds.series[si], "test")
        assert o >= 63 and o + 1 >= lo and o + H <= hi - 1
    capped = select_origins(ds, "test", "seen", H, 10, 5, 0)
    assert len(capped) == 5
