import numpy as np

from trading_gpt_v0.cli import main
from trading_gpt_v0.dataset import DaySampler, load_dataset, make_windows, val_subset


def test_build_and_sample(workdir):
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    ds = load_dataset("syn_small")
    d = ds.days
    assert len(d) == 30 and d["usable"].all()
    assert (np.bincount(d["split"]) == [20, 4, 6]).all()  # 10 train / 2 val / 3 test days per series
    assert ds.a["features"].shape == (30 * 288, 145)
    s = DaySampler([ds], [1.0], np.random.default_rng(0), shape="flexible")
    picks = s.sample(8)
    assert all(ds.days["split"][r] == 0 for _, r in picks)
    w = make_windows(picks, [ds], 96)
    for i, (_, r) in enumerate(picks):
        first = int(ds.days["first"][r])
        p = w["prefix"][i]
        np.testing.assert_array_equal(w["x"][i, p], ds.a["features"][first])
        assert w["n"][i] == 288 and w["mask"][i].sum() == p + 288
    assert len(val_subset(ds, 3)) == 3
