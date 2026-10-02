import numpy as np

from helpers import make_bars
from trading_gpt_v0.constants import POOL_KINDS, scaled_detector
from trading_gpt_v0.detectors import build_htf, compute_shape, pivot_high, pivot_low

DET = scaled_detector("5m")
LTF = POOL_KINDS.index("ltf_swing")


def shape(rows, start="2024-01-08 10:00"):
    bars, spec = make_bars(rows, start)
    return compute_shape(bars, spec, DET), bars


def test_pivots_and_plateaus():
    h = np.array([1, 2, 3, 2, 1.0])
    assert list(np.flatnonzero(pivot_high(h, 2))) == [2]
    p = np.array([1, 3, 3, 1, 0.0])
    assert list(np.flatnonzero(pivot_high(p, 1))) == [1]  # strict on the left, >= on the right
    assert list(np.flatnonzero(pivot_low(-p, 1))) == [1]


BASE = [(1.100, 1.1010, 1.0990, 1.1000), (1.100, 1.1005, 1.0980, 1.0990), (1.099, 1.0995, 1.0950, 1.0970),
        (1.097, 1.0990, 1.0960, 1.0980), (1.098, 1.1000, 1.0970, 1.0990)]  # swing low at bar 2 (1.0950)


def test_sweep_closeback_one_bar():
    sh, _ = shape(BASE + [(1.099, 1.0995, 1.0940, 1.0960)])
    up = sh["up"]
    assert up["sweep"][5] == 1 and up["sw_kinds"][5, LTF] == 1
    assert up["sw_closeback"][5] == 1
    assert up["act_ext"][5] == 1.0940


def test_sweep_closeback_three_bars_and_failure():
    rows = BASE + [(1.099, 1.0995, 1.0940, 1.0945), (1.0945, 1.0949, 1.0938, 1.0948), (1.0948, 1.0960, 1.0944, 1.0955)]
    up = shape(rows)[0]["up"]
    assert up["sweep"][5] == 0 and up["sweep"][6] == 0 and up["sweep"][7] == 1
    assert up["sw_closeback"][7] == 3 and up["act_ext"][7] == 1.0938
    rows = BASE + [(1.099, 1.0995, 1.0940, 1.0945), (1.0945, 1.0949, 1.0938, 1.0946),
                   (1.0946, 1.0949, 1.0941, 1.0947), (1.0947, 1.0960, 1.0945, 1.0958)]
    up = shape(rows)[0]["up"]
    assert up["sweep"][5:9].sum() == 0  # no closeback within 3 bars: a breakdown, and the pool is taken


def test_mss_fires_once():
    rows = [(1.099, 1.1000, 1.0990, 1.0995), (1.0995, 1.1010, 1.0990, 1.1000), (1.100, 1.1030, 1.0995, 1.1010),
            (1.101, 1.1020, 1.1000, 1.1005), (1.1005, 1.1010, 1.0995, 1.1000), (1.100, 1.1015, 1.0995, 1.1010),
            (1.101, 1.1045, 1.1005, 1.1040), (1.104, 1.1060, 1.1035, 1.1055)]
    up = shape(rows)[0]["up"]
    assert up["mss"][6] == 1 and up["mss_orders"][6, 1] == 1
    assert up["mss_level"][6] == 1.1030
    assert up["mss_orders"][7, 1] == 0


def test_fvg_formation_and_touch():
    rows = [(1.0990, 1.1000, 1.0985, 1.0995), (1.0995, 1.1030, 1.0995, 1.1028), (1.1028, 1.1040, 1.1010, 1.1035),
            (1.1035, 1.1040, 1.1020, 1.1030), (1.1030, 1.1032, 1.1005, 1.1010)]
    up = shape(rows)[0]["up"]
    assert up["fvg"][2] == 1
    assert up["fvgn_near"][2] == 1.1010 and up["fvgn_far"][2] == 1.1000 and up["fvgn_c1"][2] == 1.0985
    assert up["fvgn_near"][3] == 1.1010
    assert np.isnan(up["fvgn_near"][4])  # touched (low 1.1005 <= near 1.1010) -> removed


def test_london_pool_valid_after_session():
    from helpers import flat_rows
    sh, bars = shape(flat_rows(70), start="2024-01-08 01:00")
    lvl = sh["up"]["london_lvl"]
    minute = bars.minute.astype(int)
    i_455 = int(np.flatnonzero(minute == 4 * 60 + 55)[0])
    assert np.isnan(lvl[i_455]) and np.isfinite(lvl[i_455 + 1])
    assert lvl[i_455 + 1] == bars.low[(minute >= 120) & (minute < 300)].min()


def test_htf_completion():
    from helpers import flat_rows
    bars, _ = make_bars(flat_rows(30), start="2024-01-07 17:00")
    bars.interval_min = 5
    h = build_htf(bars, 60)
    assert list(h["done_at"][:2]) == [11, 23]
    assert h["high"][0] == bars.high[:12].max()


def test_chain_event_property():
    from trading_gpt_v0.config import dataset_spec_from_dict
    from trading_gpt_v0.cleaning import prepare_bars
    from trading_gpt_v0.sources import synthetic
    spec = dataset_spec_from_dict({"name": "s", "source": "synthetic", "split": {"train_end": "2021-01-08",
                                   "val_end": "2021-01-12"}, "synthetic": {"n_series": 1, "n_days": 6}})
    bars = prepare_bars(synthetic.generate_series(0, spec.synthetic), spec)
    sh = compute_shape(bars, spec, DET)
    for s in ("up", "dn"):
        o = sh[s]
        ev = o["chain_event"] == 1
        assert ev.sum() > 0
        assert (o["chain_stage"][ev] == 3).all()
        assert (o["sweep"][ev] + o["mss"][ev] + o["fvg"][ev] > 0).all()
