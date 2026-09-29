import numpy as np
import pandas as pd

from marketgpt.cleaning import clean_bars


def frame(ts, close, volume):
    return pd.DataFrame({"timestamp": ts, "close": close, "volume": volume})


def days(n, start="2020-01-01"):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n, freq="D")]


def test_duplicate_timestamp_last_wins():
    df = frame(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"], [1, 2, 3, 4], [1, 1, 1, 1])
    (seg,) = clean_bars(df, "1d", 1, 0.2)
    assert seg.close.tolist() == [1, 3, 4]


def test_unsorted_input_sorted():
    df = frame(["2020-01-03", "2020-01-01", "2020-01-02"], [3, 1, 2], [1, 1, 1])
    (seg,) = clean_bars(df, "1d", 1, 0.2)
    assert seg.close.tolist() == [1, 2, 3]
    assert np.all(np.diff(seg.ts) > 0)


def test_bad_close_rows_dropped():
    df = frame(days(5), [1, 0, -2, np.nan, 5], [1] * 5)
    (seg,) = clean_bars(df, "1d", 1, 0.2)
    assert seg.close.tolist() == [1, 5]


def test_bad_volume_becomes_nan():
    df = frame(days(10), [1] * 10, [1, 0, -1, np.nan, 5, 6, 7, 8, 9, 10])
    (seg,) = clean_bars(df, "1d", 1, 0.5)
    assert np.isnan(seg.volume[1:4]).all()
    assert seg.volume[0] == 1 and seg.volume[4] == 5


def test_gap_splits_segments():
    ts = days(10, "2020-01-01") + days(10, "2020-06-01")
    df = frame(ts, np.arange(1, 21), [1] * 20)
    segs = clean_bars(df, "1d", 5, 0.2)
    assert [s.suffix for s in segs] == ["", "#2"]
    assert len(segs[0].close) == 10 and len(segs[1].close) == 10


def test_short_segments_dropped():
    ts = days(3, "2020-01-01") + days(10, "2020-06-01")
    segs = clean_bars(frame(ts, np.arange(1, 14), [1] * 13), "1d", 5, 0.2)
    assert len(segs) == 1 and segs[0].suffix == ""


def test_has_volume_false_when_too_many_na():
    vol = [np.nan] * 3 + [1] * 7  # 30% NA
    (seg,) = clean_bars(frame(days(10), [1] * 10, vol), "1d", 1, 0.2)
    assert seg.has_volume is False
