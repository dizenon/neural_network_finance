import numpy as np
import pandas as pd
import pytest

from trading_gpt_v0.cleaning import prepare_bars
from trading_gpt_v0.config import dataset_spec_from_dict

SPLIT = {"train_end": "2024-01-15", "val_end": "2024-01-19"}


def spec(**kw):
    d = {"name": "c", "source": "csv", "csv_dir": "x", "split": SPLIT}
    d.update(kw)
    return dataset_spec_from_dict(d)


def et(s):
    return pd.Timestamp(s, tz="America/New_York").tz_convert("UTC")


def frame(rows):
    return pd.DataFrame([{"ts": et(t), "open": o, "high": h, "low": lo, "close": c} for t, o, h, lo, c in rows])


def full_day(day="2024-01-08", start=1.1):
    idx = pd.date_range(et(f"{pd.Timestamp(day) - pd.Timedelta(days=1):%Y-%m-%d} 17:00"), periods=288, freq="5min")
    p = start + 0.0001 * np.arange(288)
    return pd.DataFrame({"ts": idx, "open": p, "high": p + 0.0002, "low": p - 0.0002, "close": p})


def test_dedup_and_repair():
    df = frame([("2024-01-07 17:00", 1.0, 1.0, 1.0, 1.0), ("2024-01-07 17:00", 1.1, 1.0, 1.2, 1.15),
                ("2024-01-07 17:05", 1.15, 1.2, 1.1, 1.18)])
    b = prepare_bars(df, spec(), live=True)
    assert b.open[0] == 1.1 and b.high[0] == 1.2 and b.low[0] == 1.0
    assert len(b) == 2


def test_resample_1m_to_5m():
    rows = [(f"2024-01-07 17:0{i}", 1 + i, 1 + i + 0.5, 1 + i - 0.5, 1 + i + 0.1) for i in range(5)]
    b = prepare_bars(frame(rows), spec(raw_interval="1m"), live=True)
    assert len(b) == 1
    assert (b.open[0], b.high[0], b.low[0], b.close[0]) == (1, 5.5, 0.5, pytest.approx(5.1))


def test_forward_fill_and_missing_days():
    df = full_day()
    df = df.drop(index=[10, 11])
    b = prepare_bars(df, spec(), live=False)
    assert len(b) == 288
    assert b.filled[10] and b.filled[11] and not b.filled[12]
    assert b.close[10] == b.close[9] == b.open[11]
    assert b.days["usable"].iloc[0]
    df2 = full_day().iloc[:200]  # 30% missing at the end of the day
    b2 = prepare_bars(df2, spec(), live=False)
    assert not b2.days["usable"].iloc[0]
    assert b2.days["missing_frac"].iloc[0] == pytest.approx(88 / 288)


def test_live_does_not_fill_future_and_holidays_skipped():
    df = pd.concat([full_day("2024-01-08"), full_day("2024-01-10", 1.2).iloc[:50]])
    b = prepare_bars(df, spec(), live=True)
    assert len(b) == 288 + 50  # Jan 9 has no data at all -> skipped, Jan 10 truncated
    assert list(b.days["complete"]) == [True, False]
    assert b.n_grid[-1] == 288
