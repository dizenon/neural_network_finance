import numpy as np
import pandas as pd
import pytest

from trading_gpt_v0.config import (CALENDAR_DEFAULT, dataset_spec_from_dict, load_dataset_spec,
                                   load_model_spec, resolve_arch, resolve_trading)
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.timeutil import (date_to_label, day_grid, label_to_date, last_bar_of_window,
                                     session_clock, to_utc)

FX = dict(CALENDAR_DEFAULT)


def utc(s):
    return pd.DatetimeIndex([pd.Timestamp(s, tz="UTC")])


def test_et_conversion_and_dst():
    for local, expected in [("2024-01-08 07:00", "2024-01-08 12:00"), ("2024-03-11 07:00", "2024-03-11 11:00")]:
        u = pd.Timestamp(local, tz="America/New_York").tz_convert("UTC")
        assert u == pd.Timestamp(expected, tz="UTC")
        minute, _, _ = session_clock(pd.DatetimeIndex([u]), FX)
        assert minute[0] == 7 * 60


def test_trading_day_labels():
    sun18 = pd.Timestamp("2024-01-07 18:00", tz="America/New_York").tz_convert("UTC")
    mon1655 = pd.Timestamp("2024-01-08 16:55", tz="America/New_York").tz_convert("UTC")
    mon17 = pd.Timestamp("2024-01-08 17:00", tz="America/New_York").tz_convert("UTC")
    sat = pd.Timestamp("2024-01-06 10:00", tz="America/New_York").tz_convert("UTC")
    _, label, keep = session_clock(pd.DatetimeIndex([sun18, mon1655, mon17, sat]), FX)
    assert label_to_date(label[0]) == "2024-01-08"
    assert label_to_date(label[1]) == "2024-01-08"
    assert label_to_date(label[2]) == "2024-01-09"
    assert list(keep) == [True, True, True, False]


def test_grid_lengths():
    lab = date_to_label("2024-01-08")
    g = day_grid(lab, FX, 5)
    assert len(g) == 288
    assert pd.Timestamp(g[0], unit="s", tz="UTC") == pd.Timestamp("2024-01-07 22:00", tz="UTC")
    fut = dict(FX, day_start="18:00", day_end="17:00")
    assert len(day_grid(lab, fut, 5)) == 276
    # a 24x7 day across the DST change has 23 hours
    crypto = dict(FX, trading_weekdays=[0, 1, 2, 3, 4, 5, 6])
    assert len(day_grid(date_to_label("2024-03-10"), crypto, 5)) == 276


def test_tz_parsing():
    naive = pd.DatetimeIndex([pd.Timestamp("2024-01-08 10:00")])
    assert to_utc(naive, "UTC-05:00")[0] == pd.Timestamp("2024-01-08 15:00", tz="UTC")
    assert to_utc(naive, "UTC+02:00")[0] == pd.Timestamp("2024-01-08 08:00", tz="UTC")
    # broker clock = New York + 7h: 10:00 -> 03:00 NY (winter) -> 08:00 UTC
    assert to_utc(naive, "ny_plus_7")[0] == pd.Timestamp("2024-01-08 08:00", tz="UTC")
    summer = pd.DatetimeIndex([pd.Timestamp("2024-07-08 10:00")])
    assert to_utc(summer, "ny_plus_7")[0] == pd.Timestamp("2024-07-08 07:00", tz="UTC")
    assert to_utc(naive, "Europe/London")[0] == pd.Timestamp("2024-01-08 10:00", tz="UTC")


def test_last_bar_of_window():
    m = np.array([295, 300, 1430, 1435, 120])
    assert list(last_bar_of_window(m, 120, 300, 5)) == [True, False, False, False, False]
    assert list(last_bar_of_window(m, 1200, 1440, 5)) == [False, False, False, True, False]


def test_strict_config(tmp_path):
    with pytest.raises(TGPTError, match="unknown keys"):
        dataset_spec_from_dict({"name": "x", "source": "synthetic", "bogus": 1,
                                "split": {"train_end": "2021-01-01", "val_end": "2021-02-01"}})
    with pytest.raises(TGPTError, match="data_tz is required"):
        dataset_spec_from_dict({"name": "x", "source": "csv", "csv_dir": "d", "csv_format": "metatrader",
                                "split": {"train_end": "2021-01-01", "val_end": "2021-02-01"}})


def test_shipped_configs_load(monkeypatch):
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    for p in sorted((root / "configs" / "datasets").glob("*.yaml")):
        load_dataset_spec(p.stem)
    for p in sorted((root / "configs" / "models").glob("*.yaml")):
        spec = load_model_spec(p.stem)
        resolve_trading(spec)
        assert resolve_arch(spec).context_len == 396
