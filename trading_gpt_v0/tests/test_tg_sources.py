import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from trading_gpt_v0.config import dataset_spec_from_dict
from trading_gpt_v0.sources import binance, csv_import, synthetic
from trading_gpt_v0.sources.base import sanitize_symbol

SPLIT = {"train_end": "2021-01-15", "val_end": "2021-01-19"}


def test_histdata(tmp_path):
    p = tmp_path / "DAT_ASCII_EURUSD_M1_2024.csv"
    p.write_text("20240102 170000;1.104290;1.104340;1.104280;1.104320;0\n"
                 "20240102 170100;1.104320;1.104400;1.104300;1.104350;0\n")
    df = csv_import.parse_file(p, "histdata", "UTC-05:00")
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-02 22:00", tz="UTC")
    assert df["close"].iloc[1] == pytest.approx(1.10435)


def test_metatrader_spread_and_tz(tmp_path):
    p = tmp_path / "EURUSD.csv"
    p.write_text("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
                 "2024.01.08\t10:00:00\t1.1\t1.2\t1.0\t1.15\t50\t0\t12\n")
    df = csv_import.parse_file(p, "metatrader", "ny_plus_7", spread_scale=0.00001)
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-08 08:00", tz="UTC")
    assert df["spread"].iloc[0] == pytest.approx(0.00012)
    assert df["volume"].iloc[0] == 50


def test_dukascopy(tmp_path):
    p = tmp_path / "EURUSD.csv"
    p.write_text("Gmt time,Open,High,Low,Close,Volume\n02.01.2024 00:05:00.000,1.1,1.2,1.0,1.15,3\n")
    df = csv_import.parse_file(p, "dukascopy", "UTC")
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-02 00:05", tz="UTC")


def test_generic_date_time_and_epoch(tmp_path):
    p = tmp_path / "X.csv"
    p.write_text("Date,Time,Open,High,Low,Close\n2024-01-08,10:00,1,2,0.5,1.5\n")
    df = csv_import.parse_file(p, "generic", "UTC+02:00")
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-08 08:00", tz="UTC")
    q = tmp_path / "Y.csv"
    q.write_text("timestamp,open,high,low,close\n1704708000000,1,2,0.5,1.5\n")
    df = csv_import.parse_file(q, "generic", "UTC")
    assert df["ts"].iloc[0] == pd.Timestamp("2024-01-08 10:00", tz="UTC")


def test_symbol_regex_concatenates_years(workdir):
    d = workdir / "imp"
    d.mkdir()
    (d / "DAT_ASCII_EURUSD_M1_2023.csv").write_text("20231229 165900;1.1;1.1;1.1;1.1;0\n")
    (d / "DAT_ASCII_EURUSD_M1_2024.csv").write_text("20240102 170000;1.2;1.2;1.2;1.2;0\n")
    spec = dataset_spec_from_dict({"name": "h", "source": "csv", "csv_dir": str(d), "csv_format": "histdata",
                                   "split": SPLIT, "start": "2020-01-01"})
    rep = csv_import.import_data(spec)
    assert rep.ok == ["EURUSD"]
    raw = pd.read_csv(workdir / "data/raw/h/EURUSD.csv")
    assert len(raw) == 2 and list(raw.columns[:7]) == ["timestamp", "open", "high", "low", "close", "volume",
                                                        "spread"]


def test_binance_parser():
    rows = "open_time,o,h,l,c,v\n1609459200000,1,2,0.5,1.5,10\n1735689600000000,1,2,0.5,1.5,10\n"
    df = binance.parse_kline_csv(rows.encode())
    assert list(df["timestamp"]) == ["2021-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.csv", rows)
    assert len(binance.parse_zip(buf.getvalue())) == 2


def test_sanitize():
    assert sanitize_symbol("^GSPC") == "_GSPC" and sanitize_symbol("BRK-B") == "BRK-B"


def test_synthetic_deterministic_and_planted():
    spec = dataset_spec_from_dict({"name": "s", "source": "synthetic", "split": SPLIT,
                                   "synthetic": {"n_series": 1, "n_days": 15}})
    a = synthetic.generate_series(0, spec.synthetic)
    b = synthetic.generate_series(0, spec.synthetic)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 15 * 288
    assert (a[["open", "high", "low", "close"]] > 0).all().all()
    assert (a["high"] >= a[["open", "close"]].max(axis=1) - 1e-15).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1) + 1e-15).all()
    drift = a["plant_drift"].to_numpy()
    assert (drift != 0).any()
    # drift only starts after a trigger bar inside the NY AM window (07:00-10:00 ET)
    first = np.flatnonzero(drift != 0)[0]
    trig = pd.Timestamp(a["timestamp"].iloc[first - 1]).tz_convert("America/New_York")
    assert 7 <= trig.hour < 10
    off = dataset_spec_from_dict({"name": "s", "source": "synthetic", "split": SPLIT,
                                  "synthetic": {"n_series": 1, "n_days": 5, "plant": {"enabled": False}}})
    assert (synthetic.generate_series(0, off.synthetic)["plant_drift"] == 0).all()
