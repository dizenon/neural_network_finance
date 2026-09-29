import io
import zipfile

import numpy as np
import pandas as pd

from marketgpt.config import load_dataset_spec
from marketgpt.sources import binance, synthetic, yahoo
from marketgpt.sources.base import sanitize_symbol
from marketgpt.sources.csv_import import parse_user_csv


def test_sanitize_symbol():
    assert sanitize_symbol("^GSPC") == "_GSPC"
    assert sanitize_symbol("EURUSD=X") == "EURUSD_X"
    assert sanitize_symbol("BRK-B") == "BRK-B"


ROW_MS = "1609459200000,1.0,2.0,0.5,1.5,100.0,1609462799999,150.0,10,50,75,0"
ROW_US = "1735689600000000,3.0,4.0,2.5,3.5,200.0,1735693199999999,700.0,20,100,350,0"


def test_binance_ms_and_us_timestamps():
    df = binance.parse_kline_csv((ROW_MS + "\n" + ROW_US + "\n").encode())
    assert df["timestamp"].tolist() == ["2021-01-01T00:00:00Z", "2025-01-01T00:00:00Z"]
    assert df["close"].tolist() == [1.5, 3.5]
    assert df["volume"].tolist() == [100.0, 200.0]


def test_binance_header_skipped_and_zip():
    header = "open_time,open,high,low,close,volume,close_time,qv,n,tb,tq,ignore"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("X.csv", header + "\n" + ROW_MS + "\n")
    df = binance.parse_zip(buf.getvalue())
    assert len(df) == 1 and df["timestamp"][0] == "2021-01-01T00:00:00Z"


def test_binance_archive_urls():
    import datetime as dt

    urls = binance.archive_urls("BTCUSDT", "1h", dt.date(2017, 1, 1), None, today=dt.date(2017, 10, 3))
    assert urls[0].endswith("monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2017-08.zip")
    assert urls[1].endswith("BTCUSDT-1h-2017-09.zip")
    assert [u.rsplit("/", 1)[1] for u in urls[2:]] == ["BTCUSDT-1h-2017-10-01.zip", "BTCUSDT-1h-2017-10-02.zip"]


def test_csv_import_prefers_adj_close(tmp_path):
    p = tmp_path / "ABC.csv"
    p.write_text("Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-02,1,2,0.5,10,9,100\n"
                 "2020-01-03,1,2,0.5,11,10,200\n")
    df = parse_user_csv(p)
    assert df["close"].tolist() == [9, 10]
    assert df["timestamp"].tolist() == ["2020-01-02T00:00:00Z", "2020-01-03T00:00:00Z"]
    assert df["volume"].tolist() == [100, 200]


def test_yahoo_to_canonical_with_mocked_yfinance(monkeypatch):
    import yfinance as yf

    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"]).tz_localize("America/New_York")
    fixture = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.5, 2.5], "Low": [0.5, 1.5],
                            "Close": [1.2, 2.2], "Volume": [10, 20]}, index=idx)
    monkeypatch.setattr(yf.Ticker, "history", lambda self, **kw: fixture)
    df = yahoo.fetch_symbol("AAPL", "1d", "2020-01-01", None, sleep=lambda s: None)
    assert df["timestamp"].tolist() == ["2020-01-02T00:00:00Z", "2020-01-03T00:00:00Z"]
    assert df["close"].tolist() == [1.2, 2.2]
    assert df["volume"].tolist() == [10, 20]


def test_synthetic_deterministic(workdir):
    a = synthetic.generate_series(0, 500, 0, "2015-01-01")
    b = synthetic.generate_series(0, 500, 0, "2015-01-01")
    c = synthetic.generate_series(1, 500, 0, "2015-01-01")
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a["close"], c["close"])
    assert (a["close"] > 0).all() and (a["volume"] > 0).all()
    spec = load_dataset_spec("synth_small")
    report = synthetic.download(spec)
    assert len(report.ok) == 6
    assert (workdir / "data/raw/synthetic/synth_small/SYN000.csv").exists()
