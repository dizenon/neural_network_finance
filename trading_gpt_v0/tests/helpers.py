"""Hand-built candle sequences on the FX calendar."""

import numpy as np
import pandas as pd

from trading_gpt_v0.cleaning import prepare_bars
from trading_gpt_v0.config import dataset_spec_from_dict

SPLIT = {"train_end": "2024-01-15", "val_end": "2024-01-19"}


def csv_spec(**kw):
    d = {"name": "h", "source": "csv", "csv_dir": "x", "split": SPLIT}
    d.update(kw)
    return dataset_spec_from_dict(d)


def make_bars(rows, start="2024-01-08 10:00", spec=None):
    """rows: list of (open, high, low, close); consecutive 5m bars from `start` (New York time)."""
    t0 = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
    idx = pd.date_range(t0, periods=len(rows), freq="5min")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.insert(0, "ts", idx)
    spec = spec or csv_spec()
    return prepare_bars(df, spec, live=True), spec


def flat_rows(n, price=1.1, wiggle=0.0002, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    p = price
    for _ in range(n):
        q = p + rng.normal(0, wiggle)
        out.append((p, max(p, q) + wiggle / 2, min(p, q) - wiggle / 2, q))
        p = q
    return out
