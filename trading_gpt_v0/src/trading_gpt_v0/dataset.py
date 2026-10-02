"""Processed datasets: build/load, splits, holdout, day sampler and model windows (design §8.4–8.5)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .cleaning import prepare_bars
from .config import DatasetSpec, dataset_spec_from_dict, load_dataset_spec
from .constants import ASSET_CLASSES, DATA_DIR, FEATURE_VERSION, TGPTError, scaled_detector
from .features import FEATURE_NAMES, FI, LEVEL_NAMES, build_features
from .sources.base import info_for, raw_dir
from .sources.csv_import import read_raw
from .timeutil import date_to_label, label_to_date

log = logging.getLogger(__name__)

DAY_DTYPE = np.dtype([("series", np.int16), ("label", np.int32), ("first", np.int64), ("n", np.int16),
                      ("n_grid", np.int16), ("usable", bool), ("split", np.int8), ("holdout", bool),
                      ("cand_hint", bool)])
BAR_ARRAYS = ["ts", "open", "high", "low", "close", "spread", "atr", "filled", "minute", "bar_in_day", "n_grid"]


def dataset_dir(name: str) -> Path:
    return Path(DATA_DIR) / "datasets" / name


def is_holdout(symbol: str, mod: int) -> bool:
    return mod > 0 and int(hashlib.sha256(symbol.encode()).hexdigest(), 16) % mod == 0


def split_of(label: int, spec: DatasetSpec) -> int:
    if label <= date_to_label(spec.split.train_end):
        return 0
    if label <= date_to_label(spec.split.val_end):
        return 1
    return 2


def series_arrays(bars, spec) -> dict:
    """Everything the env and model need for one series (also used live by signal/replay)."""
    feat = build_features(bars, spec)
    return dict(ts=bars.ts, open=bars.open, high=bars.high, low=bars.low, close=bars.close,
                spread=bars.spread, atr=feat["atr"], filled=bars.filled, minute=bars.minute,
                bar_in_day=bars.bar_in_day, n_grid=bars.n_grid, features=feat["features"],
                levels=feat["levels"], aux=feat["aux"])


def day_table(bars, arrays, spec, series_id: int, offset: int, holdout: bool) -> np.ndarray:
    d = bars.days
    out = np.zeros(len(d), dtype=DAY_DTYPE)
    ce = arrays["features"][:, FI["chain_event_up"]] + arrays["features"][:, FI["chain_event_dn"]]
    for i, row in enumerate(d.itertuples()):
        first = int(row.first)
        out[i] = (series_id, int(row.label), offset + first, int(row.n), int(row.n_grid), bool(row.usable),
                  split_of(int(row.label), spec), holdout, bool(ce[first:first + int(row.n)].any()))
    return out


def build_dataset(name: str) -> Path:
    spec = load_dataset_spec(name)
    rdir = raw_dir(spec)
    files = sorted(p for p in rdir.glob("*.csv")) if rdir.exists() else []
    if not files:
        raise TGPTError(f"no raw files in {rdir}: run `tgpt data import --dataset {name}` first")
    parts, days, series = [], [], []
    offset = 0
    for path in files:
        symbol = path.stem
        try:
            bars = prepare_bars(read_raw(path), spec, live=False)
        except TGPTError as e:
            log.warning("%s skipped: %s", symbol, e)
            continue
        arrays = series_arrays(bars, spec)
        ac, pip, lot = info_for(spec, symbol)
        hold = is_holdout(symbol, spec.split.holdout_mod)
        sid = len(series)
        days.append(day_table(bars, arrays, spec, sid, offset, hold))
        series.append(dict(symbol=symbol, asset_class=ac, pip_size=pip, lot_size=lot, offset=offset,
                           length=len(bars), n_days=len(bars.days), holdout=hold))
        parts.append(arrays)
        offset += len(bars)
        log.info("%s: %d bars, %d days", symbol, len(bars), len(bars.days))
    if not series:
        raise TGPTError(f"dataset {name}: no usable series")
    all_days = np.concatenate(days)
    if not all_days["usable"].any():
        raise TGPTError(f"dataset {name}: zero usable days")
    if not (all_days["usable"] & (all_days["split"] == 0) & ~all_days["holdout"]).any():
        raise TGPTError(f"dataset {name}: zero usable training days (check split dates)")
    out = dataset_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    for key in BAR_ARRAYS + ["features", "levels", "aux"]:
        np.save(out / f"{key}.npy", np.concatenate([p[key] for p in parts]))
    np.save(out / "days.npy", all_days)
    meta = dict(name=name, spec=_spec_dict(spec), feature_version=FEATURE_VERSION,
                feature_names=FEATURE_NAMES, level_names=LEVEL_NAMES, detector=scaled_detector(spec.interval),
                built_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                version=__version__, series=series)
    with open(out / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    print(summary(load_dataset(name)))
    return out


def _spec_dict(spec: DatasetSpec) -> dict:
    d = asdict(spec)
    return d


class TGDataset:
    """A built dataset: meta, the day table and memory-mapped arrays."""

    def __init__(self, name: str):
        d = dataset_dir(name)
        if not (d / "meta.json").exists():
            raise TGPTError(f"dataset {name} is not built: run `tgpt data build --dataset {name}`")
        with open(d / "meta.json") as fh:
            self.meta = json.load(fh)
        if self.meta["feature_version"] != FEATURE_VERSION:
            raise TGPTError(f"dataset {name} was built with features {self.meta['feature_version']}; rebuild it")
        self.name = name
        self.spec = dataset_spec_from_dict(self.meta["spec"])
        self.days = np.load(d / "days.npy")
        self.series = self.meta["series"]
        self.a = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in BAR_ARRAYS + ["features", "levels", "aux"]}

    def asset_id(self, series_id: int) -> int:
        return ASSET_CLASSES.index(self.series[series_id]["asset_class"])

    def series_offset(self, series_id: int) -> int:
        return self.series[series_id]["offset"]

    def day_rows(self, splits, include_holdout: bool = False, usable: bool = True) -> np.ndarray:
        d = self.days
        m = np.isin(d["split"], list(splits))
        if usable:
            m &= d["usable"]
        if not include_holdout:
            m &= ~d["holdout"]
        return np.flatnonzero(m)


def load_dataset(name: str) -> TGDataset:
    return TGDataset(name)


def summary(ds: TGDataset) -> str:
    d = ds.days
    f = ds.a["features"]
    lines = [f"dataset {ds.name}: {len(ds.series)} series, {len(d)} days ({int(d['usable'].sum())} usable)"]
    for s, nm in enumerate(["train", "val", "test"]):
        m = d["usable"] & (d["split"] == s)
        if m.any():
            lines.append(f"  {nm}: {int(m.sum())} days, {label_to_date(d['label'][m].min())} to "
                         f"{label_to_date(d['label'][m].max())}")
    nd = max(len(d), 1)
    for key in ("sweep_up", "sweep_dn", "mss_up", "mss_dn", "fvg_up", "fvg_dn", "chain_event_up", "chain_event_dn"):
        lines.append(f"  {key}: {float(np.asarray(f[:, FI[key]]).sum()) / nd:.1f} per day")
    held = [s["symbol"] for s in ds.series if s["holdout"]]
    if held:
        lines.append(f"  held-out series: {held}")
    lines.append(f"  forward-filled (missing) bars: {100 * float(np.asarray(ds.a['filled']).mean()):.1f}%")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ sampling


class DaySampler:
    """Mixture over datasets by weight, then a uniform eligible day (design §8.5)."""

    def __init__(self, datasets, weights, rng, shape: str = "firm", splits=(0,)):
        self.datasets, self.rng = datasets, rng
        self.pools = []
        for ds in datasets:
            rows = ds.day_rows(splits)
            if shape == "firm":
                rows = rows[ds.days["cand_hint"][rows]]
            if len(rows) == 0:
                raise TGPTError(f"dataset {ds.name}: no firm candidates in training days" if shape == "firm"
                                else f"dataset {ds.name}: no training days")
            self.pools.append(rows)
        w = np.asarray(weights, dtype=float)
        self.weights = w / w.sum()

    def sample(self, k: int) -> list[tuple[int, int]]:
        d = self.rng.choice(len(self.datasets), size=k, p=self.weights)
        return [(int(i), int(self.rng.choice(self.pools[i]))) for i in d]


def val_subset(ds: TGDataset, k: int, splits=(1,)) -> np.ndarray:
    rows = ds.day_rows(splits)
    if len(rows) > k:
        rows = np.sort(np.random.default_rng(12345).choice(rows, size=k, replace=False))
    return rows


def make_windows(picks, datasets, prefix_bars: int) -> dict:
    """picks: [(ds_idx, day_row)] -> padded feature windows and per-day bookkeeping."""
    xs, metas = [], []
    for di, row in picks:
        ds = datasets[di]
        day = ds.days[row]
        first, n = int(day["first"]), int(day["n"])
        start = max(first - prefix_bars, ds.series_offset(int(day["series"])))
        xs.append(np.asarray(ds.a["features"][start:first + n], dtype=np.float32))
        metas.append((first - start, n, ds.asset_id(int(day["series"]))))
    T = max(len(x) for x in xs)
    B = len(xs)
    x = np.zeros((B, T, xs[0].shape[1]), dtype=np.float32)
    mask = np.zeros((B, T), dtype=bool)
    for i, xi in enumerate(xs):
        x[i, :len(xi)] = xi
        mask[i, :len(xi)] = True
    return dict(x=x, mask=mask, prefix=np.array([m[0] for m in metas]), n=np.array([m[1] for m in metas]),
                asset_id=np.array([m[2] for m in metas], dtype=np.int64))


def window_aux(picks, datasets, prefix_bars: int, T: int) -> np.ndarray:
    out = np.full((len(picks), T, 3), np.nan, dtype=np.float32)
    for i, (di, row) in enumerate(picks):
        ds = datasets[di]
        day = ds.days[row]
        first, n = int(day["first"]), int(day["n"])
        start = max(first - prefix_bars, ds.series_offset(int(day["series"])))
        a = np.asarray(ds.a["aux"][start:first + n])
        out[i, :len(a)] = a
    return out
