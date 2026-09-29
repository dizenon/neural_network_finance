"""Processed datasets: building, loading, splits, samplers, evaluation windows, origins (§8)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .cleaning import clean_bars
from .config import DatasetSpec, load_dataset_spec
from .constants import ASSET_CLASSES, CONFIG_DIR, DATA_DIR, IGNORE, INTERVALS, MarketGPTError
from .sources import synthetic
from .sources.base import raw_dir, read_canonical, read_universe, sanitize_symbol
from .tokenizer import Tokenizer, TokenizerSpec

log = logging.getLogger(__name__)

ARRAY_NAMES = ["ret_tok", "vol_tok", "ts", "close", "sigma", "m", "z"]
SPLITS = ("train", "val", "test")
GROUPS = ("seen", "unseen")


def dataset_dir(name: str) -> Path:
    return Path(DATA_DIR) / "datasets" / name


def is_holdout(base_symbol: str, holdout_mod: int) -> bool:
    if holdout_mod <= 0:
        return False
    return int(hashlib.sha256(base_symbol.encode("utf-8")).hexdigest(), 16) % holdout_mod == 0


def cut_seconds(date_str: str) -> int:
    """Unix seconds of midnight UTC on the day after `date_str`."""
    d = dt.date.fromisoformat(date_str) + dt.timedelta(days=1)
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())


def _iso(sec: int) -> str:
    return dt.datetime.fromtimestamp(int(sec), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _symbol_list(spec: DatasetSpec) -> list[tuple[str, str]]:
    if spec.source == "synthetic":
        return [(s, spec.default_asset_class) for s in synthetic.symbols(spec.synthetic["n_series"])]
    if spec.source == "csv":
        known = dict(read_universe(spec.universe)) if spec.universe else {}
        files = sorted(raw_dir(spec).glob("*.csv"))
        return [(p.stem, known.get(p.stem, spec.default_asset_class)) for p in files]
    return read_universe(spec.universe)


# --------------------------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------------------------


def build_dataset(name: str, config_dir: str = CONFIG_DIR) -> Path:
    spec = load_dataset_spec(name, config_dir)
    tok = Tokenizer(TokenizerSpec())
    src_dir = raw_dir(spec)
    train_cut, val_cut = cut_seconds(spec.split.train_end), cut_seconds(spec.split.val_end)

    parts: dict[str, list[np.ndarray]] = {k: [] for k in ARRAY_NAMES}
    series: list[dict] = []
    offset = 0
    for symbol, asset_class in _symbol_list(spec):
        path = src_dir / f"{sanitize_symbol(symbol)}.csv"
        if not path.exists():
            log.warning("no raw data for %s (%s); skipping", symbol, path)
            continue
        segments = clean_bars(read_canonical(path), spec.interval, spec.min_bars, spec.max_na_volume_frac)
        holdout = is_holdout(symbol, spec.split.holdout_mod)
        for seg in segments:
            enc = tok.encode_series(seg.ts, seg.close, seg.volume, seg.has_volume)
            n = len(enc)
            if n == 0:
                continue
            parts["ret_tok"].append(enc.ret_tok)
            parts["vol_tok"].append(enc.vol_tok)
            parts["ts"].append(enc.ts)
            parts["close"].append(enc.close)
            parts["sigma"].append(enc.sigma)
            parts["m"].append(enc.m)
            parts["z"].append(enc.z.astype(np.float32))
            series.append({
                "symbol": symbol + seg.suffix,
                "base_symbol": symbol,
                "asset_class": asset_class,
                "interval": spec.interval,
                "has_volume": bool(seg.has_volume),
                "offset": offset,
                "length": n,
                "train_end": int(np.searchsorted(enc.ts, train_cut, side="left")),
                "val_end": int(np.searchsorted(enc.ts, val_cut, side="left")),
                "holdout": holdout,
                "first_ts": _iso(enc.ts[0]),
                "last_ts": _iso(enc.ts[-1]),
            })
            offset += n
    if not series:
        raise MarketGPTError(f"dataset {name}: no usable series (did you run `data download`?)")
    if all(s["holdout"] for s in series):
        raise MarketGPTError(f"dataset {name}: every symbol is held out; change split.holdout_mod")

    out = dataset_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    dtypes = {"ret_tok": np.uint8, "vol_tok": np.uint8, "ts": np.int64, "close": np.float64,
              "sigma": np.float64, "m": np.float64, "z": np.float32}
    for k, a in arrays.items():
        np.save(out / f"{k}.npy", a.astype(dtypes[k]))
    meta = {
        "name": name,
        "spec": _spec_dict(spec),
        "tokenizer": tok.spec.to_dict(),
        "built_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "marketgpt_version": __version__,
        "unigram": compute_unigram(arrays["ret_tok"], arrays["vol_tok"], series, tok.spec),
        "series": series,
    }
    with open(out / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    ds = TokenDataset(meta, arrays)
    log.info("\n%s", ds.summary())
    return out


def _spec_dict(spec: DatasetSpec) -> dict:
    from dataclasses import asdict

    return asdict(spec)


def compute_unigram(ret_tok, vol_tok, series, spec: TokenizerSpec) -> dict:
    rc = np.ones(spec.n_ret)
    vc = np.ones(spec.Q)
    for s in series:
        if s["holdout"]:
            continue
        lo, hi = s["offset"], s["offset"] + s["train_end"]
        rc += np.bincount(ret_tok[lo:hi], minlength=spec.n_ret)[: spec.n_ret]
        v = vol_tok[lo:hi]
        vc += np.bincount(v[v < spec.Q], minlength=spec.Q)[: spec.Q]
    return {"ret": (rc / rc.sum()).tolist(), "vol": (vc / vc.sum()).tolist()}


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


class TokenDataset:
    """A processed dataset: metadata + (memory-mapped) arrays."""

    def __init__(self, meta: dict, arrays: dict):
        self.meta = meta
        self.arrays = arrays
        self.series = meta["series"]
        self.name = meta["name"]

    @property
    def tokenizer_spec(self) -> dict:
        return self.meta["tokenizer"]

    @property
    def unigram(self) -> dict:
        return self.meta["unigram"]

    @property
    def interval(self) -> str:
        return self.meta["spec"]["interval"]

    def split_range(self, s: dict, split: str) -> tuple[int, int]:
        if split == "train":
            return 0, s["train_end"]
        if split == "val":
            return s["train_end"], s["val_end"]
        if split == "test":
            return s["val_end"], s["length"]
        if split == "all":
            return 0, s["length"]
        raise MarketGPTError(f"unknown split {split!r}")

    def group_indices(self, group: str) -> list[int]:
        want = group == "unseen"
        return [i for i, s in enumerate(self.series) if s["holdout"] == want]

    def ids(self, s: dict) -> tuple[int, int]:
        return INTERVALS.index(s["interval"]), ASSET_CLASSES.index(s["asset_class"])

    def summary(self) -> str:
        lines = [f"dataset {self.name}: {len(self.series)} series"]
        for split in SPLITS:
            n = sum(max(0, hi - lo) for s in self.series for lo, hi in [self.split_range(s, split)])
            lines.append(f"  {split:5s} tokens: {n:,}")
        held = sorted({s["base_symbol"] for s in self.series if s["holdout"]})
        lines.append(f"  held-out symbols ({len(held)}): {', '.join(held)}")
        nv = sum(1 for s in self.series if s["has_volume"])
        lines.append(f"  series with volume: {nv}/{len(self.series)}")
        return "\n".join(lines)


def load_dataset(name: str) -> TokenDataset:
    d = dataset_dir(name)
    if not (d / "meta.json").exists():
        raise MarketGPTError(f"dataset {name} is not built (run `marketgpt data build --dataset {name}`)")
    with open(d / "meta.json") as fh:
        meta = json.load(fh)
    arrays = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ARRAY_NAMES}
    return TokenDataset(meta, arrays)


# --------------------------------------------------------------------------------------------
# Training sampler (§8.3)
# --------------------------------------------------------------------------------------------


class TrainSampler:
    """Uniform over every valid (L+1)-token window; mixture over datasets by weight."""

    def __init__(self, datasets: list[TokenDataset], weights: list[float], context_len: int,
                 rng: np.random.Generator, mode: str = "train"):
        self.datasets = datasets
        self.weights = np.asarray(weights, dtype=np.float64) / np.sum(weights)
        self.L = context_len
        self.rng = rng
        self.mode = mode
        self.tables = []
        for ds in datasets:
            rows = []
            for s in ds.series:
                if mode == "train" and s["holdout"]:
                    continue
                n = s["train_end"] if mode == "train" else s["length"]
                if n >= self.L + 1:
                    rows.append((s, n - self.L))
            if not rows:
                raise MarketGPTError(
                    f"dataset {ds.name}: no series with at least {self.L + 1} "
                    f"{'training ' if mode == 'train' else ''}tokens (context_len={self.L})")
            counts = np.array([c for _, c in rows], dtype=np.int64)
            offsets = np.array([s["offset"] for s, _ in rows], dtype=np.int64)
            ids = np.array([ds.ids(s) for s, _ in rows], dtype=np.int64)
            self.tables.append({"counts": counts, "cum": np.cumsum(counts), "offsets": offsets,
                                "ids": ids})

    def n_tokens(self) -> int:
        """Tokens covered by eligible series (train_end or length)."""
        return int(sum((t["counts"] + self.L).sum() for t in self.tables))

    def sample(self, batch_size: int) -> dict:
        L = self.L
        choice = self.rng.choice(len(self.datasets), size=batch_size, p=self.weights)
        ret = np.empty((batch_size, L + 1), dtype=np.int64)
        vol = np.empty((batch_size, L + 1), dtype=np.int64)
        iv = np.empty(batch_size, dtype=np.int64)
        ac = np.empty(batch_size, dtype=np.int64)
        starts = np.empty(batch_size, dtype=np.int64)
        ar = np.arange(L + 1)
        for d, (ds, tab) in enumerate(zip(self.datasets, self.tables)):
            rows = np.where(choice == d)[0]
            if len(rows) == 0:
                continue
            g = self.rng.integers(0, tab["cum"][-1], size=len(rows))
            i = np.searchsorted(tab["cum"], g, side="right")
            s = g - (tab["cum"][i] - tab["counts"][i])
            start = tab["offsets"][i] + s
            starts[rows] = start
            idx = start[:, None] + ar[None, :]
            ret[rows] = np.asarray(ds.arrays["ret_tok"])[idx]
            vol[rows] = np.asarray(ds.arrays["vol_tok"])[idx]
            iv[rows] = tab["ids"][i, 0]
            ac[rows] = tab["ids"][i, 1]
        na = TokenizerSpec().Q
        vol_tgt = vol[:, 1:].copy()
        vol_tgt[vol_tgt == na] = IGNORE
        return {"ret_in": ret[:, :L], "vol_in": vol[:, :L], "ret_tgt": ret[:, 1:],
                "vol_tgt": vol_tgt, "interval_id": iv, "asset_id": ac,
                "dataset": choice, "start": starts}


# --------------------------------------------------------------------------------------------
# Evaluation windows (§8.4)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    series: int
    a: int  # first token (input)
    e: int  # last token (last target)
    score_from: int  # first scored target


def eval_windows(ds: TokenDataset, split: str, group: str, context_len: int,
                 stride: int | None = None) -> list[Window]:
    L = context_len
    stride = stride or L // 2
    out = []
    for si in ds.group_indices(group):
        s = ds.series[si]
        lo, hi = ds.split_range(s, split)
        j0, j1 = max(1, lo), hi - 1
        e = j1
        while e >= j0:
            out.append(Window(si, max(0, e - L), e, max(j0, e - stride + 1)))
            e -= stride
    return out


def collate_windows(ds: TokenDataset, windows: list[Window]) -> dict:
    """Right-pad windows; targets outside [score_from, e] are IGNORE."""
    spec = TokenizerSpec()
    T = max(w.e - w.a for w in windows)
    B = len(windows)
    ret_in = np.zeros((B, T), dtype=np.int64)
    vol_in = np.full((B, T), spec.Q, dtype=np.int64)
    ret_tgt = np.full((B, T), IGNORE, dtype=np.int64)
    vol_tgt = np.full((B, T), IGNORE, dtype=np.int64)
    tgt_ts = np.zeros((B, T), dtype=np.int64)
    iv = np.empty(B, dtype=np.int64)
    ac = np.empty(B, dtype=np.int64)
    R, V, TS = ds.arrays["ret_tok"], ds.arrays["vol_tok"], ds.arrays["ts"]
    for b, w in enumerate(windows):
        s = ds.series[w.series]
        off = s["offset"]
        n = w.e - w.a
        ret_in[b, :n] = R[off + w.a: off + w.e]
        vol_in[b, :n] = V[off + w.a: off + w.e]
        k0 = w.score_from - w.a - 1  # position predicting target score_from
        rt = np.asarray(R[off + w.score_from: off + w.e + 1], dtype=np.int64)
        vt = np.asarray(V[off + w.score_from: off + w.e + 1], dtype=np.int64)
        ret_tgt[b, k0:n] = rt
        vt = vt.copy()
        vt[vt == spec.Q] = IGNORE
        vol_tgt[b, k0:n] = vt
        tgt_ts[b, k0:n] = TS[off + w.score_from: off + w.e + 1]
        iv[b], ac[b] = ds.ids(s)
    return {"ret_in": ret_in, "vol_in": vol_in, "ret_tgt": ret_tgt, "vol_tgt": vol_tgt,
            "interval_id": iv, "asset_id": ac, "tgt_ts": tgt_ts}


def quick_val_windows(ds: TokenDataset, context_len: int, n_windows: int) -> list[Window]:
    wins = eval_windows(ds, "val", "seen", context_len)
    if len(wins) > n_windows:
        rng = np.random.default_rng(12345)
        idx = sorted(rng.choice(len(wins), n_windows, replace=False))
        wins = [wins[i] for i in idx]
    return wins


# --------------------------------------------------------------------------------------------
# Forecast origins (§8.5)
# --------------------------------------------------------------------------------------------


def select_origins(ds: TokenDataset, split: str, group: str, horizon: int, stride: int,
                   max_origins: int, seed: int) -> list[tuple[int, int]]:
    out = []
    for si in ds.group_indices(group):
        lo, hi = ds.split_range(ds.series[si], split)
        o = hi - 1 - horizon
        o_min = max(lo - 1, 63)
        while o >= o_min:
            out.append((si, o))
            o -= stride
    if len(out) > max_origins:
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(out), max_origins, replace=False))
        out = [out[i] for i in idx]
    return out


def origin_context(ds: TokenDataset, si: int, o: int, context_len: int, horizon: int) -> dict:
    """Context tokens and start state for origin o, plus the realized future closes."""
    s = ds.series[si]
    off = s["offset"]
    t_ctx = min(o + 1, context_len - horizon)
    a = off + o - t_ctx + 1
    iv, ac = ds.ids(s)
    m = float(ds.arrays["m"][off + o])
    return {
        "ret": np.asarray(ds.arrays["ret_tok"][a: off + o + 1], dtype=np.int64),
        "vol": np.asarray(ds.arrays["vol_tok"][a: off + o + 1], dtype=np.int64),
        "interval_id": iv,
        "asset_id": ac,
        "price": float(ds.arrays["close"][off + o]),
        "sigma": float(ds.arrays["sigma"][off + o]),
        "m": m,
        "vol_active": bool(s["has_volume"] and np.isfinite(m)),
        "future": np.asarray(ds.arrays["close"][off + o + 1: off + o + 1 + horizon], dtype=np.float64),
    }
