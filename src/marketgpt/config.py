"""Configuration dataclasses, strict YAML loading and preset/default resolution (design §5.2–5.4)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    ASSET_CLASSES,
    CALENDARS,
    CONFIG_DIR,
    INTERVALS,
    SOURCES,
    MarketGPTError,
)

# --------------------------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------------------------


@dataclass
class SplitSpec:
    train_end: str
    val_end: str
    holdout_mod: int = 10


@dataclass
class DatasetSpec:
    name: str
    source: str
    interval: str
    split: SplitSpec
    calendar: str | None = None
    universe: str | None = None
    csv_dir: str | None = None
    default_asset_class: str = "other"
    start: str = "1990-01-01"
    end: str | None = None
    min_bars: int = 600
    max_na_volume_frac: float = 0.2
    synthetic: dict | None = None


@dataclass
class ModelArch:
    context_len: int
    n_layer: int
    n_head: int
    d_model: int
    d_ff: int
    dropout: float
    rope_base: float = 10000.0


@dataclass
class TrainSpec:
    batch_size: int
    max_steps: int
    lr: float
    warmup_steps: int
    eval_every: int
    eval_windows: int
    patience: int
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "auto"
    compile: bool = False


@dataclass
class EvalSpec:
    horizon: int
    origin_stride: int
    report_horizons: list
    n_paths: int = 100
    max_origins: int = 2000
    interval_levels: list = field(default_factory=lambda: [0.5, 0.8, 0.9])
    temperature: float = 1.0
    seed: int = 1234
    gen_batch_rows: int = 1024


@dataclass
class DatasetRef:
    name: str
    weight: float


@dataclass
class ModelSpec:
    name: str
    datasets: list  # list[DatasetRef]
    architecture: str
    overrides: dict = field(default_factory=dict)
    init_from: str | None = None
    training: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Presets and defaults (§5.4)
# --------------------------------------------------------------------------------------------

PRESETS: dict[str, dict] = {
    "tiny": dict(context_len=128, n_layer=2, n_head=2, d_model=64, d_ff=256, dropout=0.0),
    "small": dict(context_len=256, n_layer=4, n_head=4, d_model=128, d_ff=512, dropout=0.1),
    "base": dict(context_len=512, n_layer=8, n_head=8, d_model=384, d_ff=1536, dropout=0.1),
    "large": dict(context_len=1024, n_layer=12, n_head=12, d_model=768, d_ff=3072, dropout=0.1),
}

TRAIN_DEFAULTS: dict[str, dict] = {
    "tiny": dict(batch_size=32, max_steps=800, lr=3e-3, warmup_steps=50, eval_every=100,
                 eval_windows=256, patience=5),
    "small": dict(batch_size=64, max_steps=4000, lr=1e-3, warmup_steps=200, eval_every=100,
                  eval_windows=512, patience=10),
    "base": dict(batch_size=64, max_steps=20000, lr=6e-4, warmup_steps=500, eval_every=250,
                 eval_windows=1024, patience=12),
    "large": dict(batch_size=128, max_steps=50000, lr=3e-4, warmup_steps=1000, eval_every=500,
                  eval_windows=2048, patience=12),
}

_EVAL_DEFAULT = dict(horizon=20, origin_stride=20, report_horizons=[1, 5, 20])
EVAL_DEFAULTS: dict[str, dict] = {
    "1h": dict(horizon=24, origin_stride=24, report_horizons=[1, 6, 24]),
}


def eval_defaults_for(interval: str) -> dict:
    return dict(EVAL_DEFAULTS.get(interval, _EVAL_DEFAULT))


# --------------------------------------------------------------------------------------------
# Strict construction helpers
# --------------------------------------------------------------------------------------------


def _norm(value: Any) -> Any:
    """YAML may parse unquoted dates as date objects: normalise them to ISO strings."""
    if isinstance(value, (dt.date, dt.datetime)):
        return value.strftime("%Y-%m-%d")
    return value


def _check_keys(d: dict, cls, where: str) -> None:
    allowed = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(d) - allowed)
    if unknown:
        raise MarketGPTError(f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}")


def _build(cls, d: dict, where: str):
    if not isinstance(d, dict):
        raise MarketGPTError(f"{where}: expected a mapping, got {type(d).__name__}")
    _check_keys(d, cls, where)
    required = [
        f.name
        for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    ]
    missing = [k for k in required if k not in d]
    if missing:
        raise MarketGPTError(f"{where}: missing required keys {missing}")
    return cls(**{k: _norm(v) for k, v in d.items()})


def _parse_date(s: str, where: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(s))
    except ValueError as e:
        raise MarketGPTError(f"{where}: invalid date {s!r}") from e


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise MarketGPTError(f"config file not found: {path}")
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise MarketGPTError(f"{path}: top level must be a mapping")
    return data


# --------------------------------------------------------------------------------------------
# Dataset specs
# --------------------------------------------------------------------------------------------


def dataset_spec_from_dict(d: dict, where: str = "dataset spec") -> DatasetSpec:
    d = dict(d)
    if "split" not in d:
        raise MarketGPTError(f"{where}: missing required keys ['split']")
    d["split"] = _build(SplitSpec, d["split"], f"{where}.split")
    spec: DatasetSpec = _build(DatasetSpec, d, where)
    if not re.fullmatch(r"[a-z0-9_]+", spec.name):
        raise MarketGPTError(f"{where}: name must match [a-z0-9_]+")
    if spec.source not in SOURCES:
        raise MarketGPTError(f"{where}: source must be one of {SOURCES}")
    if spec.interval not in INTERVALS:
        raise MarketGPTError(f"{where}: interval must be one of {INTERVALS}")
    if spec.source == "yahoo" and spec.interval == "4h":
        raise MarketGPTError(f"{where}: Yahoo does not support the 4h interval")
    if spec.calendar is None:
        spec.calendar = "weekdays" if spec.source in ("yahoo", "csv") else "24x7"
    if spec.calendar not in CALENDARS:
        raise MarketGPTError(f"{where}: calendar must be one of {CALENDARS}")
    if spec.source in ("yahoo", "binance") and not spec.universe:
        raise MarketGPTError(f"{where}: 'universe' is required for source {spec.source}")
    if spec.source == "csv" and not spec.csv_dir:
        raise MarketGPTError(f"{where}: 'csv_dir' is required for source csv")
    if spec.default_asset_class not in ASSET_CLASSES:
        raise MarketGPTError(f"{where}: default_asset_class must be one of {ASSET_CLASSES}")
    tr = _parse_date(spec.split.train_end, f"{where}.split.train_end")
    va = _parse_date(spec.split.val_end, f"{where}.split.val_end")
    if va <= tr:
        raise MarketGPTError(f"{where}: split.val_end must be after split.train_end")
    _parse_date(spec.start, f"{where}.start")
    if spec.end is not None:
        _parse_date(spec.end, f"{where}.end")
    if spec.source == "synthetic":
        syn = {"n_series": 24, "n_bars": 6000, "seed": 0}
        syn.update(spec.synthetic or {})
        spec.synthetic = syn
    return spec


def load_dataset_spec(name: str, config_dir: str = CONFIG_DIR) -> DatasetSpec:
    path = Path(config_dir) / "datasets" / f"{name}.yaml"
    d = _read_yaml(path)
    if d.get("name") != name:
        raise MarketGPTError(f"{path}: 'name' must equal the file stem {name!r}")
    return dataset_spec_from_dict(d, str(path))


# --------------------------------------------------------------------------------------------
# Model specs
# --------------------------------------------------------------------------------------------


def model_spec_from_dict(d: dict, where: str = "model spec") -> ModelSpec:
    d = dict(d)
    refs = d.get("datasets")
    if not refs or not isinstance(refs, list):
        raise MarketGPTError(f"{where}: 'datasets' must be a non-empty list")
    d["datasets"] = [_build(DatasetRef, r, f"{where}.datasets[{i}]") for i, r in enumerate(refs)]
    spec: ModelSpec = _build(ModelSpec, d, where)
    if not re.fullmatch(r"[a-z0-9_-]+", spec.name):
        raise MarketGPTError(f"{where}: name must match [a-z0-9_-]+")
    if spec.architecture not in PRESETS:
        raise MarketGPTError(f"{where}: architecture must be one of {list(PRESETS)}")
    for r in spec.datasets:
        if not float(r.weight) > 0:
            raise MarketGPTError(f"{where}: dataset weights must be > 0")
    total = sum(float(r.weight) for r in spec.datasets)
    for r in spec.datasets:
        r.weight = float(r.weight) / total
    spec.overrides = spec.overrides or {}
    spec.training = spec.training or {}
    spec.evaluation = spec.evaluation or {}
    _check_keys(spec.overrides, ModelArch, f"{where}.overrides")
    _check_keys(spec.training, TrainSpec, f"{where}.training")
    _check_keys(spec.evaluation, EvalSpec, f"{where}.evaluation")
    return spec


def load_model_spec(name: str, config_dir: str = CONFIG_DIR) -> ModelSpec:
    path = Path(config_dir) / "models" / f"{name}.yaml"
    d = _read_yaml(path)
    if d.get("name") != name:
        raise MarketGPTError(f"{path}: 'name' must equal the file stem {name!r}")
    return model_spec_from_dict(d, str(path))


def model_spec_to_dict(spec: ModelSpec) -> dict:
    return asdict(spec)


def resolve_arch(spec: ModelSpec) -> ModelArch:
    d = dict(PRESETS[spec.architecture])
    d.update(spec.overrides)
    arch = ModelArch(**d)
    if arch.d_model % arch.n_head != 0 or (arch.d_model // arch.n_head) % 2 != 0:
        raise MarketGPTError("d_model must be divisible by n_head and head size must be even")
    return arch


def resolve_train(spec: ModelSpec) -> TrainSpec:
    d = dict(TRAIN_DEFAULTS[spec.architecture])
    d.update(spec.training)
    return TrainSpec(**d)


def resolve_eval(spec: ModelSpec, interval: str, context_len: int) -> EvalSpec:
    d = eval_defaults_for(interval)
    d.update(spec.evaluation)
    ev = EvalSpec(**d)
    if any(h > ev.horizon for h in ev.report_horizons):
        raise MarketGPTError("every report horizon must be <= horizon")
    if ev.horizon > context_len - 64:
        raise MarketGPTError(f"horizon {ev.horizon} too long: must be <= context_len - 64 = "
                             f"{context_len - 64}")
    if ev.temperature <= 0:
        raise MarketGPTError("temperature must be > 0")
    return ev
