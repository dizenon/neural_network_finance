# Adapted from marketgpt/config.py (strict YAML loading pattern).
"""Configuration dataclasses, strict YAML loading and preset/default resolution (design §5)."""

from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import (
    ASSET_CLASSES,
    BIAS_RULES,
    CONFIG_DIR,
    CSV_FORMATS,
    DEFAULT_POOL_SESSIONS,
    DEFAULT_WINDOWS,
    DO_NOTHING,
    INTERVAL_MINUTES,
    MANAGEMENTS,
    POOL_SESSION_NAMES,
    RAW_INTERVAL_MINUTES,
    SHAPES,
    SOURCES,
    WINDOW_NAMES,
    TGPTError,
)

# --------------------------------------------------------------------------------------------- defaults

CALENDAR_DEFAULT = dict(session_tz="America/New_York", day_start="17:00", day_end="17:00",
                        trading_weekdays=[0, 1, 2, 3, 4])
COSTS_DEFAULT = dict(spread_pips=0.0, spread_from_data=False, slippage_pips=0.0, commission_rate=0.0,
                     commission_per_lot=0.0, commission_currency="USD", commission_fx={})
COST_NUMBERS = ("spread_pips", "slippage_pips", "commission_rate", "commission_per_lot")
SYNTHETIC_DEFAULT = dict(n_series=4, n_days=520, start="2021-01-04", seed=0, sigma_base=0.0004,
                         price0=1.10)
PLANT_DEFAULT = dict(enabled=True, strength=0.3, pool="london", window=["07:00", "10:00"], horizon=36)

TRADING_DEFAULTS = dict(
    size_menu=[0.25, 0.5, 1.0, 2.0],
    caution=10.0,
    daily_loss_limit=3.0,
    max_trades_per_day=4,
    max_leverage=30.0,
    risk_budget_mult=1.5,
    emergency_stop_atr=3.0,
    order_ttl_bars=6,
    no_entry_last_bars=6,
    stop_buffer_atr=0.1,
    min_stop_atr=0.1,
    firm_windows=list(WINDOW_NAMES),
    firm_bias_rules=list(BIAS_RULES),
    max_drawdown_stop=20.0,
    capital=10000.0,
)

PRESETS: dict[str, dict] = {
    "tiny": dict(d_model=64, n_layer=2, n_head=2, d_ff=256, d_head=128, dropout=0.0),
    "small": dict(d_model=128, n_layer=4, n_head=4, d_ff=512, d_head=256, dropout=0.1),
    "base": dict(d_model=256, n_layer=6, n_head=8, d_ff=1024, d_head=512, dropout=0.1),
}

TRAIN_COMMON = dict(clip=0.2, gamma=1.0, gae_lambda=0.95, value_coef=0.5, entropy_start=0.01,
                    entropy_end=0.001, aux_coef=0.1, bc_entry_weight=20.0, target_kl=0.02, grad_clip=0.5,
                    weight_decay=0.01, beta1=0.9, beta2=0.999, min_lr_ratio=0.1, ppo_epochs=4, seed=0,
                    device="auto", do_nothing="free", do_nothing_punishment=0.05, do_nothing_fade=True)
TRAIN_DEFAULTS: dict[str, dict] = {
    "tiny": dict(days_per_iter=32, iters=300, lr=1e-3, warmup_iters=10, eval_every=25, patience=6,
                 pretrain_steps=200, bc_steps=200, bc_days=200, val_days=200, minibatches=4),
    "small": dict(days_per_iter=64, iters=3000, lr=3e-4, warmup_iters=50, eval_every=50, patience=10,
                  pretrain_steps=2000, bc_steps=1000, bc_days=500, val_days=500, minibatches=4),
    "base": dict(days_per_iter=128, iters=10000, lr=2e-4, warmup_iters=100, eval_every=100, patience=12,
                 pretrain_steps=5000, bc_steps=2000, bc_days=1000, val_days=1000, minibatches=8),
}

# --------------------------------------------------------------------------------------------- dataclasses


@dataclass
class SplitSpec:
    train_end: str
    val_end: str
    holdout_mod: int = 0


@dataclass
class DatasetSpec:
    name: str
    source: str
    split: SplitSpec
    interval: str = "5m"
    raw_interval: str | None = None
    universe: str | None = None
    csv_dir: str | None = None
    csv_format: str = "generic"
    symbol_regex: str | None = None
    data_tz: str | None = None
    spread_scale: float = 1.0
    default_asset_class: str = "fx"
    default_pip_size: float = 0.0001
    default_lot_size: float = 100000.0
    calendar: dict = field(default_factory=lambda: dict(CALENDAR_DEFAULT))
    windows: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_WINDOWS))
    pool_sessions: dict = field(default_factory=lambda: copy.deepcopy(DEFAULT_POOL_SESSIONS))
    start: str = "2000-01-01"
    end: str | None = None
    max_missing_frac: float = 0.2
    costs: dict = field(default_factory=lambda: copy.deepcopy(COSTS_DEFAULT))
    synthetic: dict | None = None

    @property
    def interval_min(self) -> int:
        return INTERVAL_MINUTES[self.interval]


@dataclass
class ArchSpec:
    d_model: int
    n_layer: int
    n_head: int
    d_ff: int
    d_head: int
    dropout: float
    prefix_bars: int = 96
    max_day_bars: int = 300
    rope_base: float = 10000.0

    @property
    def context_len(self) -> int:
        return self.prefix_bars + self.max_day_bars


@dataclass
class TrainSpec:
    days_per_iter: int
    iters: int
    lr: float
    warmup_iters: int
    eval_every: int
    patience: int
    pretrain_steps: int
    bc_steps: int
    bc_days: int
    val_days: int
    minibatches: int
    clip: float = 0.2
    gamma: float = 1.0
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    aux_coef: float = 0.1
    bc_entry_weight: float = 20.0
    target_kl: float = 0.02
    grad_clip: float = 0.5
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    min_lr_ratio: float = 0.1
    ppo_epochs: int = 4
    seed: int = 0
    device: str = "auto"
    do_nothing: str = "free"  # "free" or "punished": is a day without a trade punished? (DESIGN_do_nothing §2)
    do_nothing_punishment: float = 0.05  # % of K per idle day, used when do_nothing is "punished"
    do_nothing_fade: bool = True  # True: the punishment shrinks to 0 by the halfway point of PPO; False: it stays


@dataclass
class TradingSpec:
    size_menu: list
    caution: float
    daily_loss_limit: float
    max_trades_per_day: int
    max_leverage: float
    risk_budget_mult: float
    emergency_stop_atr: float
    order_ttl_bars: int
    no_entry_last_bars: int
    stop_buffer_atr: float
    min_stop_atr: float
    firm_windows: list
    firm_bias_rules: list
    max_drawdown_stop: float
    capital: float


@dataclass
class DatasetRef:
    name: str
    weight: float


@dataclass
class ModelSpec:
    name: str
    datasets: list
    architecture: str
    overrides: dict = field(default_factory=dict)
    shape: str = "firm"
    management: str = "bracket"
    trading: dict = field(default_factory=dict)
    costs: dict | None = None
    training: dict = field(default_factory=dict)
    init_from: str | None = None


# --------------------------------------------------------------------------------------------- strict helpers


def _norm(value: Any) -> Any:
    """YAML may parse unquoted dates as date objects: normalise them to ISO strings."""
    if isinstance(value, (dt.date, dt.datetime)):
        return value.strftime("%Y-%m-%d")
    return value


def _check_keys(d: dict, allowed, where: str) -> None:
    unknown = sorted(set(d) - set(allowed))
    if unknown:
        raise TGPTError(f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}")


def _build(cls, d: dict, where: str):
    if not isinstance(d, dict):
        raise TGPTError(f"{where}: expected a mapping, got {type(d).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    _check_keys(d, fields, where)
    required = [n for n, f in fields.items()
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    missing = [n for n in required if n not in d]
    if missing:
        raise TGPTError(f"{where}: missing required keys {missing}")
    return cls(**{k: _norm(v) for k, v in d.items()})


def _merge(defaults: dict, given: dict | None, where: str) -> dict:
    given = given or {}
    if not isinstance(given, dict):
        raise TGPTError(f"{where}: expected a mapping")
    _check_keys(given, defaults, where)
    out = copy.deepcopy(defaults)
    out.update({k: _norm(v) for k, v in given.items()})
    return out


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_costs(c: dict, where: str) -> dict:
    """Validate a merged costs dict in place (DESIGN_lot_commission §2) and return it."""
    for k in COST_NUMBERS:
        if not _number(c[k]) or c[k] < 0:
            raise TGPTError(f"{where}: {k} must be a number >= 0")
        c[k] = float(c[k])
    if not isinstance(c["spread_from_data"], bool):
        raise TGPTError(f"{where}: spread_from_data must be true or false")
    ccy = c["commission_currency"]
    if not isinstance(ccy, str) or not re.fullmatch(r"[A-Z]{3}", ccy):
        raise TGPTError(f"{where}: commission_currency must be a 3-letter code such as USD")
    fx = c["commission_fx"]
    if not isinstance(fx, dict):
        raise TGPTError(f"{where}: commission_fx must be a mapping such as {{JPY: 150}}")
    for k, v in fx.items():
        if not (isinstance(k, str) and re.fullmatch(r"[A-Z]{3}", k)) or not _number(v) or v <= 0:
            raise TGPTError(f"{where}: commission_fx entries look like JPY: 150 (units of that currency per 1 "
                            f"{ccy}); got {k!r}: {v!r}")
    c["commission_fx"] = {k: float(v) for k, v in fx.items()}
    return c


def _check_do_nothing(d: dict, where: str) -> None:
    """Validate the do-nothing settings of a resolved training dict in place (DESIGN_do_nothing §2)."""
    if d["do_nothing"] not in DO_NOTHING:
        raise TGPTError(f"{where}: do_nothing must be one of {DO_NOTHING}")
    p = d["do_nothing_punishment"]
    if not _number(p) or not 0 < p <= 1:
        raise TGPTError(f"{where}: do_nothing_punishment must be a number above 0 and at most 1 (% of capital per "
                        "idle day); to switch the punishment off, use do_nothing: free")
    d["do_nothing_punishment"] = float(p)
    if not isinstance(d["do_nothing_fade"], bool):
        raise TGPTError(f"{where}: do_nothing_fade must be true or false")


def parse_hhmm(s: str) -> int:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(s))
    if not m:
        raise TGPTError(f"bad time {s!r}: expected HH:MM")
    h, mi = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 24 and 0 <= mi < 60) or (h == 24 and mi != 0):
        raise TGPTError(f"bad time {s!r}")
    return h * 60 + mi


def _check_name(name: str, pattern: str, stem: str | None, where: str) -> None:
    if not re.fullmatch(pattern, str(name)):
        raise TGPTError(f"{where}: name {name!r} must match {pattern}")
    if stem is not None and name != stem:
        raise TGPTError(f"{where}: name {name!r} must equal the file name {stem!r}")


# --------------------------------------------------------------------------------------------- datasets


def dataset_spec_from_dict(d: dict, stem: str | None = None) -> DatasetSpec:
    where = f"dataset {d.get('name', stem)}"
    d = dict(d)
    if "split" not in d:
        raise TGPTError(f"{where}: missing required keys ['split']")
    split = _build(SplitSpec, d.pop("split"), f"{where}.split")
    d["split"] = split
    spec = _build(DatasetSpec, d, where)
    _check_name(spec.name, r"[a-z0-9_]+", stem, where)
    if spec.source not in SOURCES:
        raise TGPTError(f"{where}: source must be one of {SOURCES}")
    if spec.interval not in INTERVAL_MINUTES:
        raise TGPTError(f"{where}: interval must be one of {list(INTERVAL_MINUTES)}")
    if spec.raw_interval is None:
        spec.raw_interval = "1m" if spec.csv_format == "histdata" and spec.source == "csv" else spec.interval
    if spec.raw_interval not in RAW_INTERVAL_MINUTES:
        raise TGPTError(f"{where}: raw_interval must be one of {list(RAW_INTERVAL_MINUTES)}")
    if spec.interval_min % RAW_INTERVAL_MINUTES[spec.raw_interval]:
        raise TGPTError(f"{where}: raw_interval must divide interval")
    if spec.csv_format not in CSV_FORMATS:
        raise TGPTError(f"{where}: csv_format must be one of {CSV_FORMATS}")
    if spec.source == "csv" and not spec.csv_dir:
        raise TGPTError(f"{where}: csv_dir is required for source csv")
    if spec.source == "binance" and not spec.universe:
        raise TGPTError(f"{where}: universe is required for source binance")
    if spec.symbol_regex is None and spec.source == "csv" and spec.csv_format == "histdata":
        spec.symbol_regex = r"DAT_ASCII_([A-Z0-9]+)_M1"
    if spec.data_tz is None:
        if spec.source == "csv" and spec.csv_format == "histdata":
            spec.data_tz = "UTC-05:00"
        elif spec.source == "csv" and spec.csv_format == "metatrader":
            raise TGPTError(f"{where}: data_tz is required for metatrader files "
                            "(the broker clock; 'ny_plus_7' is the common choice)")
        else:
            spec.data_tz = "UTC"
    if spec.default_asset_class not in ASSET_CLASSES:
        raise TGPTError(f"{where}: default_asset_class must be one of {ASSET_CLASSES}")
    spec.calendar = _merge(CALENDAR_DEFAULT, spec.calendar, f"{where}.calendar")
    parse_hhmm(spec.calendar["day_start"])
    parse_hhmm(spec.calendar["day_end"])
    if not set(spec.calendar["trading_weekdays"]) <= set(range(7)):
        raise TGPTError(f"{where}.calendar: trading_weekdays must be within 0..6")
    for attr, names in (("windows", WINDOW_NAMES), ("pool_sessions", POOL_SESSION_NAMES)):
        val = getattr(spec, attr)
        if not isinstance(val, dict) or sorted(val) != sorted(names):
            raise TGPTError(f"{where}.{attr}: keys must be exactly {names}")
        for k, (a, b) in val.items():
            if parse_hhmm(a) >= parse_hhmm(b):
                raise TGPTError(f"{where}.{attr}.{k}: start must be before end")
        setattr(spec, attr, {k: list(val[k]) for k in names})
    spec.costs = _check_costs(_merge(COSTS_DEFAULT, spec.costs, f"{where}.costs"), f"{where}.costs")
    if spec.source == "synthetic":
        syn = dict(spec.synthetic or {})
        plant = _merge(PLANT_DEFAULT, syn.pop("plant", None), f"{where}.synthetic.plant")
        syn = _merge(SYNTHETIC_DEFAULT, syn, f"{where}.synthetic")
        syn["plant"] = plant
        spec.synthetic = syn
        spec.interval = "5m"
        spec.raw_interval = "5m"
        spec.calendar = dict(CALENDAR_DEFAULT)
    if split.val_end <= split.train_end:
        raise TGPTError(f"{where}: split.val_end must be after split.train_end")
    return spec


def load_dataset_spec(name: str) -> DatasetSpec:
    path = Path(CONFIG_DIR) / "datasets" / f"{name}.yaml"
    if not path.exists():
        raise TGPTError(f"dataset config not found: {path}")
    with open(path) as fh:
        return dataset_spec_from_dict(yaml.safe_load(fh) or {}, stem=name)


# --------------------------------------------------------------------------------------------- models


def model_spec_from_dict(d: dict, stem: str | None = None) -> ModelSpec:
    where = f"model {d.get('name', stem)}"
    spec = _build(ModelSpec, d, where)
    _check_name(spec.name, r"[a-z0-9_-]+", stem, where)
    refs = []
    if not isinstance(spec.datasets, list) or not spec.datasets:
        raise TGPTError(f"{where}: datasets must be a non-empty list")
    for r in spec.datasets:
        ref = r if isinstance(r, DatasetRef) else _build(DatasetRef, r, f"{where}.datasets")
        if ref.weight <= 0:
            raise TGPTError(f"{where}: dataset weights must be > 0")
        refs.append(ref)
    total = sum(r.weight for r in refs)
    spec.datasets = [DatasetRef(r.name, r.weight / total) for r in refs]
    if spec.architecture not in PRESETS:
        raise TGPTError(f"{where}: architecture must be one of {list(PRESETS)}")
    if spec.shape not in SHAPES:
        raise TGPTError(f"{where}: shape must be one of {SHAPES}")
    if spec.management not in MANAGEMENTS:
        raise TGPTError(f"{where}: management must be one of {MANAGEMENTS}")
    _check_keys(spec.overrides, {f.name for f in dataclasses.fields(ArchSpec)}, f"{where}.overrides")
    _check_keys(spec.training, {f.name for f in dataclasses.fields(TrainSpec)}, f"{where}.training")
    resolve_train(spec)
    resolve_trading(spec)
    if spec.costs is not None:
        spec.costs = _check_costs(_merge(COSTS_DEFAULT, spec.costs, f"{where}.costs"), f"{where}.costs")
    return spec


def load_model_spec(name: str) -> ModelSpec:
    path = Path(CONFIG_DIR) / "models" / f"{name}.yaml"
    if not path.exists():
        raise TGPTError(f"model config not found: {path}")
    with open(path) as fh:
        return model_spec_from_dict(yaml.safe_load(fh) or {}, stem=name)


def model_spec_to_dict(spec: ModelSpec) -> dict:
    d = asdict(spec)
    return d


def resolve_trading(spec: ModelSpec) -> TradingSpec:
    t = TradingSpec(**_merge(TRADING_DEFAULTS, spec.trading, f"model {spec.name}.trading"))
    menu = list(t.size_menu)
    if not menu or any(not (0 < x <= 5) for x in menu) or any(b <= a for a, b in zip(menu, menu[1:])):
        raise TGPTError(f"model {spec.name}: size_menu must be strictly increasing values in (0, 5]")
    if not set(t.firm_windows) <= set(WINDOW_NAMES) or not t.firm_windows:
        raise TGPTError(f"model {spec.name}: firm_windows must be a non-empty subset of {WINDOW_NAMES}")
    if not set(t.firm_bias_rules) <= set(BIAS_RULES) or not t.firm_bias_rules:
        raise TGPTError(f"model {spec.name}: firm_bias_rules must be a non-empty subset of {BIAS_RULES}")
    return t


def resolve_arch(spec: ModelSpec, interval: str = "5m") -> ArchSpec:
    d = dict(PRESETS[spec.architecture])
    im = INTERVAL_MINUTES[interval]
    d.update(prefix_bars=480 // im, max_day_bars=1500 // im)
    d.update(spec.overrides)
    arch = ArchSpec(**d)
    if arch.d_model % arch.n_head or (arch.d_model // arch.n_head) % 2:
        raise TGPTError(f"model {spec.name}: d_model must be divisible by n_head with an even head size")
    return arch


def resolve_train(spec: ModelSpec) -> TrainSpec:
    d = dict(TRAIN_COMMON)
    d.update(TRAIN_DEFAULTS[spec.architecture])
    d.update(spec.training)
    _check_do_nothing(d, f"model {spec.name}.training")
    return TrainSpec(**d)


def dataset_costs(name: str, built_costs: dict) -> dict:
    """A dataset's costs as its YAML says now: costs are a simulation setting, so no rebuild is needed.
    Falls back to the costs stored at build time when the YAML is gone (DESIGN_lot_commission §6)."""
    if (Path(CONFIG_DIR) / "datasets" / f"{name}.yaml").exists():
        return load_dataset_spec(name).costs
    return copy.deepcopy(built_costs)


def resolve_costs(spec: ModelSpec, ds_costs: dict) -> dict:
    """The model's own costs override every dataset's; otherwise the dataset's (from dataset_costs)."""
    return copy.deepcopy(spec.costs if spec.costs is not None else ds_costs)
