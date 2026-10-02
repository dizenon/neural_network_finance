# trading_gpt_v0 — complete design & implementation specification

## 0. Context

**Request.** Build a new system, `trading_gpt_v0`, inspired by MarketGPT. MarketGPT reads price history the way an
LLM reads words, and continues it. trading_gpt_v0 reads **time + price candles** and outputs **trading signals**.

The signals keep the *shape* of the user's Rule-Set A (ICT liquidity-sweep + FVG day-trader; lines 113–119 of
`verified_reference_price_action.md`):

**session → HTF bias → LTF liquidity sweep → LTF market-structure shift (MSS) → LTF fair value gap (FVG) → LTF entry**

**The model decides how each piece is realised.** The textbook numbers are illustrations, not rules. Examples:
- which liquidity pools count (Asian, London, previous-day or swing highs/lows)
- which session windows to trade
- entry, stop, target and size

It learns from **profit as its reward**. The deliverable is the signal model only: there is no broker connection.

**User decisions (from the Q&A).**
1. **Shape toggle.**
   - `firm`: an entry is only allowed where *all* pieces are present (each realised in a way the model may choose).
   - `flexible`: **anything can be dropped**. The model may enter on any bar; the pieces become information it may
     use or ignore.
2. **Reward = account growth with caution.** A loss hurts more than an equal gain helps. The knob is `caution`.
3. **Trade management.** Three model types, selected by the config switch `management`:
   - `bar`: on every bar while in a trade, *hold* or *close X%* (X chosen by the model). A fixed emergency stop
     protects the trade.
   - `bracket` (stop-target): the entry comes with a stop-loss *x* and a take-profit *y*. When either level is
     reached, the model closes some % and places a new stop and target.
   - `mixed`: on every bar it may hold, close X%, place/replace stop & target, or remove them. In other words, it
     switches between bar-by-bar and stop-target management whenever it likes.
   - "Close the trade" is replaced everywhere by "**close X% of the position**" (100% = a full close).
4. **Sizing.** Per trade, the model picks a percentage of the initial capital K. It is the amount lost if the
   trade's initial stop is hit (risk sizing, as in Rule-Set A).
5. **Costs.** Ignored by default. The data format and the simulator still carry spread, slippage and commission,
   so they can be switched on with one config line.
6. **Defaults and instruments.** Forex defaults (EUR/USD, 5-minute bars, New York killzones). Any instrument
   works like MarketGPT: dataset and model configs, a model factory, universal models across instruments.
7. **Separation.** All code lives in its own folder `trading_gpt_v0/`. Useful MarketGPT code is **ported (copied
   and adapted, with a comment naming the source)**, never imported. The repo-root rule "do not fork the
   tokenizer or model" is about MarketGPT features. This is a separate product, by the user's explicit
   instruction.

**Honest notes (challenges, as CLAUDE.md requires).**
- **"Time and price" must mean candles** (open/high/low/close plus time). Sweeps and FVGs are defined by
  wicks, so close-only data cannot express the strategy. Volume is not needed (forex volume is only tick volume).
- **The honest outcome may be "mostly do nothing".**
  - The user's own reference document finds no independent evidence for ICT win-rate claims, and cites negative
    independent tests of similar retail rules.
  - The system is built to tell the truth: untouched test years; comparisons with the textbook rules, with random
    traders and with doing nothing; and a no-edge control test.
  - A model that learns to stay out of the market is a valid result.
- **Costs switched off flatter every result.**
  - 5-minute FX stops are a few pips, so a 1-pip spread can be 10–30% of the risk.
  - The report always prints the **break-even cost**: the spread per trade at which the profit would vanish.
- **Partial closing at a stop keeps part of a losing trade alive.** It is allowed, but a hard ceiling caps each
  trade's total loss (default: 1.5× the planned risk).
- **Trial-and-error learning overfits history easily.**
  - The test years are touched only by `evaluate --split test`. Never tune on them.
  - Validation picks the checkpoint.
- **What "the model decides the realisation" means.**
  - The model chooses from a wide, fixed menu: which pools, windows and bias readings count; which entry, stop and
    target levels to use; which sizes and closing percentages.
  - It learns how much each clue matters.
  - It does not invent new kinds of pieces.

**Environment facts.**
- The sandbox is the same as for MarketGPT: 4 CPUs, no GPU, Python 3.11, market-data hosts blocked.
- Sandbox verification therefore uses a built-in synthetic forex generator, which can plant a known edge.
- Real data runs on the user's machine. Sources: free HistData.com 1-minute files, a MetaTrader export, Dukascopy
  CSVs, or Binance for crypto.

**First step after approval.**
1. Copy this file verbatim to `trading_gpt_v0/docs/DESIGN.md`.
2. Commit it and push with `git push -u origin claude/clever-franklin-vm7a6c`.
3. **Stop.** Milestones T1–T9 (§17) start when the user says go; the user lowers the reasoning effort for those.

**Status (implementation).** Milestones T1–T9 are implemented, and fast and slow tests pass. Deviations from
the text below, all deliberate:
- **Mirror trick.** Bearish detectors are the bullish code run on negated prices (`detectors.run_side`), so every
  rule is written once. The results are identical to the mirrored rules.
- **Extra hard-stop check.** After a stop partially fills at a gapped open, the hard stop is also checked inside the
  same candle. This is more conservative than §9.4 B.
- **End of day.** It comes from the calendar day length (`DayData.n_grid`), not from the number of bars present, so
  a live (partial) day still gets real decisions.
- **Piece presence "across all opportunities"** (§13.3) is measured over all bars of the evaluated days, both sides.
- **`signal` for `bracket` models with a position** makes a management decision only when the position file has
  `"event": true`, matching how the environment asks for bracket decisions.
- **`raw_interval`** defaults to `1m` for HistData files.
- **Addition 1 (2026-10): commission per lot, and a cost input for the model.** See `docs/DESIGN_lot_commission.md`,
  which overrides §5.2 (costs), §9.1, §9.7, §9.11, §9.12, §10 (trunk), §12.5 and §13.4 where they differ.
- **Addition 2 (2026-10): a learning toggle that can punish doing nothing.** See `docs/DESIGN_do_nothing.md`, which
  extends §5.4 (training settings), §12.4 (PPO rewards and the log), §12.5 (card), §13.4 (report) and §15.1 (CLI,
  `compare`, `models list`).

---

## 1. The idea in plain words

| LLM / MarketGPT | trading_gpt_v0 |
|---|---|
| reads words / bars | reads 5-minute candles (time + open/high/low/close) and a summary of the current trade |
| predicts the next word | chooses the next **action**: do nothing · long/short at price x (size, stop, target) · hold · close X% · move stop/target |
| vocabulary | a fixed **menu** of actions and levels (§9) |
| grammar | the **shape** (session → bias → sweep → MSS → FVG → entry); `firm` = mandatory, `flexible` = optional |
| pre-training, then fine-tuning with feedback (RLHF) | (1) **pre-training**: learn to anticipate the next hour of price; (2) **warm start**: imitate textbook Rule-Set A; (3) **reinforcement learning**: replay history thousands of times and keep what grows the account |
| perplexity vs a baseline | profit, drawdown and win rate vs the textbook rules, random traders and doing nothing, on years it never saw |

## 2. Key design decisions (why)

1. **Candles, not prices.** Every shape piece is a statement about highs, lows and closes.
2. **One episode = one trading day.**
   - Rule-Set A is a day-trading strategy. Positions are flat at the end of each day.
   - Days are therefore independent, which makes learning tractable.
3. **The market is not affected by our trades**, so its description is computed once:
   - Features are computed once per dataset.
   - The transformer encodes a whole day in one pass.
   - A small decision head combines that encoding with the current trade's state at every bar.
4. **The shape is a menu plus a mask.**
   - Detectors find every plausible realisation of each piece.
   - `firm` only allows entries on bars where a full chain exists.
   - `flexible` allows entries anywhere.
5. **Risk sizing on a fixed K.** Each trade also gets a hard loss ceiling, there is a daily loss limit, and
   backtests stop trading at a maximum drawdown. The account cannot blow up by construction.
6. **Cautious-growth reward:** u(P) = (1/caution)·ln(1 + caution·P), where P is the day's profit as a fraction
   of K.
7. **PPO** (standard reinforcement learning), with masked, factorised action heads.
8. **Worst-case fills.** Inside a candle the true order of prices is unknown. If a stop and a target are both
   touched in the same bar, the stop counts first.
9. **Honest evaluation.**
   - Splits are by date.
   - Baselines: textbook Rule-Set A, 20 random traders, and doing nothing.
   - Block-bootstrap confidence ranges, the break-even cost, and a no-edge control.
10. **Separate package, ported pieces.** The data adapters, transformer block, training utilities, registry and
    plot style are adapted from MarketGPT.

## 3. Pipeline overview

```
tgpt data import --dataset D   → data/raw/D/<SYMBOL>.csv           canonical candles, UTC
tgpt data build  --dataset D   → data/datasets/D/                 grid, shape detectors, features, levels, splits
tgpt train       --model M     → models/M/                        pre-train → warm start → PPO; best.pt, card, curves
tgpt evaluate    --model M --split val|test → models/M/eval/<split>/  report.md, trades.csv, charts
tgpt train       --model M --final → models/M-final/              retrained on train+val, for real use
tgpt signal      --model M-final --csv recent.csv [--position pos.json]  → the action for the latest closed bar
tgpt replay      --model M --csv file.csv  → runs/M/<file>/         signals.csv, trades.csv, equity.png
tgpt compare     --models a,b,c --split test                       side-by-side table of models
tgpt pipeline    --model M[,M2,…] [--final]                        import→build→train→evaluate val+test [→final]
```

All commands run from inside `trading_gpt_v0/`, and all paths are relative to the current working directory
(the same convention as MarketGPT).

## 4. Folder layout and packaging (everything inside `trading_gpt_v0/`)

```
trading_gpt_v0/
  README.md            plain-English guide (§17 T9)
  CLAUDE.md            guidance for future Claude sessions working in this folder (§17 T9)
  pyproject.toml       package "trading_gpt_v0" 0.1.0, src layout, console script `tgpt`
  .gitignore           data/ models/ runs/ signals/ *.pt __pycache__/ *.egg-info/ .pytest_cache/
  docs/DESIGN.md       this document
  configs/universes/fx_majors.csv  crypto_5m.csv
  configs/datasets/eurusd_5m.yaml  fx_majors_5m.yaml  crypto_5m.yaml  synthetic_fx.yaml  synthetic_noedge.yaml
  configs/models/eurusd_firm_bar.yaml  eurusd_firm_bracket.yaml  eurusd_firm_mixed.yaml  fx_flex_mixed.yaml
                 syn_firm_bracket.yaml  syn_noedge_bracket.yaml  syn_firm_bar.yaml  syn_firm_mixed.yaml  syn_flex_bracket.yaml
  src/trading_gpt_v0/
    __init__.py        __version__ = "0.1.0"
    __main__.py        from trading_gpt_v0.cli import main; main()
    constants.py       §5.1
    config.py          §5.2–5.5 (strict loader ported from marketgpt/config.py)
    timeutil.py        §6.2
    sources/__init__.py  get_source(name) -> module exposing import_data(spec, force) -> ImportReport
    sources/base.py    canonical CSV IO, sanitize_symbol, read_universe, ImportReport, parse_numeric_timestamps (ported)
    sources/csv_import.py §6.3a
    sources/binance.py §6.3b (ported from marketgpt/sources/binance.py)
    sources/synthetic.py §6.3c
    cleaning.py        §6.4 prepare_bars
    detectors.py       §7 compute_shape
    features.py        §8.1–8.3 assemble features, levels, aux targets
    dataset.py         §8.4–8.6 build/load, splits, day sampler, windows
    env.py             §9 DayEnv
    policy.py          §10 encoder (ported transformer block) + heads + masked distributions
    baselines.py       §11 textbook Rule-Set A, random trader, do-nothing
    ppo.py             §12.2–12.5 rollouts, GAE, PPO update, warm start, pre-training
    train.py           §12 orchestration, early stopping, checkpoints, final
    registry.py        §15.2 (ported from marketgpt/registry.py)
    backtest.py        §13.1
    metrics.py         §13.2 (wilson ported from marketgpt/metrics.py)
    evaluate.py        §13.3–13.4
    signal.py          §14
    plots.py           §13.5 (palette and helpers ported from marketgpt/plots.py; load the dataviz skill first)
    cli.py             §15.1
  tests/               test_tg_*.py (names prefixed to avoid clashing with MarketGPT's tests/)
```

**`pyproject.toml`**
- Dependencies: `numpy>=1.26`, `pandas>=2.1`, `scipy>=1.11`, `torch>=2.2`, `pyyaml>=6.0`, `matplotlib>=3.8`,
  `requests>=2.31`, `tzdata>=2024.1`.
- Extras: `dev = ["pytest>=8.0"]`.
- `requires-python = ">=3.10"`.
- `[tool.setuptools.packages.find] where=["src"]`.
- `[tool.pytest.ini_options]`: `testpaths=["tests"]`, `markers=["slow: trains models (minutes)"]`,
  `addopts="-m 'not slow'"`.

**Install:** `cd trading_gpt_v0 && pip install -e ".[dev]"`.

**Global conventions** (as in MarketGPT):
- Logging uses `logging` at INFO with the format `%(asctime)s %(levelname)s %(message)s`.
- User-facing errors raise `TGPTError`. The CLI prints `error: <msg>` and exits with code 1.
- Every ported file starts with `# Adapted from marketgpt/<path>`.
- Nothing imports `marketgpt`.

## 5. Configuration

### 5.1 Constants (`constants.py`)
```python
INTERVAL_MINUTES = {"5m": 5, "15m": 15}                  # decision bar sizes
RAW_INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15}     # what files may contain (resampled up at build)
ASSET_CLASSES = ["fx", "index", "commodity", "crypto", "equity", "rate", "other"]   # embedding id = index
SOURCES = ["csv", "binance", "synthetic"]
CSV_FORMATS = ["generic", "histdata", "metatrader", "dukascopy"]
SHAPES = ["firm", "flexible"]
MANAGEMENTS = ["bar", "bracket", "mixed"]
WINDOW_NAMES = ["asia_kz", "london_kz", "ny_am_kz", "ny_sb_am", "london_close", "ny_sb_pm"]
DEFAULT_WINDOWS = {"asia_kz": ["20:00", "24:00"], "london_kz": ["02:00", "05:00"], "ny_am_kz": ["07:00", "10:00"],
                   "ny_sb_am": ["10:00", "11:00"], "london_close": ["10:00", "12:00"], "ny_sb_pm": ["14:00", "15:00"]}
POOL_SESSION_NAMES = ["asia", "london", "ny_am"]
DEFAULT_POOL_SESSIONS = {"asia": ["20:00", "24:00"], "london": ["02:00", "05:00"], "ny_am": ["07:00", "10:00"]}
POOL_KINDS = ["asia", "london", "ny_am", "prev_day", "ltf_swing", "htf_swing"]   # multi-hot order
BIAS_RULES = ["pd_1h", "pd_4h", "pd_day", "trend_1h"]
ENTRY_ITEMS = ["market", "fvg_near", "fvg_mid", "fvg_far", "mss_retest", "pull_0.25", "pull_0.5", "pull_1"]
SL_ITEMS = ["sweep", "fvg_c1", "swing", "atr_0.5", "atr_1", "atr_1.5", "atr_2", "atr_3", "atr_4"]
TP_ITEMS = ["r1", "r1.5", "r2", "r3", "r4", "r6", "pool_1", "pool_2", "none"]
SL_FRACS = [0.5, 1.0]
TP_FRACS = [0.25, 0.5, 1.0]
MODES = ["bar", "bracket"]
MGMT_TYPES = ["hold", "close_25", "close_50", "close_100", "set_levels", "remove_levels"]
MSL_ITEMS = ["keep", "breakeven", "swing", "trail_0.5", "trail_1", "trail_2", "trail_3", "initial"]
MTP_ITEMS = ["keep", "r1", "r2", "r3", "r4", "pool_1", "pool_2", "none"]
ACTION_FIELDS = ["type", "entry", "size", "mode", "sl", "slfrac", "tp", "tpfrac",
                 "mtype", "msl", "mslfrac", "mtp", "mtpfrac"]              # action vector layout, -1 = inactive
FEATURE_VERSION = "f1"
DETECTOR = dict(atr_period=14, swing_orders=(1, 2, 3), pool_swing_order=2, ltf_pool_lookback=96,
                htf_minutes=(60, 240), htf_swing_order=2, htf_pool_days=5, sweep_closeback_max=3,
                chain_window=24, fvg_lookback=24, fvg_keep=10, aux_horizon=12)
DATA_DIR, MODELS_DIR, RUNS_DIR, SIGNALS_DIR, CONFIG_DIR = "data", "models", "runs", "signals", "configs"
class TGPTError(Exception): """User-facing error."""
```
`DETECTOR` values are expressed in bars of a **5m** grid. For a 15m grid, divide the lookbacks by 3 (rounding up)
and keep `atr_period`, the orders and `sweep_closeback_max`. `chain_window`, `fvg_lookback`, `ltf_pool_lookback`
and `aux_horizon` are lookbacks; `atr_period`, the swing orders and `sweep_closeback_max` are counts.

### 5.2 Dataset spec — `configs/datasets/<name>.yaml` → `DatasetSpec`

Loading is strict: unknown keys raise `TGPTError` listing them. `name` must equal the file stem and match
`[a-z0-9_]+`.

| field | type | default | rule |
|---|---|---|---|
| name | str | required | |
| source | str | required | in SOURCES |
| interval | str | `5m` | in INTERVAL_MINUTES |
| raw_interval | str | = interval | in RAW_INTERVAL_MINUTES; must divide `interval` |
| universe | str/null | null | CSV with header exactly `symbol,asset_class,pip_size,lot_size`; required for binance |
| csv_dir | str/null | null | required for csv |
| csv_format | str | `generic` | in CSV_FORMATS |
| symbol_regex | str/null | histdata: `DAT_ASCII_([A-Z0-9]+)_M1`; otherwise null (file stem = symbol) | group 1 = symbol |
| data_tz | str | histdata: `UTC-05:00`; dukascopy/binance/synthetic: `UTC`; else `UTC` | §6.2 |
| spread_scale | float | 1.0 | raw spread × this = price units (MetaTrader points: e.g. 0.00001) |
| default_asset_class / default_pip_size / default_lot_size | | `fx` / 0.0001 / 100000 | used for symbols not in the universe |
| calendar | dict | `{session_tz: America/New_York, day_start: "17:00", day_end: "17:00", trading_weekdays: [0,1,2,3,4]}` | §6.2 |
| windows | dict | DEFAULT_WINDOWS | keys must equal WINDOW_NAMES (times may differ, e.g. index futures) |
| pool_sessions | dict | DEFAULT_POOL_SESSIONS | keys must equal POOL_SESSION_NAMES |
| start / end | str / null | `2000-01-01` / null | import filter (dates, UTC) |
| split | dict | required | `{train_end, val_end, holdout_mod: 0}`; val_end > train_end |
| max_missing_frac | float | 0.2 | days with more forward-filled bars than this are not used as episodes |
| costs | dict | `{spread_pips: 0.0, spread_from_data: false, slippage_pips: 0.0, commission_rate: 0.0, commission_per_lot: 0.0, commission_currency: USD, commission_fx: {}}` | §9.7; read from the YAML at training time (no rebuild) |
| synthetic | dict/null | §6.3c defaults | source=synthetic only |

### 5.3 Model spec — `configs/models/<name>.yaml` → `ModelSpec`

`name` must match `[a-z0-9_-]+` and equal the file stem.

| field | type | default | rule |
|---|---|---|---|
| name | str | required | |
| datasets | list `{name, weight}` | required | weights > 0, normalised; all datasets must share `interval` and window/pool names |
| architecture | str | required | tiny / small / base (§5.4) |
| overrides | dict | {} | any ArchSpec field |
| shape | str | `firm` | in SHAPES |
| management | str | `bracket` | in MANAGEMENTS |
| trading | dict | {} | overrides TRADING_DEFAULTS |
| costs | dict/null | null | null = each dataset's own `costs`; a dict overrides all datasets |
| training | dict | {} | overrides TRAIN_DEFAULTS[preset] |
| init_from | str/null | null | existing model: its arch, feature version and size_menu must be identical |

```python
TRADING_DEFAULTS = dict(
    size_menu=[0.25, 0.5, 1.0, 2.0],   # % of K lost if the initial stop is hit
    caution=10.0,                      # L in u(P) = ln(1 + L·P)/L ; 0 = plain profit
    daily_loss_limit=3.0,              # % of K: flatten and stop for the day
    max_trades_per_day=4,
    max_leverage=30.0,                 # notional ≤ 30 × K
    risk_budget_mult=1.5,              # hard ceiling: a trade never loses more than 1.5 × its planned risk (+gaps)
    emergency_stop_atr=3.0,            # bar management: fixed stop distance in ATRs
    order_ttl_bars=6,                  # limit orders live 30 min on 5m bars
    no_entry_last_bars=6,              # no new entries in the last 30 min of the day
    stop_buffer_atr=0.1,               # stop placed this far beyond a structure level
    min_stop_atr=0.1,                  # minimum stop/target distance from price
    firm_windows=list(WINDOW_NAMES),   # windows that satisfy the "session" piece in firm mode
    firm_bias_rules=list(BIAS_RULES),  # bias readings that satisfy the "HTF bias" piece in firm mode
    max_drawdown_stop=20.0,            # % of K: backtests stop trading the account here
    capital=10000.0,                   # K in account currency, for printed money amounts only
)
```

### 5.4 Presets (`config.py`)

`ArchSpec` fields: `d_model`, `n_layer`, `n_head`, `d_ff`, `d_head`, `dropout`, `rope_base=10000.0`.

`prefix_bars`, `max_day_bars` and `context_len` are derived from the interval:
- `prefix_bars = 480 // interval_min` (8 hours of the previous context)
- `max_day_bars = 1500 // interval_min` (25 hours, which covers 25-hour DST days)
- `context_len = prefix_bars + max_day_bars`

For 5m this gives 96 + 300 = 396.

| preset | d_model | n_layer | n_head | d_ff | d_head | dropout |
|---|---|---|---|---|---|---|
| tiny | 64 | 2 | 2 | 256 | 128 | 0.0 |
| small | 128 | 4 | 4 | 512 | 256 | 0.1 |
| base | 256 | 6 | 8 | 1024 | 512 | 0.1 |

Validation: `d_model % n_head == 0` and `(d_model // n_head) % 2 == 0`.

`TrainSpec`. The common defaults are:

```
clip=0.2, gamma=1.0, gae_lambda=0.95, value_coef=0.5, entropy_start=0.01, entropy_end=0.001,
aux_coef=0.1, bc_entry_weight=20.0, target_kl=0.02, grad_clip=0.5, weight_decay=0.01,
beta1=0.9, beta2=0.999, min_lr_ratio=0.1, ppo_epochs=4, seed=0, device="auto",
do_nothing="free", do_nothing_punishment=0.05, do_nothing_fade=True      (DESIGN_do_nothing §2)
```

Per-preset defaults:

| preset | days_per_iter | iters | lr | warmup_iters | eval_every | patience | pretrain_steps | bc_steps | bc_days | val_days | minibatches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tiny | 32 | 300 | 1e-3 | 10 | 25 | 6 | 200 | 200 | 200 | 200 | 4 |
| small | 64 | 3000 | 3e-4 | 50 | 50 | 10 | 2000 | 1000 | 500 | 500 | 4 |
| base | 128 | 10000 | 2e-4 | 100 | 100 | 12 | 5000 | 2000 | 1000 | 1000 | 8 |

### 5.5 Strictness

- Port `_norm`, `_check_keys` and `_build` from `marketgpt/config.py`. Nested dicts (`split`, `calendar`, `costs`,
  `trading`, `training`, `synthetic`) are checked against their own allowed keys.
- Times are `"HH:MM"`, with `"24:00"` allowed as a window end.
- `trading_weekdays` are 0 = Monday … 6 = Sunday.
- `firm_windows` ⊆ WINDOW_NAMES; `firm_bias_rules` ⊆ BIAS_RULES; `size_menu` is strictly increasing and in
  (0, 5].

## 6. Data layer

### 6.1 Canonical raw format
- File: `data/raw/<dataset>/<sanitize(symbol)>.csv`.
- Header: `timestamp,open,high,low,close,volume,spread`.
- `timestamp` is the **bar open time** in UTC, formatted `%Y-%m-%dT%H:%M:%SZ`.
- `spread` is in price units; NaN if unknown. `volume` may be NaN.
- `_import_report.json`: `{"ok": [...], "failed": {symbol: reason}}`. A failed symbol never aborts the run.
- `read_universe(path) -> list[(symbol, asset_class, pip_size, lot_size)]` checks:
  - the header is exact
  - asset classes are in ASSET_CLASSES
  - there are no duplicate symbols

### 6.2 Time zones and the trading calendar (`timeutil.py`)

**`parse_hhmm(s) -> int`** returns minutes, so `"24:00"` → 1440.

**`to_utc(naive_or_aware, data_tz) -> DatetimeIndex[UTC]`**
- If the values are already tz-aware, convert them to UTC.
- Otherwise interpret `data_tz` as one of:
  - an IANA name (e.g. `Europe/London`): `tz_localize(name, ambiguous="NaT", nonexistent="NaT")`
  - `UTC`, or a fixed offset `UTC+HH:MM` / `UTC-HH:MM`. Local = UTC + offset, so subtract the offset.
  - `ny_plus_7`: the common MetaTrader broker clock, New York time + 7 h. Subtract 7 h, localize as
    America/New_York (ambiguous/nonexistent → NaT), then convert to UTC.
- NaT rows are dropped with a warning showing their count.

**Session clock**
- `local = ts_utc.tz_convert(calendar.session_tz)`.
- `minute = local.hour*60 + local.minute`. All windows are compared on this.

**Trading day label** (with `S = day_start`, `E = day_end`, both in minutes):
- **Wrapping days** (E ≤ S, e.g. 17:00–17:00 for FX, 18:00–17:00 for futures):
  - A bar belongs to a day if `minute ≥ S or minute < E`.
  - `label = (local − S minutes).date() + 1 day`.
  - Example: Sunday 18:00 ET → Monday's label; Monday 16:55 → Monday; Monday 17:00 → Tuesday.
- **Non-wrapping days** (E > S, e.g. 00:00–24:00): `S ≤ minute < E` and `label = local.date()`.
- Bars outside every day, or with `label.weekday()` not in `trading_weekdays`, are dropped (the count is logged).

**Day grid for a label D**
- `start_local`:
  - wrapping days: (D − 1 day) at S
  - non-wrapping days: D at S
- `end_local`:
  - wrapping days: D at E
  - non-wrapping days: D at E
- Localize both to `session_tz`, then convert to UTC.
- `n_grid = (end_utc − start_utc) / interval`, and the grid is `start_utc + k·interval` for k < n_grid.
- FX: 288 bars on 5m. CME-style 18:00–17:00: 276.
- `bar_in_day = k`. `dow = D.weekday()`.

**Window membership:** `in_window(minute, [a, b)) = a ≤ minute < b`. All default windows sit inside one ET
calendar date.

**Last bar of a window** (used to know when a pool range is complete): `a ≤ minute < b and minute + interval_min ≥ b`.

### 6.3 Sources (`sources/*`, each exposing `import_data(spec, force) -> ImportReport`)

#### 6.3a CSV import (`csv_import.py`)
- **Files:** every `*.csv` and `*.txt` in `csv_dir`.
  - The symbol is `re.search(symbol_regex, filename).group(1)` when `symbol_regex` is set, else the file stem.
  - Files with the same symbol are concatenated (HistData ships one file per year).
- **Asset class, pip and lot sizes:** taken from the universe if given, else the dataset defaults.
- **Format parsers**, each returning naive or aware timestamps plus O/H/L/C/volume/spread:
  - **`generic`**
    - Header row. Columns are lower-cased and stripped of `<>` and spaces.
    - Timestamp: the first present of `timestamp, datetime, date_time, time`. If both `date` and `time` exist,
      use `date + " " + time`. If only `date` exists, use it.
    - Numeric timestamps go through `parse_numeric_timestamps` (ported; ≥1e14 µs, ≥1e11 ms, else s). Strings use
      `pd.to_datetime(format="mixed")`.
    - Required: `open, high, low, close`.
    - Optional volume: the first of `volume, tickvol, tick_volume, vol`. Optional `spread`.
  - **`histdata`**
    - No header; separator `;`.
    - Columns: `"YYYYMMDD HHMMSS"`, open, high, low, close, volume.
    - Timestamps are EST with no DST, hence the default `data_tz: UTC-05:00`.
  - **`metatrader`**
    - Separator auto-detected (`sep=None, engine="python"`).
    - Header `<DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> <VOL> <SPREAD>`.
    - Date `YYYY.MM.DD`; time `HH:MM` or `HH:MM:SS`.
    - `spread × spread_scale`. `data_tz` must be set explicitly; a missing value is an error naming `ny_plus_7` as
      the common choice.
  - **`dukascopy`**
    - Header `Gmt time,Open,High,Low,Close,Volume` (or `Local time`).
    - Format `%d.%m.%Y %H:%M:%S.%f`, in UTC.
- **Then:** convert to UTC (§6.2), filter by `start`/`end`, and write the canonical CSV.

#### 6.3b Binance (`binance.py`)
- Port `archive_urls`, `_http_get`, `parse_kline_csv`, `parse_zip` and `fetch_symbol` from
  `marketgpt/sources/binance.py` unchanged in behaviour:
  - µs/ms detection
  - 404 means skip
  - retries 2/4/8/16 s
  - 0.2 s pacing
  - a cached zip is never re-downloaded
- The cache moves to `data/cache/binance/<SYMBOL>/<iv>/`.
- `spread` = NaN. The universe is required. `raw_interval` = `interval`.

#### 6.3c Synthetic forex (`synthetic.py`) — verification data with a known, optional edge

**Defaults:**

```
n_series=4, n_days=520, start="2021-01-04", seed=0, sigma_base=0.0004, price0=1.10,
plant={enabled: true, strength: 0.3, pool: "london", window: ["07:00","10:00"], horizon: 36}
```

The calendar is forced to the FX calendar and 5m.

**Per series i:**
- `rng = default_rng(seed*1000 + i)`.
- **Symbols:** `SYN000…`; asset class `fx`; pip 0.0001; lot 100000.
- **Labels:** the first `n_days` weekdays on or after `start`; 288 grid bars per label (§6.2).
- **Seasonal volatility** s(m), by ET minute of the bar open:

  | ET window | s(m) |
  |---|---|
  | [17:00, 20:00) | 0.5 |
  | [20:00, 24:00) | 0.6 |
  | [00:00, 02:00) | 0.6 |
  | [02:00, 05:00) | 1.3 |
  | [05:00, 07:00) | 1.0 |
  | [07:00, 10:00) | 1.5 |
  | [10:00, 12:00) | 1.1 |
  | [12:00, 14:00) | 0.8 |
  | [14:00, 17:00) | 0.7 |

- **Draws, in this exact order:**
  1. `xd = rng.normal(size=n_days)`
  2. `eps = rng.standard_t(5, size=(N, 5)) * sqrt(3/5)`, where N = 288·n_days
  3. `gaps = rng.normal(0, 3*sigma_base, size=n_days)`
  4. `vnoise = rng.random(N)`
- **Daily factor:** `x_0 = 0.2*xd[0]`, `x_d = 0.9 x_{d-1} + 0.2 xd[d]`, `g_d = exp(x_d)`.
  `sigma_t = sigma_base · s(m_t) · g_{day(t)}`.
- **Sequential bar loop** (t = global bar index):
  - `open_t`:
    - t = 0: `open_0 = price0`
    - first bar of a Monday label (except the first day): `open_t = close_{t-1}·exp(gaps[day])`
    - otherwise: `open_t = close_{t-1}`
  - `p_k = open_t·exp(cumsum_k(sigma_t/√5 · eps[t,k] + mu_t/5))` for k = 1..5.
  - `high_t = max(open_t, p_1..p_5)`, `low_t = min(open_t, p_1..p_5)`, `close_t = p_5`.
  - `volume_t = round(100·s(m_t)·g·(1 + vnoise[t]))`, `spread_t = NaN`.
- **Plant** (if enabled):
  - **Pool range.** For the current day, `pool_hi`/`pool_lo` are the max high / min low over bars whose minute is
    in `DEFAULT_POOL_SESSIONS[plant.pool]`. The range is complete once a bar past that window has started.
  - **Trigger.** Checked **after** generating bar t, only for bars in `plant.window`, once per side per day:
    - Long: the range is complete, `low_t < pool_lo` and `close_t > pool_lo` → `long_until = t + horizon`.
    - Short (mirror): `high_t > pool_hi` and `close_t < pool_hi` → `short_until = t + horizon`.
  - **Drift.** For bar t+1 onward:
    `mu_{t'} = strength·sigma_{t'}·([t' ≤ long_until] − [t' ≤ short_until])`.
  - **Diagnostic column:** `plant_drift = mu_t/sigma_t`.
- **Output:** canonical CSV plus `plant_drift`, with timestamps from the grid in UTC.

### 6.4 Cleaning and the bar grid (`cleaning.py`)

`prepare_bars(df, spec, live: bool) -> Bars` (a dataclass of numpy arrays).

1. **Parse and clean rows.**
   - Parse timestamps (canonical: UTC).
   - Drop rows with non-finite or ≤ 0 O/H/L/C.
   - Set `high = max(o,h,l,c)` and `low = min(o,h,l,c)`.
   - Stable sort, and drop duplicate timestamps (keep the last).
2. **Resample** if `raw_interval < interval`:
   - Group by `floor(ts_utc, interval)`.
   - Aggregate: open = first, high = max, low = min, close = last, volume = sum, spread = mean.
3. **Assign days.** Compute session minute and label (§6.2); drop bars outside the calendar.
4. **Build the grid.**
   - Only labels with ≥ 1 real bar are kept. Days with no data at all, such as holidays, are skipped entirely.
   - Reindex bars onto each kept label's grid by exact timestamp. Bars not on the grid are dropped with a warning.
5. **Forward-fill missing grid bars:** `open = high = low = close =` the previous real close, `volume = 0`,
   `spread =` the previous spread, `filled = True`. Grid bars before the series' first real bar are removed.
6. **Live mode.** The last label's grid is truncated after its last real bar (the day so far); nothing is filled
   into the future.
7. **Per-day statistics.**
   - `missing_frac` = filled grid bars ÷ `n_grid`.
   - `complete` = the day's grid is untruncated.
   - `usable = complete and missing_frac ≤ max_missing_frac`.
8. **Returned arrays:**
   - `ts` (int64 s), `open`, `high`, `low`, `close`, `volume`, `spread` (float64)
   - `filled` (bool), `minute` (int16), `dow` (int8), `bar_in_day` (int16), `n_grid` (int16, the calendar length
     of the bar's day), `day_label` (int32, days since 1970-01-01)
   - plus a per-day table: `label`, `first`, `n`, `n_grid`, `missing_frac`, `complete`, `usable`

## 7. Shape detectors (`detectors.py`) — exact algorithms

`compute_shape(bars, spec) -> dict[str, np.ndarray]`. Every output at bar t uses only bars ≤ t; a test enforces
this (§16).

**Notation.** O, H, L, C are float64 arrays and N is the bar count. `int_min` is the interval in minutes. `a_t`
denotes `atr[t]`.

### 7.1 ATR
- `TR_0 = H_0 − L_0`. For t ≥ 1: `TR_t = max(H_t−L_t, |H_t−C_{t−1}|, |L_t−C_{t−1}|)`.
- `ATR_0 = max(TR_0, 1e-5·C_0)`.
- `ATR_t = max(ATR_{t−1} + (TR_t − ATR_{t−1})/14, 1e-5·C_t)`.
- `atr_slow`: the same recursion with period `1440 // int_min` (288 on 5m).

### 7.2 Fractal swings (order k)
- A swing high at pivot i (k ≤ i ≤ N−1−k): `H_i > H_{i−j}` for all j in 1..k, **and** `H_i ≥ H_{i+j}` for all
  j in 1..k.
- Swing lows mirror this with L, `<` and `≤`.
- The pivot is **known only at index i+k** (its confirmation bar).
- Compute vectorised for k in (1, 2, 3), plus order 2 for the HTF series.

### 7.3 HTF bars, dealing range, bias, trend
- **HTF bars.** For each `Hm ∈ (60, 240)`, with `m = Hm // int_min`:
  - In each day, HTF bar `g` holds the bars with `bar_in_day // m == g`. O/H/L/C aggregate as usual.
  - It **completes at** the LTF index whose `bar_in_day == g·m + m − 1`. Groups that never reach that index (the
    tail of a 23-hour day, or a live partial day) never complete.
  - The HTF series is the chronological concatenation of completed HTF bars, each with `done_at` (an LTF index).
- **HTF swings:** order 2 on the HTF series. Pivot j is confirmed at `done_at[j+2]`.
- **Dealing range** for `X ∈ {1h, 4h}` at LTF bar t:
  - `SH` = the level of the most recent HTF swing high confirmed at index ≤ t; `SL` likewise for lows.
  - `pd_X = (C_t − SL)/(SH − SL)` if both exist and `SH > SL`, else undefined.
- **Previous-day range:** PDH/PDL/PDC are the high, low and last close of the previous label in this series.
  `pd_day = (C_t − PDL)/(PDH − PDL)` if `PDH > PDL`.
- **HTF trend.** At each completion of HTF bar j (LTF index c):
  1. Break check against references confirmed at an index < c:
     - if an unbroken `ref_hi` exists and `close_j > ref_hi`: `trend = +1`, mark it broken
     - if an unbroken `ref_lo` exists and `close_j < ref_lo`: `trend = −1`, mark it broken
  2. Then, if pivot `j−2` is a swing high/low, it becomes the new `ref_hi`/`ref_lo` (unbroken).
  - `trend_X` at LTF bar t is the value after the last completion ≤ t. Initial value 0.
- **Bias flags at bar t:**

  | rule | up flag | down flag |
  |---|---|---|
  | pd_1h | `pd_1h` defined and `< 0.5` | `pd_1h` defined and `> 0.5` |
  | pd_4h | same with `pd_4h` | same with `pd_4h` |
  | pd_day | same with `pd_day` | same with `pd_day` |
  | trend_1h | `trend_1h == +1` | `trend_1h == −1` |

### 7.4 Liquidity pools
- **Session pools** (asia, london, ny_am). For the current label, accumulate the max high and min low over bars
  whose minute is in the session.
  - When bar t is the last bar of the session (§6.2), the pool is **valid from t+1** until the end of the day.
  - Each pool gives a high level (buy-side liquidity) and a low level (sell-side liquidity).
- **Previous-day pools:** PDH and PDL, valid from the first bar of the day until its end.
- **LTF swing pools:** order-2 swing highs/lows, valid from confirmation + 1. They are dropped when
  `t − pivot > 96`.
- **HTF swing pools:** 1h order-2 swing highs/lows, valid from confirmation + 1. They are dropped when
  `t − confirmation > htf_pool_days·(1440//int_min)`.
- **Taken.** A high pool is taken at the first bar after it becomes valid with `H_t > level`; a low pool at the
  first bar with `L_t < level`. A taken pool stays taken: swing pools are removed, and session/day pools keep
  `taken = 1` for the feature.
- **Reset:** all session and previous-day pools reset at the first bar of a new label.

### 7.5 Liquidity sweeps
The bullish case is a sweep of sell-side (low) pools; the bearish case mirrors it with highs.

At bar t:
1. **Breach.** Every valid, untaken low pool with `L_t < level` is marked taken. Append
   `Pending(kind, level, j=t, ext=L_t)`.
2. **Pending updates.** For every pending item created before t: `ext = min(ext, L_t)`.
3. **Resolve each pending item**, including the new ones:
   - `C_t > level` → **confirmed at t**
   - otherwise, if `t − j + 1 ≥ 3` → dropped (a breakdown, not a sweep)
4. **Sweep event.** If anything was confirmed at t, a **bullish sweep event at t** fires with:
   - `kinds` = multi-hot of the confirmed kinds (POOL_KINDS order)
   - `ext` = min of the confirmed exts
   - `closeback = t − min(j) + 1` (1–3)
   - `depth = (min level − ext)/a_t`

   It becomes `active_up = Sweep(j=min j, c=t, ext, kinds, depth)`, replacing any previous one.
5. **Deactivation.** `active_up` is cleared if `t > c and L_t < ext` (price broke the swept extreme), or if
   `t − j > chain_window`.

### 7.6 Market-structure shift (close-based)
- For each order k ∈ {1,2,3}: when a swing high of order k is confirmed at t (pivot `t−k`), it becomes
  `ref_hi[k]` (unbroken), replacing the previous one.
- **MSS up at t:** the set of k with an unbroken `ref_hi[k]` and `C_t > ref_hi[k].level`. Each such ref is marked
  broken.
- **Event fields:**
  - `orders` = multi-hot over k
  - `level` = the ref level of the largest fired k
  - `margin = (C_t − level)/a_t`
  - `choch = 1` if `ltf_trend == −1` before t, where `ltf_trend` is the direction of the latest order-2 MSS event
    of either side (initially 0)
- After processing both sides at t, update `ltf_trend` if order 2 fired. If both sides fired at t, which cannot
  happen with closes, keep it unchanged.
- **State:** `last_mss_up = t` and `mss_lvl_up = level`. MSS down mirrors this.

### 7.7 Fair value gaps
- **Formation at t ≥ 2.** Bars t−2, t−1 and t must be real (not filled) and contiguous
  (`ts[t] − ts[t−2] == 2·interval`).
  - **Bullish** if `L_t > H_{t−2}`. Then `near = L_t` (the top; first touched on a retrace), `far = H_{t−2}`,
    `mid = (near+far)/2`, `c1 = L_{t−2}`.
  - **Bearish** if `H_t < L_{t−2}`. Then `near = H_t`, `far = L_{t−2}`, `c1 = H_{t−2}`.
  - Event fields: `size = |near − far|/a_t`, `disp = (H_{t−1}−L_{t−1})/a_t`, `c2body = (C_{t−1}−O_{t−1})/a_t`.
- **Mitigation**, checked at t *before* adding the FVG formed at t. A bullish FVG is touched when `L_t ≤ near`; a
  bearish one when `H_t ≥ near`. Touched FVGs are removed.
- Keep at most `fvg_keep=10` untouched FVGs per side (drop the oldest).
- **Nearest FVG per side** at t: the most recently formed untouched one with `t − formed ≤ fvg_lookback`.

### 7.8 Chain and candidate components (long side; short mirrors)
- **`mss_since_sweep_up`:** `active_up` exists and `last_mss_up ≥ active_up.j`.
- **`fvg_in_leg_up`:** `active_up` exists and some untouched bullish FVG has `formed ≥ active_up.j`.
- **`chain_stage_up`** = `[active_up] + [mss_since_sweep_up] + [fvg_in_leg_up]`, a value from 0 to 3.
- **`chain_event_up[t]`** = `chain_stage_up == 3` **and** at least one of these happened at t: a bullish sweep
  confirmed, a bullish MSS, or a bullish FVG formed.
- **The firm candidate** is computed in the env, because it depends on the model config:

  ```
  cand_up[t] = chain_event_up[t] ∧ any(window_k[t] for k in firm_windows) ∧ any(bias_up_rule[t] for rule in firm_bias_rules)
  ```

### 7.9 Per-bar processing order (one Python loop over t; vectorised parts precomputed)
1. **New label?** Reset the session pools; set PDH/PDL/PDC from the previous label; reset the per-day plant flags
   (synthetic only).
2. Update session ranges with bar t. If t is a session's last bar, mark that pool valid from t+1.
3. **LTF swing confirmations at t** (pivot `t−k`):
   - update `ref_hi[k]` and `ref_lo[k]`
   - for k = 2, add LTF swing pools (valid from t+1)
4. **HTF completions at t:** trend break check, then swing confirmation, the dealing-range update, and 1h swing
   pools (valid from t+1).
5. Pool breaches, pending sweeps and sweep events (§7.5), for both sides.
6. MSS (§7.6), for both sides.
7. FVG mitigation, then formation (§7.7).
8. Active-sweep deactivation (§7.5 step 5); chain components (§7.8).
9. Write every per-bar output for t: the features in §8.1 and the levels in §8.2.

## 8. Features, levels and the dataset

### 8.1 Feature vector f1 (145 float32 per bar)

**Conventions:**
- `dist(x) = clip((x − C_t)/a_t, −10, 10)`, or 0 if x is undefined.
- `ok` flags are 1/0.
- Undefined `pd` values become 0.5.
- `B24 = 1440 // interval_min` (288 on 5m). The literal 288 below means B24.
- The literal 24 below means `chain_window`/`fvg_lookback`, scaled for the interval as in §5.1.

**A — candle (8):**

| feature | formula |
|---|---|
| `ret` | `(C_t−C_{t−1})/a_{t−1}` (0 at t = 0), clipped to ±10 |
| `body` | `(C−O)/a`, clipped to ±10 |
| `upper_wick` | `(H−max(O,C))/a`, clipped to [0, 10] |
| `lower_wick` | `(min(O,C)−L)/a`, clipped to [0, 10] |
| `range` | `(H−L)/a`, clipped to [0, 10] |
| `vol_regime` | `ln(a/atr_slow)`, clipped to ±3 |
| `filled` | 1 if the bar was forward-filled |
| `spread_atr` | `spread/a`, clipped to [0, 5] (0 if NaN) |

**B — time (11):**
- `tod_sin`, `tod_cos` = sin/cos(2π·minute/1440)
- `dow_sin`, `dow_cos` = sin/cos(2π·dow/7)
- `day_progress = bar_in_day/n_grid`
- 6 window flags `win_<name>`, in WINDOW_NAMES order

**C — HTF (8):** `pd_1h` (clipped to [−1, 2]), `pd_1h_ok`, `pd_4h`, `pd_4h_ok`, `pd_day`, `pd_day_ok`,
`trend_1h`, `trend_4h`.

**D — pools (32):**
- For each of `asia_hi, asia_lo, london_hi, london_lo, nyam_hi, nyam_lo, pdh, pdl`: `_dist`, `_ok` (valid now),
  `_taken`.
- For each of `ltf_hi` (the nearest untaken LTF swing-high pool above C), `ltf_lo` (the nearest below), `htf_hi`
  and `htf_lo`: `_dist`, `_ok`.

**E — events at bar t (19 per side, 38).** Side `s ∈ {up, dn}`:
- `sweep_s`, plus 6 kind flags `sweep_s_<kind>`, `sweep_s_closeback` (÷3), `sweep_s_depth` (clipped to [0, 5])
- `mss_s`, `mss_s_o1`, `mss_s_o2`, `mss_s_o3`, `mss_s_margin` (clipped to [0, 5]), `mss_s_choch`
- `fvg_s`, `fvg_s_size` (clipped to [0, 5]), `fvg_s_disp` (clipped to [0, 10]), `fvg_s_c2body` (clipped to ±10)

All are 0 when no event happened at t.

**F — state (19 per side, 38):**
- `act_s` (an active sweep exists), `act_s_age` (`(t−c)/24`), 6 kind flags, `act_s_depth`, `act_s_ext_dist`
- `mss_s_since_sweep`, `mss_s_bars_since` (`log1p(min(b,288))/log1p(288)`, or 1 if none), `mss_s_lvl_dist`,
  `mss_s_lvl_ok` (the last MSS is within 24 bars)
- `fvgn_s_ok`, `fvgn_s_dist` (to `near`), `fvgn_s_size`, `fvgn_s_age` (`age/24`)
- `chain_s_stage` (stage/3)

**G — shape gates (10):** `chain_event_up`, `chain_event_dn`; then `bias_up_<rule>` for the 4 rules and
`bias_dn_<rule>` for the 4 rules (BIAS_RULES order).

`meta.json` stores the exact ordered name list. Changing any formula or name requires a new `FEATURE_VERSION`
and a rebuild of every dataset.

### 8.2 Level columns (18 float64 per bar, NaN = undefined)

| up side (used by longs) | down side (used by shorts) |
|---|---|
| `up_sweep_ext` | `dn_sweep_ext` |
| `up_fvg_near` | `dn_fvg_near` |
| `up_fvg_mid` | `dn_fvg_mid` |
| `up_fvg_far` | `dn_fvg_far` |
| `up_fvg_c1` | `dn_fvg_c1` |
| `up_mss_lvl` | `dn_mss_lvl` |
| `swing_lo` | `swing_hi` |
| `pool_above_1` | `pool_below_1` |
| `pool_above_2` | `pool_below_2` |

- **`swing_lo`:** the most recent confirmed order-2 swing low with pivot ≥ t−96 and level < C_t.
- **`pool_above_1/2`:** the two nearest distinct untaken, valid pool levels above C_t, drawn from all sources (the
  8 session/day levels and all swing pools).
- `up_mss_lvl` exists only if the last bullish MSS was within 24 bars.
- **Head input** ("LV", 36 dims): for each column, `ok` and `dist`.

### 8.3 Auxiliary targets (labels only, never inputs)
With h = 12 bars:
- `fwd_ret = (C_{t+h}−C_t)/a_t`, clipped to ±10
- `mfe = (max H_{t+1..t+h} − C_t)/a_t`, clipped to [0, 10]
- `mae = (C_t − min L_{t+1..t+h})/a_t`, clipped to [0, 10]

All three are NaN if `t+h` is past the end of the series.

### 8.4 `build_dataset(name)` → `data/datasets/<name>/`
1. **Per symbol:**
   - `prepare_bars(live=False)`
   - `compute_shape`
   - assemble the features, levels and aux targets
2. **Concatenate** the series in universe/file order and write:
   - `ts.npy` (int64), `open/high/low/close/spread/atr.npy` (float64)
   - `filled.npy` (bool), `minute.npy` (int16), `bar_in_day.npy` (int16), `n_grid.npy` (int16)
   - `features.npy` (float32 [N,145]), `levels.npy` (float64 [N,18]), `aux.npy` (float32 [N,3])
   - `days.npy`, a structured array with fields `series` (int16), `label` (int32), `first` (int64 global bar
     index), `n` (int16), `n_grid` (int16), `usable` (bool), `split` (int8: 0 train, 1 val, 2 test),
     `holdout` (bool), `cand_hint` (bool: any `chain_event` that day)
3. **Write `meta.json`:**
   - `name`, `spec`
   - `feature_version`, `feature_names`, `level_names`, `detector` (the DETECTOR dict)
   - `built_utc`, `version`
   - `series`: a list of `{symbol, asset_class, pip_size, lot_size, offset, length, n_days, holdout}`
4. **Errors:** zero usable days, or zero train days → `TGPTError`.
5. **Print a summary:**
   - series count
   - usable days per split
   - events per day (sweeps, MSS, FVG)
   - chain events per day
   - mean missing fraction

`load_dataset(name)` returns an object with `meta`, `days`, and arrays loaded with `mmap_mode="r"`.

### 8.5 Splits, holdout, sampling
- **Day split:** label ≤ `train_end` → train; ≤ `val_end` → val; else test.
- **Holdout:** `holdout = holdout_mod > 0 and int(sha256(symbol).hexdigest(),16) % holdout_mod == 0`. Held-out
  series never train; evaluation reports them as group `unseen`.
- **Training days:** usable, train split, not holdout.
  - **Firm mode samples only days with `cand_hint`.** A day without a chain event yields zero reward for any firm
    policy, so skipping it changes nothing but speed.
  - The `DaySampler(datasets, weights, mode, rng)` picks a dataset by weight, then a day uniformly.
- **Validation subset:** up to `val_days` usable val days per dataset (seen series), chosen once with
  `default_rng(12345)`, all days (not only candidate days).
- **Window for a day:**
  - bars `[first − p, first + n)`, where `p = min(prefix_bars, first − series_offset)`
  - inputs: `x = features[window]` and `asset_id`
  - the day's bar i sits at window position `p + i`
- **Batching:** right-pad to the longest window with zeros. A position mask marks the real bars.

## 9. Trading environment (`env.py`, class `DayEnv`) — one trading day, exact rules

### 9.1 Money and units (everything as a fraction of K internally; K = 1)
- `f_req = size_menu[item]/100`.
- `d0 = |fill − SL_initial|` (price), where `SL_initial` is the chosen stop, or the emergency stop for
  bar/mixed-bar entries.
- **Units per K:** `q = min(f_req/d0, max_leverage/fill)`. The effective risk is `f_eff = q·d0` (≤ f_req).
- **Effective entry:** `e = fill + side·(half + slip_in)`, where:
  - `half = spread_t/2`
  - `slip_in = slippage` for market orders, 0 for limit orders
- **A close of fraction g** (of the initial units) at raw price y:
  - `y_eff = y − side·(half + slip_out)`, with `slip_out = slippage` for stop/hard/market/flatten exits and 0
    for take-profit fills
  - `realized += q·g·side·(y_eff − e) − fee(y, q·g)`, and the entry fill subtracts `fee(fill, q)`, where
    `fee(y, u) = u·((commission_rate + lot_comm_rate)·y + lot_comm_unit)` (DESIGN_lot_commission §3)
  - `φ −= g`, where φ is the open fraction (starts at 1)
- **Open P&L** at price C: `q·φ·side·(C − e)`.
- **Trade R** = `(realized + open P&L)/f_eff`.
- **Gross P&L** (for the break-even cost) is the same computation with zero costs. It is tracked in parallel.

### 9.2 Timing and decision kinds
- A day has bars i = 0..n−1.
- **Decisions are taken at the close of bar i**, for i ≤ n−2. Actions take effect from bar i+1.
- `step(action)`: apply the action → simulate bar i+1 (§9.4) → apply limits (§9.8) → reward (§9.9) → next
  observation.
- **Decision kind at the close of bar i:**

  | situation | kind |
  |---|---|
  | i == n−1 | none (the day ends) |
  | flat with no pending order | `entry` if `entries_allowed` (§9.10) else `none` |
  | a pending order exists | `none` |
  | in a position, management `bar` or `mixed` | `mgmt` on every bar |
  | in a position, management `bracket` | `mgmt` only if a level partially filled during bar i, else `none` |

- On `none`, the env applies the trivial action (do nothing / hold).

### 9.3 Entry action → order (long shown; short mirrors: prices above/below swap, `pool_above` ↔ `pool_below`, `swing_lo` ↔ `swing_hi`)

The action fields are `type` (none/long/short), `entry` (ENTRY_ITEMS), `size`, and then:
- `mixed`: `mode`
- `bracket`, or `mixed` with mode = bracket: `sl`, `slfrac`, `tp`, `tpfrac`

At bar i: `C = C_i`, `a = atr_i`, buffer `b = stop_buffer_atr·a`, minimum distance `ms = min_stop_atr·a`.

**Entry price E** (`E_ref = E`; for a market order `E_ref = C`):

| item | price |
|---|---|
| market | next open |
| fvg_near / fvg_mid / fvg_far | `up_fvg_near/mid/far` |
| mss_retest | `up_mss_lvl` |
| pull_0.25 / 0.5 / 1 | `C − k·a` |

Limit items are available only if defined and `< C`.

**Stop S:**

| item | price |
|---|---|
| sweep | `up_sweep_ext − b` |
| fvg_c1 | `up_fvg_c1 − b` |
| swing | `swing_lo − b` |
| atr_k | `E_ref − k·a` |

Available if defined and `S ≤ E_ref − ms`.

**Target T:**

| item | price |
|---|---|
| r_k | `E_ref + k·(E_ref − S)` |
| pool_1 / pool_2 | `pool_above_1/2` |
| none | no target |

Pools are available if defined and `> E_ref + 0.1·a`.

**Fractions:** `slfrac` ∈ SL_FRACS and `tpfrac` ∈ TP_FRACS. Each is the share of the *current* open size that the
level closes when it fills.

**Pure bar, or mixed with mode = bar:** the stop is the **emergency stop** `E_ref − emergency_stop_atr·a` with
fraction 1.0 and no target.
- In pure `bar` it is fixed (no set/remove actions exist).
- In `mixed` it can later be replaced or removed.

**The order** records `side`, `kind` (market/limit), `E`, `SL (price, frac)`, `TP (price, frac) or None`,
`mode`, `f_req`, `placed_at = i`, the chosen items, and the pieces present (for the log).

### 9.4 Inside bar j = i+1 (strict order; long shown)

**A. Pending order**
1. If j is the last bar of the day: cancel.
2. **Market order:**
   - If `O_j ≤ SL`: cancel (it gapped through the stop).
   - Otherwise fill at `O_j` and process the whole bar with **B and C**.
3. **Limit order at E:**
   - If `O_j ≤ SL`: cancel.
   - Else if `L_j ≤ E`: fill at **E** (conservative), then process **B only** (adverse levels) for the rest of this
     bar.
   - Else if `j − placed_at ≥ order_ttl_bars`: cancel.
4. **At the fill:**
   - compute `d0`, `q`, `f_eff`, `e` and the hard stop (§9.6)
   - `trades_today += 1`
   - store `initial_sl`

**M. Pending management market action** (close X%, from the decision at bar i): execute at `O_j` as a market exit
before B.

**B. Adverse levels** (stop and hard stop):
1. **Gap at the open:**
   - If `O_j ≤ hard`: close everything at `O_j`.
   - Else if an SL exists and `O_j ≤ SL`: fill the SL at `O_j` for `slfrac` of φ, recompute the hard stop, and if
     anything remains with `O_j ≤ hard`, close everything at `O_j`.
2. **Otherwise, inside the bar:**
   - If an SL exists and `L_j ≤ SL`: fill the SL at SL for `slfrac` of φ, recompute the hard stop, and if anything
     remains with `L_j ≤ hard`, close everything at hard.
   - Else if there is no SL and `L_j ≤ hard`: close everything at hard.
3. A filled SL is consumed (set to None).

**C. Favorable level:** only if **no** adverse fill happened in this bar and B was not entry-restricted. If a TP
exists and `H_j ≥ TP`: fill the TP at TP for `tpfrac` of φ. The TP is consumed.

**After the fills:**
- A level fill that leaves φ > 1e-9 sets `event = True`.
- If φ ≤ 1e-9, the trade closes: log it and clear the position.

### 9.5 Management actions (decided at the close of bar i, long shown)
- **Types** (MGMT_TYPES):

  | type | effect |
  |---|---|
  | `hold` | nothing |
  | `close_25`, `close_50`, `close_100` | market close of that share of φ at `O_{i+1}` (step M) |
  | `set_levels` | replace SL and TP with new ones (the stop's price & frac, the target's price & frac) |
  | `remove_levels` | SL = TP = None (only the hard stop remains) |

- **Allowed types per management:**
  - `bar`: hold and close_25/50/100
  - `bracket` (at an event): close_100 and set_levels
  - `mixed`: all six; remove_levels only if an SL or TP exists
- **New stop** (MSL_ITEMS):

  | item | price |
  |---|---|
  | keep | the current SL (needs one) |
  | breakeven | the fill price |
  | swing | `swing_lo − b` |
  | trail_k | `C − k·a` |
  | initial | `initial_sl` |

  Available if defined, `≤ C − ms` and `> hard`.
- **New target** (MTP_ITEMS):

  | item | price |
  |---|---|
  | keep | the current TP (needs one) |
  | r_k | `fill + k·d0` |
  | pool_k | `pool_above_k` |
  | none | no target |

  Available if defined and `≥ C + ms`.
- **`set_levels` must produce an SL.** If no stop item is available, the only allowed type is close_100.
- **State.** Mixed sets `mode = bracket` after set_levels and `mode = bar` after remove_levels. Bracket is always
  in bracket mode; bar is always in bar mode.

### 9.6 Hard stop (risk ceiling)
- `hard = e + side·(−M·f_eff − realized)/(q·φ)`, with `M = risk_budget_mult`.
- It is recomputed after every partial fill.
- Meaning: if the rest of the position exits at `hard`, the trade's total loss is `M·f_eff` (exit costs and gaps
  can add a little more).
- Initially `hard ≈ e − M·d0`.

### 9.7 Costs
- `spread_t`: `spread[t]` from the data if `spread_from_data` and finite, else `spread_pips·pip_size`.
- `slippage = slippage_pips·pip_size`.
- `commission_rate` is a fraction of notional per fill.
- All are 0 by default. A model spec `costs` dict overrides the dataset's.
- `commission_per_lot` is money per lot per fill in `commission_currency`, converted to the price currency by
  `lot_commission_terms` (DESIGN_lot_commission §3.2).
- Dataset costs are read from the dataset YAML when training starts; a `-final` model reuses its parent's costs.

### 9.8 Day limits and end of day (after B/C of each bar j)
- **Daily loss limit.** If the mark-to-market day P&L `P_j ≤ −daily_loss_limit/100`:
  - close everything at `C_j` (a market exit with slippage)
  - cancel any pending order
  - `blocked = True`
- **End of day.** If j == n−1: close everything at `C_j` (a market exit) and cancel any pending order.
- `max_trades_per_day` counts fills.

### 9.9 Mark-to-market, utility, reward
- `P_j` = the realized P&L of all of today's closed trades + the open trade's `realized + q·φ·side·(C_j − e)`.
- **Utility:**
  - `u(P) = (100/L)·ln(max(1 + L·P, 1e-3))` with L = caution
  - if `L < 1e-9`: `u(P) = 100·P`
- **Reward of bar j:** `r_j = u(P_j) − u(P_{j−1})`, with `P_{−1} = 0`.
- Over the day the rewards telescope to `u(P_day)`, measured in "% of K" units.
- Info returns `P_j` and the per-bar gross P&L.

### 9.10 Masks (all boolean; at least one option is always true)
- **`entries_allowed`** requires all of:
  - not `blocked`
  - `trades_today < max_trades_per_day`
  - `i ≤ n−1−no_entry_last_bars`
  - flat, with no pending order
- **`type` mask:**
  - `none` is always allowed
  - `long` needs `entries_allowed ∧ (shape == flexible ∨ cand_up[i])`; `short` mirrors it
- **Per side:**
  - `entry[8]` (§9.3 availability; market is always available)
  - `size[nS]` (all true), `mode[2]` (all true)
  - `sl[8,9]`: row = entry item, by §9.3 with that item's E_ref; the row is all-false for unavailable entry items
  - `slfrac[2]` (all true)
  - `tp[8,9]`: row = entry item. The r-items and `none` are always true; pools follow §9.3.
  - `tpfrac[3]` (all true)
  - **Rule:** an entry item is masked off if its `sl` row has no true value and levels are required.
- **Management:** `mtype[6]` (§9.5), `msl[8]`, `mslfrac[2]`, `mtp[8]`, `mtpfrac[3]`.
- For kinds where they are unused, masks are all-true placeholders.

### 9.11 Position features (21, head input)

| # | feature | definition |
|---|---|---|
| 1 | `side` | −1 / 0 / +1 |
| 2 | `has_pending` | |
| 3 | `pending_side` | |
| 4 | `φ` | open fraction |
| 5 | `trade_R` | clipped to ±10 |
| 6 | `realized_R` | clipped to ±10 |
| 7 | `bars_in_trade/48` | clipped to [0, 6] |
| 8 | `sl_dist` | `(SL−C)/a`, clipped to ±10; 0 if none |
| 9 | `has_sl` | |
| 10 | `tp_dist` | |
| 11 | `has_tp` | |
| 12 | `hard_dist` | |
| 13 | `entry_dist` | `(fill−C)/a` |
| 14 | `mode_bracket` | |
| 15 | `day_pnl` | `100·P/daily_loss_limit`, clipped to ±3 |
| 16 | `trades_today/max_trades` | |
| 17 | `entries_allowed` | |
| 18 | `size_norm` | `100·f_eff/max(size_menu)` |
| 19 | `cand_up` | |
| 20 | `cand_dn` | |
| 21 | `cost_atr` | (spread + 2·slippage + 2·commission per unit at C)/a, clipped to [0, 5]; 0 with costs off |

Fields that do not apply are 0.

### 9.12 Trade log (one row per trade)

| group | fields |
|---|---|
| identity and timing | `series`, `symbol`, `day`, `side`, `decision_bar`, `fill_bar`, `exit_bar`, `fill_time` (UTC ISO) |
| choices | `entry_item`, `size_pct`, `f_eff_pct`, `sl_item`, `slfrac`, `tp_item`, `tpfrac`, `mode` |
| prices | `fill`, `e`, `d0` |
| exits | `exits` (JSON list of `{bar, price, frac, reason ∈ sl/tp/hard/market/daily_limit/day_end}`) |
| result | `R`, `pnl_pct` (100·P&L), `gross_pnl_pct`, `commission_pct`, `q`, `hold_bars` |
| pieces at the decision bar | `in_window` (any of the 6), `windows` (names), `bias_any`, `sweep`, `sweep_kinds`, `mss` (last MSS within 24 bars on the side), `fvg` (nearest FVG ok on the side), `chain_stage`, `firm_candidate` |

## 10. Policy network (`policy.py`)

**Encoder.** Port `apply_rope`, `Attention` (without the KV cache) and `Block` from `marketgpt/model.py`.
- `inp = Linear(145, d)`, `E_ac = Embedding(7, d)`.
- `x = inp(features) + E_ac(asset)[:,None]` → dropout → n_layer Blocks (causal SDPA, RoPE with positions
  0..T−1) → `ln_f` → `h[B,T,d]`.
- Weight init as in MarketGPT: N(0, 0.02); `attn.proj`/`mlp.2` use 0.02/√(2·n_layer); zero biases.

**Trunk.** `z = GELU(Lin(dh,dh)(GELU(Lin(d+20+36, dh)(cat[h_t, pos[:20], lv]) + cost_in(pos[20]))))`, where
`cost_in` is a `ZeroLinear(1, dh)`: weight created as zeros, created last (DESIGN_lot_commission §4).

**Heads** (Linear on z unless noted; side `s ∈ {long, short}` has its own copy):

| head | outputs | extra input |
|---|---|---|
| `type` | 3 | |
| `value` | 1 | |
| `entry_s` | 8 | |
| `size_s` | nS | |
| `mode_s` | 2 | |
| `sl_s` | 9 | onehot(entry, 8) |
| `slfrac_s` | 2 | |
| `tp_s` | 9 | onehot(entry, 8) ⊕ onehot(sl, 9) |
| `tpfrac_s` | 3 | |
| `mtype` | 6 | |
| `msl` | 8 | |
| `mslfrac` | 2 | |
| `mtp` | 8 | onehot(msl, 8) |
| `mtpfrac` | 3 | |
| `aux` | 3 | **on h** (not z) |

Every model has every head, so `init_from` works across management types.

**Masked categorical:** `logits.float().masked_fill(~mask, -1e9)`.

**Active heads** (the rest are −1 in the action vector):
- kind `entry`: `type`. If type ∈ {long, short}: `entry_s`, `size_s`, plus `mode_s` if management is mixed, plus
  `sl_s`, `slfrac_s`, `tp_s`, `tpfrac_s` if levels are required (bracket, or mixed with mode = bracket).
- kind `mgmt`: `mtype`. If it is set_levels: `msl`, `mslfrac`, `mtp`, `mtpfrac`.

**Sampling order:**
- entry: type → entry → size → mode → sl (with the sampled entry's mask row) → slfrac → tp (mask row of the
  entry) → tpfrac
- mgmt: mtype → msl → mslfrac → mtp → mtpfrac

**`log_prob(action)`** = the sum over active heads. **`entropy`** = the sum of active heads' entropies (each
conditional head given the stored parent choices). **Greedy** = argmax at each step, in the same order.

**API:**
- `encode(x, asset_id, pad_mask) -> h`
- `act(h_rows, pos, lv, masks, kinds, greedy, generator) -> (actions[n,13], logp[n], value[n])`
- `evaluate_actions(h_rows, pos, lv, masks, kinds, actions) -> (logp, entropy, value)`
- `aux(h) -> [.,3]`

## 11. Baseline policies (`baselines.py`)

All policies share one interface:

```python
prepare(days, ds) -> None
act(rows: list[(env, obs)]) -> np.ndarray[n, 13]
```

`obs` exposes the bar index, features, levels, masks and position state. The neural policy is one implementation
of this interface.

### 11.1 Textbook Rule-Set A
**Textbook candidate at bar i**, for side s; all of:
- `cand_s[i]`
- the window is one of `ny_am_kz`, `ny_sb_am`, `ny_sb_pm`
- bias: `pd_1h_ok` and `pd_1h < 0.5` (long) / `> 0.5` (short)
- the active sweep kinds include `asia` or `ltf_swing`
- the `fvg_near` entry is available

If both sides qualify, do nothing.

**Entry:** `fvg_near`; size = the menu item closest to 1%.

**Stop:** `sweep` (else `fvg_c1`; if neither is available, skip).

**Target:**
- `pool_1` if available and `pool_1 − E ≥ 2·(E − S)`; else `r2`
- fractions 1.0 / 1.0

**Per management:**
- `bracket`: as above. Management decisions never arise, because fills are full.
- `mixed`: mode = bracket, then `hold` on every bar.
- `bar`:
  - At entry, remember the textbook stop S and target T computed as above. The trade itself carries the emergency
    stop.
  - Each bar: `close_100` if `C ≤ S` or `C ≥ T` (long; the short side mirrors), else `hold`.

### 11.2 Random trader (seeded)
- **Entry rate.** `p` = the model's entries ÷ the model's entry opportunities on the same split, where an
  opportunity is a decision of kind `entry` with long or short allowed.
- **At each opportunity,** enter with probability p:
  - side: firm → the candidate side (random if both); flexible → uniform
  - every active head: uniform over its allowed options
- **Management:**
  - `bar`: `close_100` with probability 1/24 per bar, else hold
  - `bracket` events: uniform over the allowed types and items
  - `mixed`: hold with probability 0.9, else uniform over the other allowed types and items
- Run it with seeds 0..19.

### 11.3 Do nothing
Always `type = none` / `hold`. The P&L is 0 by definition; it is reported as the zero line.

## 12. Training (`ppo.py`, `train.py`)

### 12.1 Setup
1. Resolve the specs and load the datasets. They must share the feature version, the interval, and the
   window/pool names.
2. Pick the device: `auto` = cuda > mps > cpu (`resolve_device`, ported). Call
   `torch.set_num_threads(os.cpu_count())`.
3. Seed: `torch.manual_seed(seed)` and `rng = np.random.default_rng(seed)`.
4. `models/<name>/` must not exist unless `--resume` or `--overwrite` is given (`_prepare_dir`, ported).
5. If `init_from` is set, load that model's `best.pt` weights (after the compatibility check).

### 12.2 Stage 1 — pre-training (auxiliary prediction)
- Run `pretrain_steps` steps.
- Each step: sample `days_per_iter` train days (all days, any mode), encode them, and compute the aux head on all
  real positions.
- Loss: the mean `smooth_l1(beta=1)` over non-NaN targets.
- AdamW at constant `lr` (decay on params with dim ≥ 2; betas, eps 1e-8). Clip the gradient at `grad_clip`.

### 12.3 Stage 2 — warm start (imitate the textbook)
- **Collect demonstrations.** Run the textbook policy (§11.1) through `DayEnv` on `bc_days` training days, using
  the sampler for this model's shape.
- Store every decision row: day, bar, kind, pos, lv, masks, action.
- **Train** for `bc_steps` steps. Each step takes a minibatch of `days_per_iter` demo days.
  - Loss: `−Σ_rows w·log_prob(action) / Σ w`, with `w = bc_entry_weight` for rows whose action is not trivial
    (type ≠ none, or mtype ≠ hold) and 1 otherwise.
  - Add `aux_coef·aux_loss`.

### 12.4 Stage 3 — PPO
For `it` in 0..iters−1:
1. **Learning rate.** `lr_at(it)` (ported warmup+cosine over iterations: `warmup_iters`, `iters`,
   `min_lr_ratio`).
2. **Entropy coefficient.** It decays linearly from `entropy_start` to `entropy_end`.
3. **Rollout** (no grad).
   1. Sample `days_per_iter` days and build their windows.
   2. `h = encode(...)`.
   3. Make one `DayEnv` per day and step all envs in lockstep over bar index i.
   4. At each i, gather the rows that need a decision and call `act(..., greedy=False)` in one batch. The
      generator is seeded with `seed*100003 + it`.
   5. Step every env.
   6. Store per decision row: `day_row`, `bar`, `kind`, `pos`, `lv`, `masks`, `action`, `logp`, `value`.
   7. Rewards: each decision row's reward is the sum of `r_j` from its bar+1 to the next decision's bar (the
      last one runs to the end of the day).
   8. Doing nothing (DESIGN_do_nothing §3): when `do_nothing` is `punished`, the last decision row of every day
      with at least one entry decision but no trade gets the punishment subtracted from its reward. The punishment
      is `do_nothing_punishment`, times `max(0, 1 − it/max(1, (iters−1)/2))` when `do_nothing_fade` is true (0 from
      the halfway point on).
4. **GAE** per day over its decision rows, with γ = 1:
   - `δ_k = R_k + V_{k+1} − V_k` (V = 0 after the last row)
   - `A_k = δ_k + λ·A_{k+1}`
   - `G_k = A_k + V_k`
   - Normalise A over the rollout: `(A−mean)/max(std,1e-8)`.
   - If the rollout has zero decision rows, skip the update.
5. **Update.** For each of `ppo_epochs` epochs:
   - Split the days into `minibatches` groups. For each group:
     - re-encode its windows (with grad) and evaluate the stored actions
     - `ratio = exp(logp_new − logp_old)`
     - `L_pi = −mean(min(ratio·A, clip(ratio, 1−clip, 1+clip)·A))`
     - `L_v = 0.5·mean((V_new − G)²)`
     - `L_ent = −mean(entropy)`
     - `L_aux` (§12.2) on the group's windows
     - `loss = L_pi + value_coef·L_v + ent_coef·L_ent + aux_coef·L_aux` → backward → clip → step
   - After each epoch: `approx_kl = mean(logp_old − logp_new)` over all rows. If it exceeds 1.5·target_kl, stop
     the epochs.
6. **Evaluate** every `eval_every` iterations and at the last iteration.
   - Greedy backtest (§13.1) on the validation subset, all days, without the kill switch.
   - `val_utility = Σ_d w_d · mean daily u(P_day)`.
   - Append a row to `train_log.csv` with: `iter`, `stage`, `lr`, `train_utility` (the rollout's mean daily
     utility), `val_utility`, `val_pnl` (mean daily %K), `val_trades_per_day`, `policy_loss`, `value_loss`,
     `entropy`, `approx_kl`, `aux_loss`, `elapsed_s`, `train_idle_share` (the share of the rollout's days with a
     chance to trade on which no trade opened) and `punishment` (the punishment used in that iteration).
   - If `val_utility > best + 1e-4`: save `best.pt` and reset `bad`; else `bad += 1`.
   - Save `last.pt`. Stop when `bad ≥ patience`.

### 12.5 Checkpoints and card
- **`best.pt`** contains:
  - `model_state`, `arch`, `model_spec`, `trading` (resolved), `costs` (resolved per dataset), `n_pos`
  - `feature_version`, `feature_names`, `detector`
  - `datasets`: `[{name, weight, spec (full dict), symbols: {symbol: [asset_class, pip_size, lot_size]}}]`
  - `iter`, `best_val_utility`
- **`last.pt`** has the same, plus `optimizer_state`, `stage`, `stage_step`, `bad`, `best`, `best_iter`,
  `np_rng_state` and `torch_rng_state`.
- **`--resume`** continues from the saved stage and step.
- Loading a checkpoint whose `n_pos` differs from `N_POS` raises `TGPTError` (retrain).
- Load with `weights_only=False`: local, trusted files only.
- **After training:**
  1. Reload `best.pt`.
  2. Compute the textbook policy's `val_utility` on the same validation subset.
  3. Write `model_card.json` with: `name`, `created_utc`, `version`, `preset`, `arch`, `n_params`,
     `feature_version`, `shape`, `management`, `trading`, `costs`, `init_from`, `final`, `parent`,
     `datasets [{name, weight, n_series, n_train_days}]`, and
     `training {pretrain_steps, bc_steps, iters_run, best_iter, best_val_utility, textbook_val_utility, donothing_val_utility: 0.0, wall_time_s, device, do_nothing, do_nothing_punishment, do_nothing_fade}`.
     `eval: {}` is filled later.
  4. Write `training_curves.png`: validation utility and train utility against the iteration, with zero and
     textbook reference lines.
- **The card states it plainly** when `best_val_utility ≤ 0`: "did not beat doing nothing on validation".

### 12.6 Final model (`train --model M --final`)
- Needs `models/M/model_card.json`.
- Retrains **from scratch** as `M-final`:
  - train + val days
  - the same arch, spec and seed
  - pre-training and warm start as usual
  - PPO for `max(1, best_iter)` iterations, with no validation and no early stopping
- `best.pt` = the final weights. The card records `final: true`, `parent: M` and `trained_through` (the last
  label).
- `evaluate` refuses final models: "final models have no out-of-sample data; evaluate the parent".

## 13. Backtest and evaluation

### 13.1 `run_backtest(policy, ds, day_rows, cfg, greedy=True, kill_switch=True) -> BacktestResult`
1. Process the days in batches of 64.
   - The neural policy encodes the windows once per batch.
   - Envs step in lockstep, as in a rollout.
2. Outputs:
   - `daily`: a DataFrame with `series`, `symbol`, `label`, `pnl_pct`, `gross_pnl_pct`, `utility`, `n_trades`,
     `traded`
   - `trades`: the §9.12 log
   - `opportunities`: the number of entry decisions with a side allowed
3. **Kill switch** (post hoc, per series in label order):
   - `equity = cumsum(pnl_pct)`.
   - From the first day after equity ≤ −`max_drawdown_stop`, the series is "stopped": later days get
     `pnl_pct = 0` and the flag `stopped`.
   - This is exact because sizing uses the fixed K and days are independent.

### 13.2 Metrics (`metrics.py`)

Daily metrics:
- `n_days`
- `total_pnl_pct` (sum), `mean_daily_pct`
- `sharpe = mean/std·√252` (0 if std = 0)
- `max_dd_pct`: the worst peak-to-trough of cumulative P&L per series; the pooled value is the max over series
- `pct_days_traded`, `mean_daily_utility`

Trade metrics:
- `n_trades`, `trades_per_week = n_trades/(n_days/5)`
- `win_rate` (R > 0) with `wilson` (ported)
- `avg_R`, `median_R`
- `profit_factor = Σ positive pnl / |Σ negative pnl|` (99 if there are no losses; 0 if there are no trades)
- `avg_hold_bars`, `partial_close_rate`, `avg_size_pct`

**Break-even cost (pips), per series:**
- `c* = Σ gross_pnl_i / Σ q_i`, where q is the units per K (a full round trip of all units costs `q·c`).
- Report `c*/pip_size` and the median over series.

**Block bootstrap:**
- `block_bootstrap_ci(daily, stat=mean, block=5, n=2000, seed=0)`.
- Resample blocks of 5 consecutive days within each series, keeping each series' day count.
- The 2.5–97.5 percentiles of the pooled mean daily `pnl_pct` give the 95% range.
- `paired_diff_ci(model, baseline)` works the same way on the day-aligned difference.

**Random baseline:**
- `random_percentile` = the share of the 20 random runs' `total_pnl_pct` that is below the model's.
- `random_median` = the median of those runs.

### 13.3 `evaluate_model(name, split)` → `models/<name>/eval/<split>/`
- **For each dataset × group (seen/unseen; empty groups are "n/a"):**
  - backtest the model (greedy), the textbook, the 20 random seeds and do nothing on all usable days of the
    split
  - compute the metrics, the bootstrap ranges and the realisation statistics
- **Realisation statistics:**
  - distribution of chosen entry, stop and target items, fractions, sizes, modes and management types
  - share of trades per window and per swept pool kind
  - bias readings at entry
  - **piece presence** (session, bias, sweep, MSS, FVG, full chain) across trades vs across all opportunities.
    This is how the user sees which pieces a flexible model kept.
- **Files:**
  - `metrics.json` (nested dataset → group → policy)
  - `trades.csv`, `daily.csv` (model)
  - `report.md`
  - charts (§13.5)
- **The card** gets `eval[split][dataset][group] = {total_pnl_pct, ci_lo, ci_hi, trades_per_week, win_rate, max_dd_pct, textbook_total_pnl_pct, random_percentile, break_even_pips}`.

### 13.4 `report.md` (plain English; fixed templates filled from metrics)

Under the header, after the shape, management and costs line: *"Learning: {text}"*, which says whether doing
nothing was free or punished while the model learned (DESIGN_do_nothing §5).

Required sentences, per dataset/group:
- *"Over {n_days} trading days ({first}–{last}) the model made {total:+.1f}% of your starting capital
  ({money:+,.0f} on {capital:,.0f}). The 95% range is {lo:+.2f}% to {hi:+.2f}% per day on average:
  {verdict}."*
  - The verdict is one of:
    - "convincingly positive" (lo > 0)
    - "convincingly negative" (hi < 0)
    - "we cannot tell it apart from luck"
- *"It traded {tpw:.1f} times per week; {win:.0f} out of 100 trades were winners (95% range {wlo:.0f}–{whi:.0f})."*
- *"The textbook Rule-Set A made {tb:+.1f}% on the same days; doing nothing makes 0%."*
- *"Against 20 random traders who took the same number of trades, the model beat {pct:.0f}% of them."*
- *"Its worst drop from a peak was {dd:.1f}% of capital."*
- *"Costs used: {costs}. The average trade earned {be:.2f} pips before costs, so a round-trip cost above
  {be:.2f} pips would erase the profit."*
- When the average trade lost money before costs: *"Even before costs the average trade lost {x:.2f} pips, so there
  was no profit for costs to erase."*
- With costs on and at least one trade: *"Before costs the model made {gross:+.1f}%; costs took {cost:.1f}% of
  capital, of which commission {comm:.1f}%. A round trip cost {c:.2f} pips on average (commission {m:.2f} pips)."*
- **Realisation:** *"Most used entry: {item} ({p}%). Most used stop: … Most used target: … Most traded window: …
  Most swept pool: …"*
- **Flexible only:** a table of piece presence (trades vs all opportunities), plus the sentence *"Pieces the model
  kept (present in ≥ 80% of its trades): …; pieces it dropped: …"*
- **Footer:** *"Backtests on past data. Not financial advice."*

### 13.5 Charts (`plots.py`)
Load the `dataviz` skill before writing this file. Reuse the MarketGPT palette helpers.

| file | content |
|---|---|
| `equity.png` | cumulative %K: model, textbook, random median, zero line |
| `r_hist.png` | the trades' R distribution |
| `monthly.png` | P&L per month (bars) |
| `realization.png` | horizontal bars of item usage |
| `pieces.png` | flexible only: piece presence |
| `trade_1..6.png` | 6 random trades (seed 0). Each shows the day's candles with the sweep extreme, the FVG box, the MSS level, the entry, the stops and targets over time, and the exits |

## 14. Signals and replay (`signal.py`)

### 14.1 `tgpt signal --model M --csv FILE [--position POS.json] [--drop-last] [--format F --tz TZ] [--capital K]`
1. **Load** `best.pt`. Dataset 0's spec gives the calendar, windows and pools. Its `csv_format`/`data_tz` apply
   unless `--format`/`--tz` are given.
2. **Parse** the CSV (§6.3a), take the symbol from the file name, and run `prepare_bars(live=True)`.
   - `--drop-last` removes the newest row (a still-forming bar).
   - At least 6 trading days of bars are required, else error ("need ≥ 6 days for previous-day and 4h context").
3. **Compute** `compute_shape` and the features/levels on the whole file. The decision bar is the last bar.
   - If that bar is the last bar of its day: print "day is over: no new signal".
4. **Position state:**
   - Without `--position`, the state is flat.
   - Otherwise read `{"side","fill","d0","size_pct","open_fraction","realized_R","stop":{"price","frac"}|null,"target":{...}|null,"mode","fill_time"}`.
   - Build the env state from it; `bars_in_trade` comes from `fill_time`. `trades_today` and the day P&L come
     from optional fields (default 0).
5. **Decide:** the greedy action for the decision kind.
   - Flat: `entry`.
   - In a position, bar/mixed models: `mgmt`.
   - In a position, bracket models: `mgmt` only if the position file has `"event": true` (a stop or target just
     partially filled). Otherwise print `HOLD (stop and target stay)`.
6. **Print one block:**

   ```
   trading_gpt_v0 signal — model M — EURUSD — bar closed 2026-10-01 10:35 ET
   LONG: buy limit 1.08421 (valid until 11:05 ET), risk 0.50% of K = $50 → 41,700 units (0.42 lots)
         stop 1.08301 (closes 100%), target 1.08661 (closes 50%)
   Shape: window ny_am_kz · bias pd_1h=0.31 · swept london_low · MSS (order 2) · FVG 1.08421–1.08390
   ```

   Or one of: `DO NOTHING (no setup)` / `DO NOTHING (setup seen, model passes)` / `HOLD` / `CLOSE 50% at market`
   / `MOVE STOP to …, TARGET to …` / `REMOVE stop and target (hard stop stays at …)`.
7. **Write** `signals/<model>/<symbol>_<UTC bar time>.json` (the action fields, prices, units and pieces).
8. **Footer:** "Not financial advice."

### 14.2 `tgpt replay --model M --csv FILE [--from D] [--to D] [--format --tz] [--out DIR]`
1. Parse the file as above, with `prepare_bars(live=False)`.
2. Run a greedy backtest over the usable days in the date range.
3. Write to `runs/<model>/<stem>/` (or `--out`):
   - `signals.csv`: every decision bar, with its time, kind and readable action
   - `trades.csv`, `daily.csv`
   - `equity.png`
   - `summary.txt` (the §13.4 headline sentences, without the baselines)

## 15. CLI and registry

### 15.1 CLI (`cli.py`, argparse; ported error handling `main(argv)`)

| command | behaviour |
|---|---|
| `data import --dataset D [--force]` | §6.3; skips symbols whose raw file exists unless `--force` |
| `data build --dataset D` | §8.4 (overwrites) |
| `data info --dataset D` | prints the §8.4 summary from `meta.json` |
| `new-dataset --name --source --csv-dir/--universe --format --tz --train-end --val-end [--interval]` | writes `configs/datasets/<name>.yaml` |
| `new-model --name --datasets "a:1,b:0.5" --preset P [--shape firm\|flexible] [--management bar\|bracket\|mixed] [--do-nothing free\|punished] [--init-from M]` | writes `configs/models/<name>.yaml` |
| `train --model M [--resume\|--overwrite] [--final] [--iters N] [--device D]` | §12 |
| `evaluate --model M [--split val\|test]` (default test) | §13.3 |
| `signal …` / `replay …` | §14 |
| `compare --models a,b,c [--split test]` | table from the cards' `eval` (§13.3 fields) plus a "doing nothing" column; also writes `runs/compare_<split>.md` |
| `models list` | name, final, shape, management, do_nothing, datasets, preset, params, best_iter, val_utility, test total %K [ci], trades/wk, created |
| `pipeline --model M[,M2,…] [--final] [--overwrite]` | per model: import if a dataset's raw dir is missing or empty → build if missing → train → evaluate val → evaluate test → [final] |

### 15.2 Registry (`registry.py`, ported)
`model_dir`, `save_checkpoint` (atomic), `load_checkpoint`, `load_policy(name, device) -> (policy, ckpt)`,
`read_card`, `write_card`, `list_models`, `card_summary_row`.

## 16. Tests (pytest; fast tests < 90 s total on CPU, no network)

**`conftest.py`**
- Fixture `workdir`: `monkeypatch.chdir(tmp_path)` and write the YAMLs.
- `SYN_SMALL`: synthetic, `n_series=2`, `n_days=15`, start 2021-01-04, plant enabled, split train_end 2021-01-15,
  val_end 2021-01-19.
- Helper `make_bars(rows)`: builds `Bars` from a small hand list of (ET time, O, H, L, C) on the FX calendar.

**`test_tg_time.py`**
- 2024-01-08 07:00 ET = 12:00 UTC; 2024-03-11 07:00 ET = 11:00 UTC.
- Sunday 18:00 ET → Monday label; Monday 17:00 → Tuesday label.
- An FX day has 288 grid bars; a 23-hour futures calendar has 276.
- `ny_plus_7` and `UTC-05:00` conversions on known stamps.
- Last-bar-of-window detection.

**`test_tg_sources.py`**
- Parsing: histdata (`20240102 170000;…`), metatrader (with spread scaling), dukascopy, and generic (date+time
  columns, numeric epoch).
- The `symbol_regex` concatenation of two yearly files.
- Binance parser fixtures: a ms and a µs open_time, and a skipped header (ported cases).
- Synthetic: deterministic per seed; prices > 0; high ≥ max(open, close); 288 bars per day; `plant_drift` is
  nonzero only after a trigger bar inside the window.

**`test_tg_cleaning.py`**
- dedup (last wins); OHLC repair
- 1m→5m resample values
- forward-fill flags and values
- days with 30% missing → `usable=False`
- live mode does not fill past the last real bar
- a holiday with no data is skipped

**`test_tg_detectors.py`** (hand-built sequences; each assertion names the exact bar index)
- order-1/2 pivots are confirmed exactly k bars later; plateaus follow the `>`/`≥` rule
- bullish and bearish FVG formation, near/far/c1 values, touched removal
- sweep: breach and closeback in the same bar (closeback 1), in 3 bars (3), and none in 3 → dropped
- the pool is taken after the first breach (no second sweep)
- MSS fires on the first close above an unbroken order-2 swing high, once; `choch` flag
- the London pool is valid from the bar after 05:00 ET, not before
- an HTF 1h bar completes at the 5m bar ending on the hour; pd and trend values
- `chain_event_up` fires on the bar where stage 3 is first reached and on later piece events, not on others

**`test_tg_causality.py`** (the look-ahead guard)
- `SYN_SMALL` series → `prepare_bars(live=True)` + `compute_shape` + features/levels on the full data and on the
  data truncated at 5 random cut bars.
- For every bar < cut: features, levels, chain events and bias flags are **bit-identical**.

**`test_tg_env.py`** (scripted 1-day bar paths; exact numbers)
- a market entry fills at the next open
- a limit entry fills at E only when low ≤ E, expires after the TTL, and cancels when the open gaps through the
  stop
- a limit fill and a stop in the same bar → stopped (adverse only in the fill bar)
- stop and target both inside one bar → the stop wins; the target is untouched in that bar
- TP 50% partial, then a `set_levels` breakeven stop → the second exit at breakeven; realized R matches
- SL frac 0.5: the hard stop is recomputed and caps the total loss at 1.5·f_eff (exact value)
- `close_50` executes at the next open
- daily loss limit flattens and blocks entries
- the end of the day flattens at the last close
- leverage cap reduces `f_eff`
- costs: spread, slippage and commission change the P&L by the exact formula; gross P&L is unchanged
- rewards sum to `u(P_day)` (telescoping)
- firm masks allow entries only on `cand` bars; flexible masks allow any bar
- bracket asks for a decision only after a partial fill; bar and mixed ask every bar
- pure bar has no set/remove; mixed `remove_levels` leaves only the hard stop

**`test_tg_policy.py`** (tiny)
- shapes
- a sampled action never violates its masks over 2000 random-mask draws
- `log_prob` = the sum of active heads, recomputed by `evaluate_actions`
- greedy is deterministic
- encoder causality: perturbing position j leaves h < j unchanged (atol 1e-6)
- right-padding invariance (atol 1e-5)

**`test_tg_ppo.py`**
- GAE on a hand example: rewards [1,0,2], values [0.5,0.2,1.0], λ = 0.95 → the exact expected advantages
- 2 PPO iterations, 5 BC steps and 5 pre-training steps on `SYN_SMALL` run without error and write
  `train_log.csv`, `best.pt` and `model_card.json`. Use a tiny `flexible` + `bracket` model, so every day is
  eligible.
- A firm model whose training days contain no chain event raises
  `TGPTError("no firm candidates in training days")`.

**`test_tg_baselines.py`**
- textbook entries happen only on textbook candidates and use `fvg_near` / `sweep`, with the target rule
- the random trader respects masks and is seeded
- do nothing makes 0

**`test_tg_metrics.py`**
- `wilson(50,100) ≈ (0.404, 0.596)`
- `max_dd`
- profit factor edge cases
- break-even cost on a hand example
- the bootstrap CI of a constant series = that constant

**`test_tg_end_to_end.py`** (`@pytest.mark.slow`; run with `python -m pytest -m slow`; ~10–15 min)
Run in a temp dir: import + build `synthetic_fx` and `synthetic_noedge`.
1. **Learns a planted edge.** Train `syn_firm_bracket` (tiny, 300 iterations), then `evaluate --split test`:
   - the seen group's bootstrap `ci_lo > 0` (mean daily P&L)
   - `total_pnl_pct > random_median`
   - every model trade has `firm_candidate == True`
2. **No phantom profit.** Train `syn_noedge_bracket` (tiny, 150 iterations) on `synthetic_noedge`, then
   evaluate the test split: `ci_lo ≤ 0`. A significant profit on pure noise means look-ahead leakage.
3. **Smoke.** `syn_firm_bar`, `syn_firm_mixed` and `syn_flex_bracket` (5 iterations each) train, evaluate,
   `replay` and `signal` without error, and every output file exists.

**Rule for the implementer:** never loosen a threshold or skip a test. If test 1 fails:
1. Raise iterations to 600.
2. If it still fails, raise the plant strength from 0.3 to 0.45.
3. If it still fails, there is a bug: debug the env fills, the features and the masks. Do not tune around it.

## 17. Implementation milestones (commit after each with fast tests green; push at the end of each)

| milestone | contents |
|---|---|
| **T0** (this approval) | `trading_gpt_v0/docs/DESIGN.md` = this file; commit; push; stop |
| **T1** | `pyproject.toml`, `.gitignore`, the package skeleton, `constants.py`, `config.py` (strict, presets, defaults), all `configs/` (Appendix A), `timeutil.py` + `test_tg_time`. Then `cd trading_gpt_v0 && pip install -e ".[dev]"` |
| **T2** | `sources/*` (csv formats, ported binance, synthetic), `cleaning.py` + `test_tg_sources`, `test_tg_cleaning` |
| **T3** | `detectors.py`, `features.py`, `dataset.py` (build/load/splits/sampler/windows), CLI `data *` + `test_tg_detectors`, `test_tg_causality` |
| **T4** | `env.py` + `test_tg_env` |
| **T5** | `policy.py` + `test_tg_policy` |
| **T6** | `baselines.py`, `backtest.py`, `metrics.py` + `test_tg_baselines`, `test_tg_metrics` |
| **T7** | `ppo.py`, `train.py`, `registry.py`, CLI `train`/`models list`/`new-*` + `test_tg_ppo` |
| **T8** | `evaluate.py`, `plots.py` (load the dataviz skill first), `signal.py`, CLI `evaluate`/`signal`/`replay`/`compare`/`pipeline` |
| **T9** | `test_tg_end_to_end` passes (calibration rule §16), `README.md`, `trading_gpt_v0/CLAUDE.md`, and one line in the repo-root `CLAUDE.md` (below) |

**T9 details.**
- **`README.md`**, in plain English:
  - what it is, with the honest notes
  - install
  - getting data: HistData steps (download the EUR/USD M1 yearly ASCII files, unzip them into
    `data/import/histdata/`), MetaTrader export steps (with `data_tz: ny_plus_7`), Dukascopy
  - the quickstart: `tgpt pipeline --model eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed --final`, then
    `tgpt compare …`, then `tgpt signal …`
  - firm vs flexible; the three management styles
  - how to read the report; turning costs on
  - commands; the disclaimer
- **`trading_gpt_v0/CLAUDE.md`:**
  - commands: install, `python -m pytest`, a single test, `-m slow`
  - the architecture map
  - rules:
    - tests green; never loosen thresholds
    - a feature change needs a version bump and a rebuild
    - fill rules stay worst-case
    - no `import marketgpt`
    - load dataviz before charts
- **One line in the repo-root `CLAUDE.md`:** *"`trading_gpt_v0/` is a separate project; when working there, read
  `trading_gpt_v0/CLAUDE.md` and `trading_gpt_v0/docs/DESIGN.md`."* This is the only change outside the folder.

## 18. Verification

1. `cd trading_gpt_v0 && python -m pytest`: all fast tests pass.
2. `python -m pytest -m slow`: the planted edge is learned, there is no phantom profit on noise, and all three
   management styles and the flexible mode run end to end.
3. **Manual smoke run** in a scratch copy of `configs/`:
   1. `tgpt pipeline --model syn_firm_bracket --final`
   2. `tgpt compare --models syn_firm_bracket,syn_firm_bar,syn_firm_mixed`
   3. `tgpt signal --model syn_firm_bracket-final --csv data/raw/synthetic_fx/SYN000.csv`
   4. Read `report.md` and the trade charts.
4. **Real data** (user's machine):
   1. Put the HistData EUR/USD files in `data/import/histdata/`.
   2. `tgpt pipeline --model eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed --final`
   3. `tgpt compare --models eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed`

   **Expect honest outcomes:** possibly little or no edge, especially after turning costs on.

## 19. Known limitations and extensions

**Limitations:**
- One position per instrument; no adding to positions.
- Bar-level fills (worst-case ordering). Tick-level fills would need tick data.
- Only intraday positions (flat at the end of the day).
- No portfolio-level risk across instruments.
- No news calendar.
- The FX P&L currency is assumed to be the account currency (the quote-currency conversion is ignored for
  intraday holds).
- Yahoo is not supported: its 5-minute history is only 60 days.
- Live signals need the user to keep the position file in sync with their broker.

**Extensions:**
- costs on by default once broker data is known
- MarketGPT forecast features as extra inputs (e.g. its predicted 1-hour range)
- multi-day holds
- order blocks / premium-discount OTE as extra realisations
- a broker connector
- walk-forward retraining

---

## Appendix A — shipped configs and universes (exact contents)

`configs/universes/fx_majors.csv` (header `symbol,asset_class,pip_size,lot_size`):

```
EURUSD,fx,0.0001,100000
GBPUSD,fx,0.0001,100000
USDJPY,fx,0.01,100000
AUDUSD,fx,0.0001,100000
USDCAD,fx,0.0001,100000
USDCHF,fx,0.0001,100000
NZDUSD,fx,0.0001,100000
EURJPY,fx,0.01,100000
GBPJPY,fx,0.01,100000
EURGBP,fx,0.0001,100000
```

`configs/universes/crypto_5m.csv`:

```
BTCUSDT,crypto,0.01,1
ETHUSDT,crypto,0.01,1
```

```yaml
# configs/datasets/eurusd_5m.yaml
name: eurusd_5m
source: csv
csv_dir: data/import/histdata
csv_format: histdata
symbol_regex: "DAT_ASCII_(EURUSD)_M1"
raw_interval: 1m
interval: 5m
universe: configs/universes/fx_majors.csv
start: "2010-01-01"
split: {train_end: "2019-12-31", val_end: "2022-12-31"}
```
```yaml
# configs/datasets/fx_majors_5m.yaml
name: fx_majors_5m
source: csv
csv_dir: data/import/histdata
csv_format: histdata
raw_interval: 1m
interval: 5m
universe: configs/universes/fx_majors.csv
start: "2010-01-01"
split: {train_end: "2019-12-31", val_end: "2022-12-31"}
```
```yaml
# configs/datasets/crypto_5m.yaml
name: crypto_5m
source: binance
interval: 5m
universe: configs/universes/crypto_5m.csv
start: "2019-01-01"
calendar: {session_tz: America/New_York, day_start: "17:00", day_end: "17:00", trading_weekdays: [0,1,2,3,4,5,6]}
split: {train_end: "2022-12-31", val_end: "2023-12-31"}
```
```yaml
# configs/datasets/synthetic_fx.yaml
name: synthetic_fx
source: synthetic
synthetic: {n_series: 4, n_days: 520, start: "2021-01-04", seed: 0,
            plant: {enabled: true, strength: 0.3, pool: london, window: ["07:00", "10:00"], horizon: 36}}
split: {train_end: "2022-03-31", val_end: "2022-08-31"}
```
```yaml
# configs/datasets/synthetic_noedge.yaml
name: synthetic_noedge
source: synthetic
synthetic: {n_series: 4, n_days: 520, start: "2021-01-04", seed: 1, plant: {enabled: false}}
split: {train_end: "2022-03-31", val_end: "2022-08-31"}
```
(The synthetic split gives 324 train / 109 val / 87 test days.)

```yaml
# configs/models/eurusd_firm_bracket.yaml   (eurusd_firm_bar / eurusd_firm_mixed: same, with management bar / mixed)
name: eurusd_firm_bracket
datasets: [{name: eurusd_5m, weight: 1.0}]
architecture: small
shape: firm
management: bracket
```
```yaml
# configs/models/fx_flex_mixed.yaml   (universal over the FX majors, flexible shape)
name: fx_flex_mixed
datasets: [{name: fx_majors_5m, weight: 1.0}]
architecture: small
shape: flexible
management: mixed
```
```yaml
# configs/models/syn_firm_bracket.yaml
name: syn_firm_bracket
datasets: [{name: synthetic_fx, weight: 1.0}]
architecture: tiny
shape: firm
management: bracket
```
```yaml
# configs/models/syn_noedge_bracket.yaml
name: syn_noedge_bracket
datasets: [{name: synthetic_noedge, weight: 1.0}]
architecture: tiny
shape: firm
management: bracket
training: {iters: 150}
```
The other synthetic smoke configs:
- `syn_firm_bar`: management bar
- `syn_firm_mixed`: management mixed
- `syn_flex_bracket`: shape flexible

Each has `training: {iters: 5, pretrain_steps: 5, bc_steps: 5, bc_days: 10, val_days: 20}`.
