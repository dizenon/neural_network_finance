# MarketGPT — a "GPT for prices": complete design & implementation specification

## 0. Context

**Request.** Build from scratch a system that works like an LLM, but for markets. It reads a history of
price + volume bars the way an LLM reads words, and continues it as a series of future prices.

**User decisions.**
- Start with **US stocks, daily bars**.
- The system must extend to any instrument (ETFs, indices, FX, futures, crypto, user CSVs).
- It is a **model factory**. It trains one model per dataset, or one **universal** model on a weighted mix of
  datasets. It keeps any number of named models and forecasts with whichever model is chosen.
- **This session delivers only this design document.** Implementation happens later at lower effort by
  following §16 mechanically. Because of that, every formula, constant, file, function and test is pinned
  down below. Where the spec is silent, choose the simplest option that keeps every §15 test green.

**Environment facts (checked).**
- The repo is empty: branch `claude/clever-franklin-vm7a6c`, no commits.
- The sandbox has 4 CPUs, 15 GB RAM and no GPU. Python 3.11 is present; torch, numpy and pandas are not installed.
- Network:
  - PyPI is reachable.
  - Yahoo Finance, data.binance.vision and Stooq are **blocked (HTTP 403)**.
  - So sandbox verification uses the built-in synthetic data source.
  - Real downloads run on the user's machine, or here after these hosts are allowed in the environment's
    network settings: `query1.finance.yahoo.com`, `query2.finance.yahoo.com`, `fc.yahoo.com`,
    `data.binance.vision`.
  - `download.pytorch.org` is blocked too. Install torch from PyPI with a plain `pip install torch`; it
    runs fine on CPU.

**Status.**
- M0–M9 are implemented on branch `claude/clever-franklin-vm7a6c`.
- All fast tests and the slow end-to-end tests pass.
- Small implementation details beyond this spec:
  - Sampled training batches also carry `dataset` and `start` fields, used by tests.
  - Final retraining caps `warmup_steps` at half of its step count.

---

## 1. The idea in plain words

| LLM concept | MarketGPT equivalent |
|---|---|
| Training text (books, web) | Thousands of price histories (many instruments, many years) |
| A word | One bar (e.g. one trading day) described as a 2-part "word": **how much the price moved compared with its usual moves**, and **how busy trading was compared with usual** |
| Vocabulary (~50k words) | 129 "price-move words" and 17 "volume words" (16 levels + "no volume data") |
| Tokenizer | §7. A fixed, exactly reversible conversion: bars → tokens, and tokens → bars |
| GPT transformer | §9. The same decoder-only architecture, much smaller |
| Next-word prediction training | Next-bar prediction. The model outputs a probability for each of the 129 possible next moves |
| Prompt | The recent history of one instrument |
| Completion | Future bars. Sampling 200 completions gives 200 plausible futures (a "fan" of scenarios) |
| Temperature | The same knob: 1.0 = honest probabilities |
| Perplexity / loss | Cross-entropy per bar, always shown next to a "dumb baseline" so real skill is visible |
| Foundation model, then fine-tune | Universal model (mixed datasets), then `init_from` fine-tuning on one market |

**Honest expectations** (these will also go in the README):
- Market direction is close to unpredictable. Expect direction accuracy near 50%.
- What models like this learn reliably:
  - volatility clustering (calm and wild periods persist)
  - fat tails
  - volume–volatility links
  - intraday rhythms
- So the product is a **calibrated range of future prices (risk)**, not a crystal ball.
- The evaluation in §12 exists to measure this honestly against baselines.
- This is not financial advice.

## 2. Key design decisions (why)

1. **Model returns, not prices.** Prices differ wildly in scale (a $3 coin vs. a $600 stock); log returns don't.
2. **Volatility-normalise.**
   - z = return ÷ (the instrument's own recent volatility), using a causal EWMA (RiskMetrics λ=0.94).
   - After this, every asset in every era "speaks the same language". This is what makes one model work for
     all instruments.
3. **One fixed, universal tokenizer** (analytic bins, no fitting).
   - Every model ever trained shares the vocabulary, like one BPE vocabulary shared by many LLMs.
   - So datasets can be mixed and models fine-tuned from each other freely.
4. **Two-part token per bar** (return part + volume part). Instruments without volume (e.g. FX) use the "NA"
   volume token.
5. **Decoder-only transformer.** Pre-LayerNorm, RoPE positions, and learned "interval" and "asset class"
   embeddings, so a universal model knows what it is reading.
6. **Exact likelihood.**
   - The return head is a 129-way softmax.
   - The volume head is conditioned on the next return: p(r,v) = p(r)·p(v|r).
7. **Exactly invertible generation.** Sampled tokens are decoded into prices with the same state machine that
   tokenized the history. A test checks the round trip: re-tokenizing generated prices gives back exactly the
   same tokens.
8. **No look-ahead anywhere.**
   - Tokenizer state is strictly causal.
   - Splits are by date, and 1-in-10 symbols are held out entirely.
   - Tests enforce all of this.
9. **Small models by default.**
   - Daily stock data has roughly 2M bars; text corpora have billions of tokens.
   - So use about 0.9M parameters, with dropout, weight decay and early stopping.
10. **Config-driven factory.** Dataset YAMLs + model YAMLs + a model registry folder + one CLI.

## 3. Pipeline overview

```
marketgpt data download --dataset D  → data/raw/<source>/<interval>/<SYMBOL>.csv   (canonical bars)
marketgpt data build    --dataset D  → data/datasets/D/                             (tokens, states, splits)
marketgpt train         --model M    → models/M/            (best.pt, last.pt, train_log.csv, model_card.json)
marketgpt evaluate      --model M    → models/M/eval/<split>/ (metrics.json, report.md, plots)
marketgpt train         --model M --final → models/M-final/  (retrained on all data, for real forecasting)
marketgpt forecast      --model M-final --symbol AAPL → forecasts/M-final/AAPL_<date>/ (paths, summary, fan chart)
marketgpt pipeline      --model M    (runs download→build→train→evaluate [--final])
```

## 4. Repository layout (all files to create)

```
README.md                  plain-English guide + quickstart + honest expectations + disclaimer
docs/DESIGN.md             this document
pyproject.toml             package "marketgpt" v0.1.0, src layout, console script `marketgpt`
.gitignore                 data/ models/ forecasts/ __pycache__/ *.egg-info/ .pytest_cache/ .venv/ *.pt
configs/universes/us_stocks_daily.csv     (Appendix A)
configs/universes/crypto_major.csv        (Appendix A)
configs/datasets/us_stocks_daily.yaml     configs/datasets/crypto_hourly.yaml   configs/datasets/synthetic_hourly.yaml
configs/models/stocks_daily_small.yaml    configs/models/crypto_hourly_base.yaml
configs/models/universal_small.yaml       configs/models/synthetic_tiny.yaml
src/marketgpt/__init__.py      __version__ = "0.1.0"
src/marketgpt/__main__.py      `from marketgpt.cli import main; main()`
src/marketgpt/constants.py     §5.1
src/marketgpt/config.py        §5.2–5.4 dataclasses, strict YAML loading, preset/default resolution
src/marketgpt/sources/__init__.py   get_source(name) -> module with download(spec, force)
src/marketgpt/sources/base.py       sanitize_symbol, raw_dir, read/write canonical CSV, read_universe, DownloadReport
src/marketgpt/sources/yahoo.py      §6.3a
src/marketgpt/sources/binance.py    §6.3b
src/marketgpt/sources/csv_import.py §6.3c
src/marketgpt/sources/synthetic.py  §6.3d
src/marketgpt/cleaning.py      §6.4
src/marketgpt/tokenizer.py     §7
src/marketgpt/dataset.py       §8
src/marketgpt/model.py         §9
src/marketgpt/train.py         §10
src/marketgpt/generate.py      §11
src/marketgpt/baselines.py     §12.3
src/marketgpt/metrics.py       §12.4
src/marketgpt/evaluate.py      §12
src/marketgpt/forecast.py      §13
src/marketgpt/plots.py         §12.6 (load the `dataviz` skill before writing this file)
src/marketgpt/registry.py      §10.6, §14
src/marketgpt/cli.py           §14
tests/conftest.py  test_cleaning.py  test_sources.py  test_tokenizer.py  test_dataset.py
tests/test_model.py  test_generate.py  test_metrics.py  test_end_to_end.py (slow)
```

`pyproject.toml`:
- dependencies: `numpy>=1.26`, `pandas>=2.1`, `scipy>=1.11`, `torch>=2.2`, `pyyaml>=6.0`, `matplotlib>=3.8`,
  `requests>=2.31`, `yfinance>=0.2.54`
- extra `dev = ["pytest>=8.0"]`
- `[tool.pytest.ini_options]`: `testpaths=["tests"]`, `markers=["slow: trains a model (minutes)"]`,
  `addopts="-m 'not slow'"`
- `[tool.setuptools.packages.find] where=["src"]`
- `requires-python=">=3.10"`

**Global conventions:**
- All paths are relative to the current working directory (the repo root).
- Logging uses the `logging` module at INFO with format `%(asctime)s %(levelname)s %(message)s`.
- All user-facing errors raise `MarketGPTError(message)` (defined in `constants.py`). The CLI prints the
  message and exits with code 1.

## 5. Configuration

### 5.1 Constants (`constants.py`)
```python
INTERVALS = ["1m","5m","15m","30m","1h","4h","1d","1wk"]          # interval_id = list index
INTERVAL_SECONDS = {"1m":60,"5m":300,"15m":900,"30m":1800,"1h":3600,"4h":14400,"1d":86400,"1wk":604800}
ASSET_CLASSES = ["equity","etf","index","fx","crypto","commodity","rate","other"]  # asset_id = list index
SOURCES = ["yahoo","binance","csv","synthetic"]
CALENDARS = ["weekdays","24x7"]
DATA_DIR, MODELS_DIR, FORECASTS_DIR, CONFIG_DIR = "data", "models", "forecasts", "configs"
IGNORE = -100   # ignore_index for losses
```

### 5.2 Dataset spec — `configs/datasets/<name>.yaml`

`DatasetSpec` (dataclass). Loading is strict: unknown keys raise `MarketGPTError` listing them. `name` must equal
the file stem and match `[a-z0-9_]+`.

| field | type | default | rule |
|---|---|---|---|
| name | str | required | |
| source | str | required | in SOURCES |
| interval | str | required | in INTERVALS. Yahoo does not support `4h`: raise an error for that combination |
| calendar | str | yahoo/csv → `weekdays`; binance/synthetic → `24x7` | in CALENDARS; used only for display dates |
| universe | str or null | null | path to a CSV with header `symbol,asset_class`. Required for yahoo/binance |
| csv_dir | str or null | null | required for source=csv |
| default_asset_class | str | `other` | for symbols missing from the universe (csv/synthetic) |
| start | date str | `1990-01-01` | earliest bar requested |
| end | date str or null | null | null = up to now |
| split.train_end | date str | required | |
| split.val_end | date str | required | must be > train_end |
| split.holdout_mod | int | 10 | 0 = no held-out symbols |
| min_bars | int | 600 | minimum segment length after cleaning |
| max_na_volume_frac | float | 0.2 | above this, the segment is treated as having no volume |
| synthetic | dict or null | `{n_series: 24, n_bars: 6000, seed: 0}` | only for source=synthetic |

### 5.3 Model spec — `configs/models/<name>.yaml`

`ModelSpec`. `name` matches `[a-z0-9_-]+` and equals the file stem.

| field | type | default | rule |
|---|---|---|---|
| name | str | required | |
| datasets | list of `{name, weight}` | required | weights > 0; normalized to sum 1 |
| architecture | str | required | preset in §5.4 |
| overrides | dict | `{}` | any ModelArch field (e.g. `d_model: 192`) |
| init_from | str or null | null | existing model name. Load its `best.pt` weights; the resolved arch and tokenizer spec must be identical, else error |
| training | dict | `{}` | overrides TRAIN_DEFAULTS[preset] |
| evaluation | dict | `{}` | overrides EVAL_DEFAULTS[interval], resolved **per dataset** |

### 5.4 Presets and defaults (`config.py`)

`ModelArch` fields: `context_len` (L), `n_layer`, `n_head`, `d_model`, `d_ff`, `dropout`, `rope_base=10000.0`.

| preset | L | n_layer | n_head | d_model | d_ff | dropout | exact params | use for |
|---|---|---|---|---|---|---|---|---|
| tiny | 128 | 2 | 2 | 64 | 256 | 0.0 | 135,249 | tests, synthetic |
| small | 256 | 4 | 4 | 128 | 512 | 0.1 | 877,585 | ≤10M training bars (US stocks daily), CPU OK |
| base | 512 | 8 | 8 | 384 | 1536 | 0.1 | 14,631,697 | 10M–200M bars (crypto hourly/5-min), GPU |
| large | 1024 | 12 | 12 | 768 | 3072 | 0.1 | 86,488,465 | >200M bars, GPU |

Validation: `d_model % n_head == 0` and `(d_model // n_head) % 2 == 0`.

`TrainSpec`. The common defaults are:

```
min_lr_ratio=0.1, weight_decay=0.1, beta1=0.9, beta2=0.95,
grad_clip=1.0, seed=0, device="auto", compile=False
```

Per-preset defaults:

| preset | batch_size | max_steps | lr | warmup_steps | eval_every | eval_windows | patience |
|---|---|---|---|---|---|---|---|
| tiny | 32 | 800 | 3e-3 | 50 | 100 | 256 | 5 |
| small | 64 | 4000 | 1e-3 | 200 | 100 | 512 | 10 |
| base | 64 | 20000 | 6e-4 | 500 | 250 | 1024 | 12 |
| large | 128 | 50000 | 3e-4 | 1000 | 500 | 2048 | 12 |

`EvalSpec`. The common defaults are:

```
n_paths=100, max_origins=2000, interval_levels=[0.5,0.8,0.9],
temperature=1.0, seed=1234, gen_batch_rows=1024
```

Per-interval defaults:

| interval | horizon | origin_stride | report_horizons |
|---|---|---|---|
| 1d, 1wk, and anything not listed | 20 | 20 | [1,5,20] |
| 1h | 24 | 24 | [1,6,24] |

Validation: every report horizon ≤ horizon, and horizon ≤ L − 64.

### 5.5 Shipped config files (exact contents)

```yaml
# configs/datasets/us_stocks_daily.yaml
name: us_stocks_daily
source: yahoo
interval: 1d
universe: configs/universes/us_stocks_daily.csv
start: "1990-01-01"
split: {train_end: "2018-12-31", val_end: "2021-12-31", holdout_mod: 10}
min_bars: 600
```
```yaml
# configs/datasets/crypto_hourly.yaml
name: crypto_hourly
source: binance
interval: 1h
universe: configs/universes/crypto_major.csv
start: "2017-08-01"
split: {train_end: "2022-12-31", val_end: "2023-12-31", holdout_mod: 10}
min_bars: 2000
```
```yaml
# configs/datasets/synthetic_hourly.yaml
name: synthetic_hourly
source: synthetic
interval: 1h
start: "2015-01-01"
synthetic: {n_series: 24, n_bars: 6000, seed: 0}
split: {train_end: "2015-06-30", val_end: "2015-07-31", holdout_mod: 4}
```
```yaml
# configs/models/stocks_daily_small.yaml
name: stocks_daily_small
datasets: [{name: us_stocks_daily, weight: 1.0}]
architecture: small
```
```yaml
# configs/models/crypto_hourly_base.yaml
name: crypto_hourly_base
datasets: [{name: crypto_hourly, weight: 1.0}]
architecture: base
```
```yaml
# configs/models/universal_small.yaml
name: universal_small
datasets: [{name: us_stocks_daily, weight: 0.5}, {name: crypto_hourly, weight: 0.5}]
architecture: small
```
```yaml
# configs/models/synthetic_tiny.yaml
name: synthetic_tiny
datasets: [{name: synthetic_hourly, weight: 1.0}]
architecture: tiny
evaluation: {origin_stride: 10, max_origins: 500}
```

## 6. Data layer

### 6.1 Canonical raw format

The file is `data/raw/<source>/<interval>/<sanitize(symbol)>.csv`. For csv and synthetic sources it is
`data/raw/<source>/<dataset_name>/<sanitize(symbol)>.csv`.

- Header: `timestamp,open,high,low,close,volume`. Extra columns are allowed and ignored (synthetic adds
  `true_sd`).
- `timestamp` is an ISO-8601 UTC string, `%Y-%m-%dT%H:%M:%SZ`. Daily and weekly bars are stamped
  `<local trading date>T00:00:00Z`.
- Only `close` and `volume` feed the model; open/high/low are stored for future use.
- `sanitize_symbol(s) = re.sub(r"[^A-Za-z0-9._-]", "_", s)`. Examples: `^GSPC`→`_GSPC`, `EURUSD=X`→`EURUSD_X`,
  `BRK-B` unchanged.
- `read_universe(path)` checks that:
  - the header is exactly `symbol,asset_class`
  - each asset_class is in ASSET_CLASSES
  - there are no duplicate symbols

  Order is preserved.
- Every download writes `_download_report.json` into the raw dir: `{"ok": [...], "failed": {symbol: reason}}`.
- Failed symbols never abort the run.

### 6.2 Source interface

Each `sources/<name>.py` exposes `download(spec: DatasetSpec, force: bool) -> DownloadReport`.

### 6.3a Yahoo (`yfinance`, imported lazily inside the function)

For each universe symbol, in order:
- **Skip** if the CSV exists, `force` is false, and its mtime is under 24 h old.
- **Fetch:**

  ```python
  yf.Ticker(sym).history(start=spec.start, end=spec.end, interval=YF_IV[spec.interval],
                         auto_adjust=True, actions=False)
  ```

  with `YF_IV = {"1m":"1m","5m":"5m","15m":"15m","30m":"30m","1h":"60m","1d":"1d","1wk":"1wk"}`.
- **Retries:** an exception or an empty DataFrame is retried up to 5 attempts in total, sleeping `5·2**k`
  seconds before retry k = 0..3. If all attempts fail, record the symbol as failed and continue.
- **Timestamps:**
  - For 1d/1wk: `idx = df.index.tz_localize(None) if tz-aware; idx.normalize()`, formatted `%Y-%m-%dT00:00:00Z`.
  - For intraday: `tz_convert("UTC")`.
- **Columns:** rename `Open, High, Low, Close, Volume` → lowercase, then write the canonical CSV.
- **Pacing:** sleep 1.0 s between symbols.
- **Intraday history limits:** Yahoo caps history (1m ≈ 7–30 days, 5m–30m ≈ 60 days, 1h ≈ 730 days).
  Log a warning when an intraday interval is used.

### 6.3b Binance public archive (`requests`)

- `BASE = "https://data.binance.vision/data/spot"`.
- `BN_IV` maps our intervals to Binance's; it is the identity except `"1wk":"1w"`.
- **Monthly files:** for every month from max(spec.start, 2017-08) to the last complete UTC month (capped at
  spec.end), fetch `{BASE}/monthly/klines/{S}/{iv}/{S}-{iv}-{YYYY}-{MM}.zip`.
- **Daily files:** if `end` is null, also fetch daily files for the current month from day 1 to yesterday:
  `{BASE}/daily/klines/{S}/{iv}/{S}-{iv}-{YYYY}-{MM}-{DD}.zip`.
- **Cache:** zips go to `data/cache/binance/{S}/{iv}/`. A cached zip is never re-downloaded.
- **HTTP:**
  - Use `requests.get(url, timeout=60)`.
  - 404 means the file is missing: skip it without retrying.
  - Other errors and 5xx: retry with sleeps of 2, 4, 8, 16 s, then log the file as failed.
  - Sleep 0.2 s between requests.
- **Parsing:**
  - Read the single CSV inside each zip with `header=None`. If row 0's first cell is not numeric, drop row 0.
  - Columns: 0 open_time, 1 open, 2 high, 3 low, 4 close, 5 volume (base asset).
  - **Time unit per row:** `open_time >= 1e14` means microseconds (Binance spot files from 2025 onward);
    otherwise milliseconds. The timestamp is open_time in UTC.
- Concatenate, sort, drop duplicates (keep last), and write the canonical CSV.
- A symbol with zero files is a failure.

### 6.3c CSV import (source=csv)

`download` imports every `*.csv` in `csv_dir`. The symbol is the file stem, and the asset class comes from the
universe (if given) or `default_asset_class`.

Column rules (after lowercasing and stripping the names):
- **timestamp:** the first present of `timestamp, datetime, date, time, open_time`; error if none.
- **close:** the first present of `adj close, adj_close, adjclose`, else `close`; error if none.
- **volume:** optional; NaN if missing. open/high/low are optional.
- **Numeric timestamps:** ≥1e14 → µs, ≥1e11 → ms, else seconds.
- **String timestamps:** `pd.to_datetime(utc=True)`; naive values are treated as UTC.

### 6.3d Synthetic source (verification data with known ground truth)

**Symbols:** `SYN000…SYN{n−1}`, asset class `other`. Hourly timestamps start at `spec.start` 00:00Z.

**Randomness:** each series i uses `rng = np.random.default_rng(seed*1000 + i)`.

**Constants:**
- ν=5, α=0.08, β=0.90, ω=1e-4·(1−α−β)
- MA coefficient φ=0.15
- seasonality amplitude A=0.8, period 24
- `phase_i = rng.integers(0, 24)`, drawn first

**Recursion:**
```
e_t   = rng.standard_t(5, size=n) * sqrt(3/5)           # standardized t (drawn as one array, after phase)
s_t   = 1 + A*sin(2π (t + phase_i)/24)
g_0   = 1e-4 ; a_0 = sqrt(g_0)*e_0 ; r_0 = 0
for t ≥ 1: g_t = ω + α a_{t-1}² + β g_{t-1};  a_t = sqrt(g_t) e_t;  r_t = s_t (a_t + φ a_{t-1})
P_0 = 100*exp(rng.normal(0,1));  P_t = P_{t-1} exp(r_t)
η = rng.normal(0, 0.2, size=n); y_0 = 0; y_t = 0.7 y_{t-1} + 0.4|e_t| + η_t
V_t = exp(12 + 0.6 ln s_t + y_t)
true_sd_t = s_t sqrt(g_t)          # conditional sd of r_t given the past (diagnostic column)
```
Draw order per series: `phase_i`, `e`, `P_0`'s normal, `η`. open = high = low = close.

### 6.4 Cleaning and segmentation (`cleaning.py`)

`clean_bars(df, interval, min_bars, max_na_volume_frac) -> list[Segment]`

A `Segment` holds: `suffix` (`""` or `"#k"`), `ts` (int64 unix seconds), `close` (float64), `volume` (float64,
NaN = NA) and `has_volume` (bool).

1. Parse timestamps as UTC, sort stably, and drop duplicate timestamps (keep the last).
2. Drop rows whose close is non-finite or ≤ 0.
3. Set volume to NaN wherever it is non-finite or ≤ 0.
4. Start a new segment wherever `ts[i] − ts[i−1] > max(30·INTERVAL_SECONDS[interval], 5·86400)`.
5. Drop segments with fewer than `min_bars` rows. Kept segments, in chronological order, get suffixes
   `""`, `"#2"`, `"#3"`, …
6. `has_volume = (fraction of NaN volume) ≤ max_na_volume_frac`. If false, all volumes are treated as NA.

## 7. Tokenizer v1 (`tokenizer.py`) — fixed, analytic, shared by all models

### 7.1 `TokenizerSpec` (frozen dataclass; stored in every dataset and checkpoint)

| field | value | meaning |
|---|---|---|
| version | "v1" | |
| K | 64 | return bins per side |
| nu | 5.0 | reference Student-t degrees of freedom |
| z_clip (C) | 8.0 | clip normalized returns to ±C |
| zero_z | 1e-6 | \|z\| < zero_z ⇒ ZERO token ("price unchanged") |
| vol_lambda (λ) | 0.94 | EWMA decay for volatility |
| warmup (W) | 64 | minimum warm-up bars |
| min_nonzero_warmup | 10 | nonzero returns needed before tokens start |
| warmup_nonzero_eps | 1e-12 | \|r\| above this counts as nonzero during warm-up |
| sigma_floor | 1e-6 | |
| Q | 16 | volume bins |
| u_scale | 0.6 | volume reference scale |
| u_clip (U) | 5.0 | clip log relative volume to ±U |
| volume_lambda (λm) | 0.95 | EWMA decay for log volume |
| table_size | 256 | decode table intervals (257 points) |

Derived values:
- R = 2K+1 = 129 return tokens; `ZERO = K = 64`.
- Q+1 = 17 volume input tokens; `NA = Q = 16`. The volume output head has Q = 16 classes (it never predicts NA).

### 7.2 Reference distribution

Let `s = sqrt((nu−2)/nu)`. Define the CDF `T(x) = scipy.stats.t.cdf(x/s, nu)` and its inverse
`Tinv(p) = s·scipy.stats.t.ppf(p, nu)`. This is a standardized Student-t with unit variance. It is used only to
place bin edges and to shape the within-bin decode.

### 7.3 Return bins

- **Edges:** positive interior edges `a_k = Tinv(0.5 + 0.5·k/K)` for k = 1..K−1 (strictly increasing).
- **Magnitude bins:** j = 0..K−1, `[lo_j, hi_j)` with `lo_0 = zero_z`, `lo_j = a_j`, `hi_j = a_{j+1}`, and
  `hi_{K−1} = C` (the last bin is closed at C).
- **Token id** for normalized return z:
  - |z| < zero_z → `ZERO`
  - z > 0 → `K+1+j`
  - z < 0 → `K−1−j`

  where `j = np.searchsorted(a, |z|, side="right")` ∈ [0, K−1].
- Token ids increase with z. Mirror property: for nonzero z, `id(z) + id(−z) = 2K`.
- Exact numpy construction (avoids off-by-one errors):

  ```python
  a = Tinv(0.5 + 0.5*np.arange(1, K)/K)
  ret_lo = np.concatenate([[zero_z], a])
  ret_hi = np.concatenate([a, [C]])
  ```

### 7.4 Volume bins

- **Edges:** `b_k = u_scale·Tinv(k/Q)` for k = 1..Q−1.
- **Bins:** `[−U, b_1), [b_1, b_2), …, [b_{Q−1}, U]`.
- **Token id** = `np.searchsorted(b, u, side="right")` ∈ [0, Q−1]. Missing volume → `NA`.
- Exact numpy construction:

  ```python
  b = u_scale*Tinv(np.arange(1, Q)/Q)
  vol_lo = np.concatenate([[-U], b])
  vol_hi = np.concatenate([b, [U]])
  ```

### 7.5 Within-bin decode tables (built once at `Tokenizer.__init__`)

Build one table per bin:
- Return magnitude bin j: `P_lo = T(lo_j)` and `P_hi = T(hi_j)`, and
  `tab_ret[j, i] = Tinv(P_lo + (i/256)(P_hi − P_lo))` for i = 0..256.
  Then force `tab_ret[j, 0] = lo_j` and `tab_ret[j, 256] = hi_j`.
- Volume bin k: the same construction with `T_u(x) = T(x/u_scale)`, its inverse, and bounds `[lo, hi]` from §7.4.
  The result is `tab_vol[k, :]`.

Decoding a token uses one uniform draw `uu`:
- `uu' = clip(uu, 1e-6, 1−1e-6)`, `x = uu'·256`, `i = min(floor(x), 255)`, `f = x − i`.
- The value is `tab[j,i] + f·(tab[j,i+1] − tab[j,i])`.
- For a return token, apply the sign of its side; ZERO → exactly 0.0.
- Decoded values lie strictly inside their bin. This is what makes the round trip exact.

`decode_*_mid` is the same with `uu = 0.5`, for deterministic point decoding.

### 7.6 Encoding state machine

```python
encode_series(ts, close, volume, has_volume) -> Encoded
```

All arrays are float64. `Encoded` has fields aligned to emitted bars:
- `bar_index`, `ts`
- `ret_tok` (uint8), `vol_tok` (uint8)
- `z`, `u` (NaN if NA)
- `close`
- `sigma` (post-update), `m` (post-update, NaN if undefined)

```python
last = close[0]; n_seen = 0; nz = []; sigma = None
m = log(volume[0]) if has_volume and isfinite(volume[0]) else None
for t in 1..N-1:
    r = log(close[t]) - log(close[t-1])
    if sigma is None:                                   # warm-up: nothing emitted
        n_seen += 1
        if abs(r) > warmup_nonzero_eps: nz.append(r)
        if n_seen >= W and len(nz) >= min_nonzero_warmup:
            sigma = max(sqrt(mean(square(nz))), sigma_floor)
        emit = False
    else:
        z_raw = r / sigma
        if abs(z_raw) < zero_z: rt, z = ZERO, 0.0        # sigma unchanged on "no move" bars
        else:
            z = clip(z_raw, -C, C); rt = ret_token(z)
            sigma = max(sigma * sqrt(lam + (1 - lam) * z*z), sigma_floor)
        emit = True
    # volume part runs on every bar, including warm-up
    if (not has_volume) or not isfinite(volume[t]): vt, u = NA, nan
    elif m is None: m = log(volume[t]); vt, u = NA, nan
    else:
        u = clip(log(volume[t]) - m, -U, U); vt = vol_token(u); m = m + (1 - lam_m) * u
    if emit: record(t, rt, vt, z, u, close[t], sigma, m if m is not None else nan)
```

If warm-up never completes, the segment yields zero tokens and is dropped. Implement this as a plain Python
loop; performance is fine.

### 7.7 Generation-side state update (exact inverse)

```python
advance(price, sigma, m, vol_active, rt, vt, uu_r, uu_v)
```

Vectorized numpy float64 over rows:

```python
z = decode_ret(rt, uu_r)                   # 0.0 for ZERO
price_new = price * exp(z * sigma)
sigma_new = where(rt == ZERO, sigma, maximum(sigma*sqrt(lam + (1-lam)*z*z), sigma_floor))
if vol_active: u = decode_vol(vt, uu_v); volume = exp(m + u); m_new = m + (1-lam_m)*u
else:          vt = NA; volume = nan; m_new = m
```

**Invariant (tested):** append generated (price, volume) rows to the source series and re-run
`encode_series`. You get back exactly the generated tokens, and the same sigma/m (rtol 1e-9).

## 8. Processed datasets (`dataset.py`)

### 8.1 `build_dataset(name)` → `data/datasets/<name>/`

1. Load the spec and universe.
2. For each symbol, read its canonical CSV. A missing file logs a warning and is skipped.
3. Run `clean_bars`, then `encode_series` per segment.
4. Keep segments with ≥ 1 token.
5. Concatenate all segments (in universe order, then chronological) into arrays:
   - `ret_tok.npy` (uint8), `vol_tok.npy` (uint8)
   - `ts.npy` (int64 unix s)
   - `close.npy`, `sigma.npy`, `m.npy` (float64)
   - `z.npy` (float32)
6. Write `meta.json`:
   - `name`, `spec`, `tokenizer` (asdict), `built_utc`, `marketgpt_version`
   - `unigram` (§8.6)
   - `series`: a list of records, each with `symbol` (with suffix), `base_symbol`, `asset_class`, `interval`,
     `has_volume`, `offset`, `length`, `train_end`, `val_end`, `holdout`, `first_ts`, `last_ts` (ISO)
7. Errors:
   - Zero series → error.
   - All symbols held out → error.
8. Print a summary: series count, tokens per split, held-out symbols, how many series have volume.

`load_dataset(name)` returns an object with `meta`, `series` (list of dicts), and `arrays` (np.load with
`mmap_mode="r"`).

### 8.2 Splits and held-out symbols
- Define `train_cut = midnight UTC of (train_end + 1 day)` and `val_cut` the same way from `val_end`.
- Per series:
  - `train_end` = number of tokens with ts < train_cut
  - `val_end` = number of tokens with ts < val_cut
  - Token ranges: train `[0, train_end)`, val `[train_end, val_end)`, test `[val_end, length)`
- `holdout = holdout_mod > 0 and int(sha256(base_symbol.encode()).hexdigest(), 16) % holdout_mod == 0`.
  Held-out ("unseen") series never produce training windows. They are only evaluated, in val/test.
- Groups: `seen` = not holdout; `unseen` = holdout.

### 8.3 TrainSampler (uniform over all valid windows; mixture over datasets)
- **Eligible series** (per dataset): seen, with `train_end ≥ L+1`.
- **Window counts:** `count_i = train_end_i − L`, and `cum = cumsum(count)`.
- If **any** dataset in the mixture has no eligible series, raise an error naming that dataset and L.
- For normal (non-final) training, any dataset with zero val windows also raises an error ("check split
  dates").
- `TrainSampler` takes dataset objects (arrays + series list), not names, so tests can build small in-memory
  datasets.

```python
sample(B):
  d = rng.choice(n_datasets, size=B, p=weights)
  for each dataset: g = rng.integers(0, cum[-1], size=k); i = searchsorted(cum, g, "right")
                    s = g - (cum[i] - count[i]); start = offset[i] + s
  tok = arr[start[:,None] + arange(L+1)]      # shape [B, L+1]
  ret_in, ret_tgt = ret[:, :L], ret[:, 1:]
  vol_in = vol[:, :L]; vol_tgt = where(vol[:, 1:] == NA, IGNORE, vol[:, 1:])
  interval_id, asset_id per row (from series metadata); all as int64 tensors
```

### 8.4 Evaluation windows (every eligible target scored exactly once)

A target is token j (j ≥ 1), predicted from tokens < j. For split S, a series' eligible targets are
`[j0, j1] = [max(1, S_start), S_end − 1]`. Use `stride = L // 2`.

```python
e = j1
while e >= j0:
    a = max(0, e - L); score_from = max(j0, e - stride + 1)
    yield Window(series, a, e, score_from)     # input tokens a..e-1, targets a+1..e
    e -= stride
```

Collation:
- Right-pad to the longest window in the batch with ret 0 / vol NA.
- Set targets to IGNORE for padded positions and for targets < score_from.
- Causal attention makes right-padding harmless.
- Eval batch size is 64 windows.

**Quick-val** (used during training) is a fixed subset: up to `eval_windows` windows per dataset from the val
split, seen group only, sampled once with `np.random.default_rng(12345)`.

### 8.5 Forecast origins (for path evaluation)

For each series in (split, group):
- `o_max = S_end − 1 − H` and `o_min = max(S_start − 1, 63)`.
- Origins are `o_max, o_max − stride, …` down to ≥ o_min.

If the total exceeds `max_origins`, keep a subset: `sorted(rng.choice(n, max_origins, replace=False))` with
`rng = default_rng(eval.seed)`.

The context for origin o:
- tokens `[o − T_ctx + 1, o]`, where `T_ctx = min(o+1, L − H)`
- start state: `close[o]`, `sigma[o]`, `m[o]`
- realized prices: `close[o+1..o+H]`

### 8.6 Unigram (computed at build time, stored in `meta.json`)

Counts come from seen series' train ranges, with Laplace +1 smoothing:
- `ret_p[k] = (1 + #{ret == k}) / Σ` over k = 0..128.
- `vol_p[k] = (1 + #{vol == k}) / Σ` over k = 0..15 (NA excluded).

## 9. Model (`model.py`)

```python
class MarketGPT(nn.Module):
  E_r  = Embedding(129, d);  E_v = Embedding(17, d);  E_iv = Embedding(len(INTERVALS), d)
  E_ac = Embedding(len(ASSET_CLASSES), d);  E_c = Embedding(129, d)   # E_c: next-return conditioning for volume
  drop = Dropout(p);  blocks = n_layer × Block;  ln_f = LayerNorm(d)
  ret_head = Linear(d, 129, bias=True)
  vh1 = Linear(2d, d, bias=True);  vh2 = Linear(d, 16, bias=True)
  rope cos/sin buffers for positions 0..L-1 (persistent=False)

  forward(ret_in[B,T], vol_in[B,T], interval_id[B], asset_id[B], past=None, use_cache=False, pos_offset=0):
      assert pos_offset + T <= L
      x = E_r(ret_in) + E_v(vol_in) + E_iv(interval_id)[:,None] + E_ac(asset_id)[:,None]
      x = drop(x); new_past = []
      for i, blk in enumerate(blocks): x, kv = blk(x, pos_offset, past[i] if past else None, use_cache); new_past.append(kv)
      h = ln_f(x); return ret_head(h), h, (new_past if use_cache else None)

  volume_logits(h[B,T,d], ret_next[B,T]) = vh2(GELU(vh1(cat([h, E_c(ret_next)], -1))))

Block: x = x + drop(attn(ln1(x))); x = x + drop(mlp(ln2(x)))
  ln1, ln2 = LayerNorm(d); mlp = Linear(d,d_ff,bias=False) → GELU() → Linear(d_ff,d,bias=False)
Attention: qkv = Linear(d, 3d, bias=False); proj = Linear(d, d, bias=False); hd = d // n_head
  q,k,v → [B, n_head, T, hd]; apply RoPE to q,k at positions pos_offset..pos_offset+T-1
  if past (k_p, v_p) given: assert T == 1; k = cat([k_p,k],2); v = cat([v_p,v],2); causal = False
  else: causal = True        # never use is_causal=True when q_len != k_len
  y = F.scaled_dot_product_attention(q,k,v, dropout_p = p if training else 0.0, is_causal=causal)
  return proj(y merged back to [B,T,d]), ((k, v) if use_cache else None)
```

**RoPE.**
- Frequencies: `inv_freq = 1/(rope_base ** (arange(0, hd, 2)/hd))`, `freqs = outer(arange(L), inv_freq)`,
  `cos = freqs.cos()`, `sin = freqs.sin()`.
- Apply to interleaved pairs, with `x1 = x[..., 0::2]` and `x2 = x[..., 1::2]`:
  `out = stack([x1·cos − x2·sin, x1·sin + x2·cos], −1).flatten(−2)`.

**Initialization.**
- Every Linear and Embedding weight ~ N(0, 0.02); biases = 0; LayerNorm = (1, 0).
- Parameters named `*.attn.proj.weight` and `*.mlp.2.weight` (the second MLP linear) ~ N(0, 0.02/√(2·n_layer)).

**Parameter count** (asserted in tests), with R=129, Q=16, NI=NA=8:
`2Rd + 17d + 16d + n_layer(4d² + 2d·d_ff + 4d) + 2d + (dR + R) + (2d² + d + 16d + 16)`.

**Loss** (`compute_loss(model, batch)`):
```python
logits_r, h, _ = model(ret_in, vol_in, iv, ac)
ce_r = F.cross_entropy(logits_r.float().reshape(-1,129), ret_tgt.reshape(-1), ignore_index=IGNORE)
logits_v = model.volume_logits(h, ret_tgt.clamp(min=0))
valid = vol_tgt != IGNORE
ce_v = F.cross_entropy(logits_v.float()[valid], vol_tgt[valid]) if valid.any() else logits_v.sum()*0.0
loss = ce_r + ce_v        # = next-bar negative log-likelihood (nats)
```
For evaluation, use `reduction="none"` and aggregate sums and counts per target.

## 10. Training (`train.py`)

### 10.1 Setup
1. Resolve the spec, arch, TrainSpec, and per-dataset EvalSpecs.
2. Load the datasets. Their tokenizer dicts must be identical.
3. Pick the device. `auto` = cuda if available, else mps, else cpu. Call `torch.set_num_threads(os.cpu_count())`.
4. Seed: `torch.manual_seed(seed)` and `rng = np.random.default_rng(seed)`.
5. Precision: on CUDA, use `torch.autocast("cuda", dtype=torch.bfloat16)` if bf16 is supported, else fp32.
   CPU and MPS use fp32.
6. If `compile` is set, call `torch.compile(model)`.
7. `models/<name>/` must not exist unless `--resume` (continue from `last.pt`) or `--overwrite` (delete and
   restart) is given.

### 10.2 Optimizer and schedule
- AdamW over two groups: parameters with `p.dim() >= 2` get `weight_decay`; the rest get 0.
- `betas=(beta1, beta2)`, `eps=1e-8`, `fused = device == "cuda"`.

```python
lr_at(step) = lr*(step+1)/warmup_steps                                           if step < warmup_steps
            = lr*(r + (1-r)*0.5*(1+cos(pi*min(1,(step-warmup_steps)/max(1,max_steps-warmup_steps)))))   otherwise, r = min_lr_ratio
```

### 10.3 Loop
```python
while step < max_steps:
    set lr = lr_at(step); batch = sampler.sample(batch_size) → device
    model.train(); loss, ce_r, ce_v = compute_loss(...) (under autocast on CUDA)
    opt.zero_grad(set_to_none=True); loss.backward(); clip_grad_norm_(params, grad_clip); opt.step(); step += 1
    every 10 steps: log step, running-mean(10) loss/ce_r/ce_v, lr, tokens/s   # tokens_seen = step*batch_size*L
    if step % eval_every == 0 or step == max_steps:
        model.eval(); per-dataset quick-val ce_r, ce_v; v = Σ_d w_d·ce_r_d
        append row to train_log.csv: step,lr,train_loss,train_ce_ret,train_ce_vol,val_ce_ret,val_ce_vol,tokens_seen,elapsed_s
        if v < best - 1e-4: best = v; bad = 0; save best.pt  else: bad += 1
        save last.pt; if bad >= patience: break
```

After the loop:
1. Reload `best.pt`.
2. Run full val-split NLL (§12.2, seen and unseen) and the unigram CE.
3. Write `model_card.json`.
4. Write `training_curves.png` (train and val CE against step, with a unigram reference line).
5. Also append the log to `models/<name>/train.log`.

### 10.4 Checkpoints (`torch.save`; load with `weights_only=False` — local, trusted files only)
- **`best.pt`** contains:
  - `model_state`, `arch` (dict), `tokenizer` (dict), `model_spec` (dict), `step`, `best_val_ce_ret`
  - `datasets`: [{name, weight, interval, calendar, source, unigram, symbols: {base_symbol: asset_class}}]
- **`last.pt`** has the same, plus `optimizer_state`, `bad`, `best`, `np_rng_state`
  (`rng.bit_generator.state`) and `torch_rng_state`.

### 10.5 Final model (`train --model M --final`)
- **Prerequisite:** `models/M/model_card.json`.
- **Output:** a new model `M-final`. Its sampler uses **all** tokens `[0, length)` of **all** series (seen and
  held-out).
- **Eligible series:** those with `length ≥ L+1`, where `count_i = length_i − L`.
- **Steps:** `round(best_step · tokens_all / tokens_train)`, clamped to [best_step, 3·best_step], where:
  - `tokens_all` = Σ length over the final sampler's eligible series
  - `tokens_train` = Σ train_end over the normal sampler's eligible series
- Train **from scratch** with the same arch, seed and TrainSpec. The LR schedule uses max_steps = the step count
  above.
- There is no validation or early stopping. `best.pt` = the final weights.
- A final model has no config YAML; its spec lives in its checkpoint and model card.
- `evaluate` on a final model raises an error: "final models have no out-of-sample data; evaluate the parent".
- The model card records `final: true`, `parent: M`, `trained_through: <max ts>`.
- Use `M-final` for real forecasts. `M`'s eval report is the honest out-of-sample quality of the recipe.

### 10.6 `model_card.json`
- `name`, `created_utc`, `marketgpt_version`, `preset`, `arch`, `n_params`, `tokenizer`, `init_from`,
  `final`, `parent`
- `datasets` [{name, weight, n_series, n_train_tokens}]
- `training` {steps_run, best_step, best_val_ce_ret, unigram_val_ce_ret, edge_nats, wall_time_s, device}
- `eval` {split: summary}, filled by `evaluate`

## 11. Generation (`generate.py`)

`Context` fields:
- `ret` (int[T0]), `vol` (int[T0])
- `interval_id`, `asset_id`
- `price`, `sigma`, `m` (NaN = none)
- `vol_active = has_volume and m is finite`

```python
@torch.no_grad()
sample_paths(model, tokenizer, contexts (all same T0), H, n_paths N, temperature, seed) -> Paths
  assert T0 + H <= L; model.eval(); gen = torch.Generator("cpu").manual_seed(seed); nrng = np.random.default_rng(seed)
  logits, h, past = model(ret[B0,T0], vol, iv, ac, use_cache=True, pos_offset=0)       # prefill once per context
  past = [(k.repeat_interleave(N,0), v.repeat_interleave(N,0)) ...]; lastlog = logits[:,-1:].repeat_interleave(N,0)
  h_last = h[:,-1:].repeat_interleave(N,0); iv, ac repeated; states = numpy arrays [B0*N] repeated per context
  for step in range(H):
      p = softmax(lastlog[:,0].float().cpu()/temperature); rt = torch.multinomial(p, 1, generator=gen)
      pv = softmax(model.volume_logits(h_last, rt.to(dev))[:,0].float().cpu()/temperature)
      vt = torch.multinomial(pv, 1, generator=gen); vt[~vol_active] = NA
      uu_r = nrng.random(rows); uu_v = nrng.random(rows)                 # always draw both, fixed order
      states, price, volume = tokenizer.advance(..., rt, vt, uu_r, uu_v); record rt, vt, price, volume
      if step < H-1: lastlog, h_last, past = model(rt, vt, iv, ac, past=past, use_cache=True, pos_offset=T0+step)
  return Paths(prices[B0,N,H], volumes[B0,N,H], ret_tok, vol_tok)
```

- **Batching:** callers group contexts by T0. `origins_per_batch = max(1, gen_batch_rows // N)`.
- **Temperature:** it applies to both heads and must be > 0, else error.
- **No top-k/top-p:** they would destroy calibration.

## 12. Evaluation (`evaluate.py`, `baselines.py`, `metrics.py`)

### 12.1 Scope
`evaluate --model M --split val|test` runs for each dataset of M × each group (seen, unseen). Empty groups are
reported as "n/a".

### 12.2 Next-bar likelihood
Use all eligible targets (§8.4) and report:
- `n_targets`
- `ce_ret` and `ce_vol` (nats/bar)
- the unigram CE on the same targets
- `edge = ce_unigram − ce_model`, in nats and bits (÷ ln 2)
- perplexities `exp(ce)`
- a `ce_by_year.csv` table (year of the target timestamp)

### 12.3 Path forecasts vs baselines

Every method produces N samples of `R_h = ln(P_{o+h}/P_o)` at the same origins (§8.5). Horizon H comes from the
per-dataset EvalSpec.
- **Model:** `sample_paths` with temperature and seed from the EvalSpec.
- **Unigram rollout** ("context-free LLM"): tokens drawn i.i.d. from the dataset unigram and decoded with the
  same `advance`. This isolates the value of context.
  - Use `nrng = default_rng(seed)`. Draw order per step: `rt = nrng.choice(129, rows, p=ret_p)`,
    `vt = nrng.choice(16, rows, p=vol_p)`, `uu_r = nrng.random(rows)`, `uu_v = nrng.random(rows)`.
  - Set vt = NA wherever the volume is inactive.
- **Gaussian random walk (EWMA vol):** `R_h = cumsum(nrng.normal(0, sigma_o, (N, H)))`.

### 12.4 Metrics (`metrics.py`, vectorized over origins)

For each h in `report_horizons`, compute:
- **CRPS** from samples. Sort X ascending (i = 1..N):
  `CRPS = mean|X−y| − (1/N²)·Σ_i (2i−N−1)·X_(i)`.
  - Report `scaled_crps = CRPS / (sigma_o·√h)`, averaged over origins.
  - `skill_vs_X = 1 − mean_scaled_crps_method / mean_scaled_crps_X`, reported vs gaussian and vs unigram.
- **Coverage** at each level c: the interval is `[quantile((1−c)/2), quantile((1+c)/2)]` (np.quantile,
  linear), inclusive bounds. Also report the mean scaled width of the 80% interval.
- **PIT (randomized):** `(#{X<y} + V·#{X==y})/N`, V ~ U(0,1). Keep a 10-bin histogram.
- **Direction:** sign(median(X)) vs sign(y), excluding zeros. Report accuracy with a 95% Wilson interval
  `wilson(k, n, z=1.96)`.
- **Volatility skill:** Spearman correlation between std(X) and |y| across origins.

### 12.5 Outputs (`models/M/eval/<split>/`)
- **`metrics.json`:** everything above, nested by dataset → group → method → horizon.
- **`report.md`** contains:
  - tables for the likelihood block and the path block
  - CE by year
  - plain-English sentences filled from fixed templates, e.g. *"Out of every 100 cases, the model's 80% range
    contained the real outcome {k} times (ideal: 80)."* and *"Compared with a simple random-walk rule, the
    model's forecast error is {x}% lower/higher."*
- `model_card.json["eval"][split]` receives, per dataset and group:
  - `ce_ret`, `edge_nats`
  - per report horizon: `model_scaled_crps`, `skill_vs_gaussian`, `skill_vs_unigram`, `coverage_80`,
    `direction_acc`

  `models list` shows the first dataset's seen group at the middle horizon `report_horizons[len//2]`.

### 12.6 Plots (`plots.py`, matplotlib Agg; follow the dataviz skill)

| file | content |
|---|---|
| `fan_<k>.png`, k = 1..6 | 6 random origins (seen group, first dataset, rng(seed)). Last 60 closes, then median + 25–75/10–90/5–95 bands and the realized path |
| `calibration.png` | nominal vs empirical coverage for all methods, at the largest report horizon |
| `pit.png` | PIT histograms: model vs baselines |

## 13. Forecast (`forecast.py`)

```
marketgpt forecast --model NAME (--symbol SYM | --csv PATH) [--horizon H] [--paths 200]
                   [--temperature 1.0] [--seed 0] [--source S] [--interval I] [--asset-class A] [--out DIR]
```

1. **Load the model** from `best.pt`. Defaults come from the model's first dataset (source, interval,
   calendar) and its EvalSpec (horizon).
2. **Get the data.**
   - With `--symbol`, fetch fresh history into a temp dir (not `data/raw`) using the source's logic:
     - yahoo: start = today − 5 years for 1d/1wk; intraday = the max Yahoo allows
     - binance: the months needed for `W + L + 50` bars, plus daily files
   - With `--csv`, use §6.3c parsing.
3. **Asset class:** `--asset-class` if given. Otherwise look the symbol (or the CSV file stem) up in the
   checkpoint's `datasets[].symbols` maps. Otherwise `other`, with a warning. Also warn if the model never
   trained on that interval or asset class.
4. **Encode:** run `clean_bars` (keep the **last** segment, no min_bars filter) and `encode_series`.
   At least 64 tokens are needed, else error ("need ≈130+ bars of history").
5. **Generate:** context = the last `min(n_tokens, L − H)` tokens. Horizon limit: `H ≤ L − 64`.
   State = the last token's post-values. Generate N paths.
6. **Write `forecasts/<model>/<SYMBOL>_<YYYY-MM-DD of last bar>/`:**
   - `paths.csv`: columns step, path_0..path_{N−1}
   - `summary.csv`: step, date_est, p05, p10, p25, p50, p75, p90, p95, mean, prob_up
   - `fan_chart.png`
   - `forecast.json` (model, symbol, last_ts, last_close, H, N, temperature, seed)
   - `date_est` rule: weekdays + 1d → `np.busday_offset`; 24x7 → `last_ts + k·interval`; otherwise blank
     ("step k")
7. **Terminal summary** (exact template): one line per h in report horizons ∪ {H}:

   ```
   In {h} bars (~{date_est}): median {p50:.2f} | 80% range {p10:.2f}–{p90:.2f} | chance above today {prob_up:.0%}
   ```

   Then the footer: `Probabilistic estimate, not financial advice.`

## 14. CLI (`cli.py`, argparse) and registry

| command | behavior |
|---|---|
| `data download --dataset D [--force]` | §6.3 |
| `data build --dataset D` | §8.1 (overwrites) |
| `data info --dataset D` | print the §8.1 summary from `meta.json` |
| `new-dataset --name --source --interval [--universe] [--csv-dir] [--calendar] [--start] --train-end --val-end` | write `configs/datasets/<name>.yaml` |
| `new-model --name --datasets "a:1.0,b:0.5" --preset P [--init-from M]` | write `configs/models/<name>.yaml` |
| `train --model M [--resume \| --overwrite] [--final] [--max-steps N] [--device D]` | §10 |
| `evaluate --model M [--split val\|test]` (default test) | §12 |
| `forecast …` | §13 |
| `models list` | table: name, final, datasets, preset, params, best_step, val_ce_ret, edge_nats, test skill vs Gaussian at the middle report horizon, created |
| `pipeline --model M [--final]` | download (only when a dataset's raw dir is missing or empty) → build (only when missing) → train → evaluate val → evaluate test → [final] |

`registry.py`: `model_dir(name)`, `save_checkpoint`, `load_model(name, device) -> (model, tokenizer, ckpt)`,
`list_models() -> list[dict]`.

## 15. Tests (pytest; all fast tests < 60 s on CPU, no network)

**`conftest.py`:** fixture `workdir` does `monkeypatch.chdir(tmp_path)` and writes small dataset/model YAMLs
into `tmp_path/configs/` (all paths are relative). Every test that touches files uses it.

**test_cleaning.py**
- Duplicate timestamp: the last one wins.
- Unsorted input gets sorted.
- Close ≤ 0 or NaN rows are dropped.
- Volume ≤ 0 or NaN → NaN.
- A gap > threshold splits the series into `SYM` and `SYM#2`.
- A segment with 30% NA volume gets has_volume=False.

**test_sources.py**
- sanitize examples (§6.1).
- Binance parser with fixture rows:
  - ms open_time `1609459200000` → 2021-01-01T00:00:00Z
  - µs open_time `1735689600000000` → 2025-01-01T00:00:00Z
  - a header row is skipped
- CSV import: "Date, …, Adj Close, Volume" → uses Adj Close; naive dates are treated as UTC.
- Yahoo, with `yfinance.Ticker.history` monkeypatched to return a fixture frame → the canonical CSV is correct.
- Synthetic is deterministic for a given seed, with positive prices.

**test_tokenizer.py**
- Edges are strictly increasing and inside (0, C). The mirror property holds.
- For 1e6 standardized-t5 draws (seed 0), every nonzero bin's frequency is within ±10% of 1/(2K).
- For every token, 1000 decodes re-tokenize to the same token. ZERO decodes to 0. The same holds for volume.
- A hand-computed 6-bar example with overrides W=2, min_nonzero_warmup=1, λ=0.5:
  - prices [100, 101, 99, 99, 102, 100], volumes [10, 20, 20, NaN, 40, 10]
  - expected values are written as explicit formulas in the test
  - it checks the warm-up end, the ZERO bar leaving sigma unchanged, and the NaN volume bar leaving m unchanged
- Causality: encoding the first 300 of 500 bars gives exactly the prefix of the full encoding.
- A 50σ move gives z == C, the top token, and a sigma update computed with C.
- A flat start (100 zero returns) delays the first token until 10 nonzero returns (and ≥ W bars).
- has_volume=False → all NA.

**test_dataset.py** (builds a small synthetic dataset in tmp_path: 6 series × 1500 bars, train_end
"2015-02-10", val_end "2015-02-20", holdout_mod 3; sampler tests use L=64)
- Arrays are consistent and offsets contiguous.
- Split boundaries match timestamps exactly.
- The holdout rule is deterministic, and held-out series never appear in 10k sampled windows.
- Windows never cross series or pass train_end.
- The window distribution for series with counts 900:2900 is within ±5%.
- Mixture 0.8/0.2 within ±0.02.
- Eval windows score every eligible target exactly once, with context ≥ min(j, L − stride + 1).
- Origins respect o_min/o_max and targets stay inside the split.

**test_model.py** (tiny preset)
- Output shapes.
- The parameter count equals the §9 formula, and the value for each preset in §5.4.
- Causality: perturbing position j leaves logits < j unchanged (atol 1e-6).
- KV-cache: full forward on 40 tokens equals prefill 30 + 10 cached steps (atol 1e-4, eval mode).
- Right-padding a length-30 sequence to 40 leaves the first 30 logits unchanged (atol 1e-5).
- All-NA volume targets → ce_v == 0 and no NaN.
- Overfit one batch (B=4, T=64, Adam lr 3e-3, 300 steps) → loss < 0.5 × the initial loss.

**test_generate.py**
- Shapes (B0, N, H); prices > 0.
- The same seed gives identical paths; a different seed gives different paths.
- **Round trip (§7.7):** with a random tiny model, 400-bar synthetic context, H=30, N=8, re-encoding the
  appended rows reproduces the tokens exactly and sigma/m to rtol 1e-9.
- has_volume=False → vol tokens all NA and volumes NaN.
- A unigram rollout of 20k draws matches the unigram (chi-square p > 0.001).

**test_metrics.py**
- Sample CRPS of 20000 N(0,1) draws at y=0.3 is within 1% of the closed form
  `z(2Φ(z)−1) + 2φ(z) − 1/√π`.
- A degenerate forecast gives CRPS = |c − y|.
- Coverage on a known grid.
- PIT at the extremes is 0 and 1.
- `wilson(50,100)` ≈ (0.404, 0.596) ± 0.001.

**test_end_to_end.py** (`@pytest.mark.slow`, run with `pytest -m slow`, < 10 min)
1. Run synthetic_hourly download+build into a tmp dir, then train `synthetic_tiny`. The best full-val `ce_ret`
   must be ≤ the unigram val `ce_ret` − 0.02 nats.
2. **Leakage control.**
   1. Copy the built synthetic dataset.
   2. Overwrite `ret_tok.npy` with i.i.d. draws from `p = default_rng(7).dirichlet(np.ones(129))`.
   3. Overwrite `vol_tok.npy` with i.i.d. uniform 0..15.
   4. Recompute `unigram` in `meta.json`.
   5. Train tiny for 400 steps.

   Then val `ce_ret` ≥ unigram − 0.002. Any bigger "edge" means look-ahead leakage.
3. `evaluate` writes `metrics.json`. At h=1 the model's 80% coverage is within [0.70, 0.90], and its mean CRPS
   is ≤ 1.02 × the unigram-rollout CRPS.
4. `forecast --csv` on a synthetic CSV writes all outputs, and the quantiles are monotone for every step.

**Rule for the implementer:** never loosen a threshold or skip a test to get green. If the 0.02-nat check in
test 1 fails:
1. Raise tiny's `max_steps` to 2000 inside the test.
2. If it still fails, raise synthetic `n_series` to 48.
3. If it still fails, there is a bug: debug it, do not tune around it.

## 16. Implementation milestones (commit after each, only with fast tests green; push at the end of each)

- **M0 (this approval):** `docs/DESIGN.md` = this file; commit + push.
- **M1:** pyproject, .gitignore, package skeleton, `constants.py`, `config.py` (strict YAML, presets, defaults),
  all `configs/` files incl. Appendix A universes. Then `pip install -e ".[dev]"`.
- **M2:** `sources/*`, `cleaning.py` + test_cleaning, test_sources.
- **M3:** `tokenizer.py` + test_tokenizer.
- **M4:** `dataset.py` + test_dataset.
- **M5:** `model.py` + test_model.
- **M6:** `train.py`, `registry.py`, CLI `train` / `models list` / `data *` / `new-*`.
- **M7:** `generate.py`, `baselines.py`, `metrics.py` + test_generate, test_metrics.
- **M8:** `evaluate.py`, `plots.py`, `forecast.py`, CLI `evaluate` / `forecast` / `pipeline`.
- **M9:** test_end_to_end passes. README complete, in plain English:
  - what it is, and honest expectations
  - install (`python -m venv .venv`, `pip install -e .`)
  - the 2-command quickstart: `marketgpt pipeline --model stocks_daily_small --final`, then
    `marketgpt forecast --model stocks_daily_small-final --symbol AAPL`
  - how to add a new dataset (`new-dataset`) or a universal model (`new-model` with several datasets)
  - how to read a fan chart
  - the disclaimer

## 17. Verification

1. `pytest` — all fast tests pass.
2. `pytest -m slow` — end-to-end on synthetic data. This confirms the model learns the known
   volatility/seasonality signal, and that there is no look-ahead.
3. Manual smoke test in the sandbox:
   1. `marketgpt pipeline --model synthetic_tiny --final`
   2. `marketgpt forecast --model synthetic_tiny-final --csv data/raw/synthetic/synthetic_hourly/SYN000.csv --horizon 24`
   3. `marketgpt models list`
   4. Inspect `report.md` and the fan charts.
4. Real data (user's machine, or after allowing the hosts in §0):
   1. `marketgpt pipeline --model stocks_daily_small --final`
   2. `marketgpt forecast --model stocks_daily_small-final --symbol AAPL`

   Expected: well-calibrated coverage, a positive CRPS skill vs the Gaussian random walk, a small positive
   edge vs the unigram, and direction accuracy ≈ 50–52%.

## 18. Known limitations and future extensions

**Limitations:**
- **Survivorship bias:** the universe is today's large caps.
- **Yahoo data:** `yfinance` is unofficial and rate-limited.
- **Negative prices:** these rows are dropped (e.g. WTI in April 2020).
- **Intraday on Yahoo:** only short history is available.

**Extensions** (the design has hooks for these):
- calendar tokens (hour/day-of-week) for intraday data
- OHLC range tokens
- multi-asset context (e.g. an index as a side channel)
- new Source adapters (Polygon, Databento, broker APIs)
- scaling studies with the `base`/`large` presets
- per-market fine-tuning via `init_from`

---

## Appendix A — Universes (write one row per symbol, in this order, header `symbol,asset_class`)

**`us_stocks_daily.csv`** (329 symbols).

`index`: ^GSPC ^DJI ^IXIC ^NDX ^RUT ^SOX

`etf`: SPY QQQ DIA IWM MDY EFA EEM EWJ EWZ FXI TLT IEF SHY LQD HYG AGG TIP GLD SLV USO UNG DBC XLB XLE XLF XLI XLK
XLP XLU XLV XLY VNQ SMH XBI KRE XHB XME GDX

`equity`:
- AAPL MSFT AMZN GOOGL META NVDA TSLA ORCL CSCO INTC IBM ADBE CRM QCOM TXN AMD AVGO MU AMAT LRCX KLAC ADI MCHP NXPI
  INTU ADP PAYX ACN HPQ NFLX EBAY ADSK CDNS SNPS FTNT NOW CTSH GLW APH TEL STX WDC NTAP AKAM FFIV VRSN ZBRA TER
- JPM BAC WFC C GS MS AXP BLK SCHW USB PNC COF BK STT MET PRU AIG ALL TRV CB PGR MMC AON SPGI MCO ICE CME BRK-B V MA
  AFL HIG L FITB KEY RF HBAN MTB BEN TROW NTRS IVZ
- JNJ UNH LLY MRK ABBV PFE ABT TMO DHR BMY AMGN GILD MDT SYK BSX ISRG CVS CI HUM ELV ZTS REGN VRTX BIIB BDX BAX CAH MCK
  IDXX A DGX LH RMD
- HD LOW MCD SBUX NKE TGT WMT COST PG KO PEP PM MO CL KMB GIS HSY MDLZ KHC SYY KR DG DLTR ROST TJX BBY EL CLX CHD MKC
  CPB HRL SJM TSN ADM YUM CMG DRI MAR HLT BKNG EXPE F GM HOG LEN DHI PHM NVR WHR ORLY AZO GPC TSCO ULTA
- GE HON MMM CAT DE BA LMT RTX NOC GD UNP CSX NSC UPS FDX EMR ETN ITW PH ROK DOV CMI PCAR WM RSG JCI LHX TXT SWK FAST
  GWW CTAS DAL LUV UAL
- XOM CVX COP EOG SLB HAL OXY PSX VLO MPC KMI WMB OKE DVN APA BKR
- NEE DUK SO D AEP EXC SRE XEL ED PEG WEC ES DTE ETR PPL AEE CMS CNP NI
- LIN APD SHW ECL DD NEM FCX NUE IP PPG VMC MLM BALL IFF ALB CF MOS
- T VZ TMUS CMCSA DIS CHTR TTWO OMC
- PLD AMT CCI SPG EQIX PSA O WELL AVB EQR VTR BXP

(Delisted or renamed tickers simply fail to download and are logged; the build continues.)

**`crypto_major.csv`** (all `crypto`): BTCUSDT ETHUSDT BNBUSDT XRPUSDT ADAUSDT DOGEUSDT SOLUSDT TRXUSDT LTCUSDT LINKUSDT
DOTUSDT AVAXUSDT BCHUSDT XLMUSDT ATOMUSDT ETCUSDT FILUSDT VETUSDT ALGOUSDT EOSUSDT NEOUSDT IOTAUSDT XTZUSDT THETAUSDT
ZECUSDT DASHUSDT UNIUSDT AAVEUSDT NEARUSDT ICPUSDT HBARUSDT QTUMUSDT ONTUSDT ZILUSDT BATUSDT ENJUSDT MANAUSDT
SANDUSDT AXSUSDT CHZUSDT
