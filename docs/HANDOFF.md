# MarketGPT — handoff for a new session

This document gets a new Claude session up to speed with no prior context. Read it fully before replying.
Then read `docs/DESIGN.md` (the exact specification) and `README.md` (the user-facing guide) as needed.

---

## 1. Where things stand (TL;DR)

- **MarketGPT is designed, built, tested and pushed.** It is a "GPT for prices": a decoder-only transformer
  that reads price + volume history as tokens and samples many plausible future price paths.
- **Repo and branch:**
  - GitHub repo: `dizenon/neural_network_finance`.
  - All work is on branch `claude/clever-franklin-vm7a6c`, which is also the repo's **default branch**.
  - No pull request has been opened (the user never asked for one).
- **Tests:** all green. 52 fast tests (`pytest`, ~10 s) and 4 slow end-to-end tests (`pytest -m slow`, ~2 min).
- **Only verified on synthetic data.** The cloud sandbox blocks the market-data hosts (HTTP 403 from the egress
  proxy). No real-market model has been trained yet.
- **Update (2026-10-02):** the "next thing" became **trading_gpt_v0**, a separate trading-signal model in the
  folder `trading_gpt_v0/`. It is designed, built and tested, and its Addition 1 (commission per lot) is
  implemented. The user's next goal is a second addition to trading_gpt_v0; read `trading_gpt_v0/docs/HANDOFF.md`
  for that work. The rest of this file is about MarketGPT.
- **Repo fix (commit `826f189`):** the ignore rule `models/` also matched `configs/models/`, so MarketGPT's 4 model
  configs (e.g. `synthetic_tiny.yaml`) had never been committed. The rule is now `/models/` and they are tracked.

## 2. The user: how to work with them

- **Non-technical.** They explain what they want through analogies. They framed the original request as
  "like an LLM, but for price and volume". Answer in plain English, use analogies, avoid unexplained jargon,
  and keep replies short.
- **Workflow they chose (keep using it unless they say otherwise):**
  1. At high reasoning effort, write a design document that leaves *no room for implementation ambiguity*:
     exact formulas, constants, files, function signatures, tests and milestones.
  2. Commit the design to `docs/`.
  3. The user then **lowers the reasoning effort** to save tokens, and asks for the implementation, which
     follows the design milestone by milestone.
  4. They explicitly invited pushback: *"If you genuinely disagree say so."* Give honest disagreement briefly
     when you have it.
- **Extensibility matters to them.**
  - Their original ask: start with US stocks, daily bars, but it must extend to *any* financial instrument.
  - It must be a **model factory**: train one model per dataset, or a **universal** model on a mix of datasets,
    on demand, and keep many named models.
  - Expect the same appetite for generality in whatever comes next.
- **They check understanding with precise questions.** Example: "at t0 it predicts t1, t2…; when t1 arrives,
  does it revise t2, t3…?" Confirm or correct precisely, with a tiny example.
- **Be honest about markets.**
  - Direction is near-unpredictable. The model's value is calibrated *ranges* (risk), not a crystal ball.
  - Say "not financial advice" where it matters. This message has been given consistently; stay consistent.

## 3. Conversation history (what was asked and decided)

1. **Original request.** Design from scratch, end to end, an LLM-like system that takes price and volume and
   predicts a series of future prices, "not only what but exactly how".
2. **Clarifications.**
   - Start with US stocks daily. Must generalize to any instrument.
   - Per-dataset and universal models on demand.
   - Deliverable first: design document only; implementation later at lower effort.
3. **Design written and committed:** `docs/DESIGN.md` (sections §0–§18 plus Appendix A universes).
4. **Implementation** of milestones M1–M9 at lower effort, each committed and pushed with tests green.
   Verified on synthetic data.
5. **Q&A already answered.** Stay consistent with these answers.
   - **"Does the model revise its forecast as new data comes?"**
     - Yes, but only when `marketgpt forecast` is **rerun** with the newer data. Nothing runs on its own.
     - The forecast is conditioned on the latest history, like an LLM re-reading a longer conversation. The
       volatility state and the context window both update.
     - The **learned weights stay frozen** until you retrain. To retrain:
       `data download` → `data build` → `train --model M --final --overwrite`. Every few months is plenty.
     - A demonstration was run on the synthetic model with the same seed and one extra bar. The 80% range was
       ±1.49% (1 bar) / ±5.68% (24 bars). After a calm bar it was ±1.36% / ±5.20%. After a −5% shock bar with
       3× volume it was ±2.46% / ±9.27%.
   - **"At t0 it predicts t1, t2…; when t1 arrives, does it revise t2, t3…?"**
     - Yes, when rerun. The new forecast starts from the actual t1 price, widens or narrows with how surprising
       t1 was, and rolls the horizon forward (t2…t21 for H = 20).
     - It is made fresh, not edited. Each t0 path branched through a possible t1, and the t1 forecast equals
       the continuation of the paths that went through what actually happened.
   - **Caveat given to the user.** During market hours, Yahoo's daily data includes today's *unfinished* bar,
     which the model treats as complete. Advise running forecasts after the close.
6. **Offers made but not accepted yet.** Only do these if the user asks.
   - Auto-skip today's unfinished bar.
   - A daily auto re-forecast after the close that keeps a log of how forecasts changed.
   - A web-page version of the design doc.
   - Opening a pull request.

## 4. Environment facts (cloud sandbox)

- 4 CPUs, 15 GB RAM, no GPU. Python 3.11.
- Working versions: torch 2.14 (CPU use of the default PyPI wheel), numpy 2.4, pandas 3.0, scipy 1.17.
- **Install:** `pip install -e ".[dev]"`. torch comes from PyPI, which is a large download.
  `download.pytorch.org` is blocked, so the CPU-only wheel index is unavailable.
- **Network:**
  - PyPI is reachable.
  - **Blocked (403):** `query1/query2.finance.yahoo.com`, `fc.yahoo.com`, `data.binance.vision`, `stooq.com`,
    `api.binance.com`.
  - To use real data in the sandbox, the user must allow those hosts in the environment's network settings.
    Otherwise real data runs on their own machine.
- **Git:**
  - Remote `origin` = `https://github.com/dizenon/neural_network_finance`.
  - Pushes print a harmless "push negotiation failed" warning; verify with `git ls-remote origin <branch>`.
  - `data/`, `models/`, `forecasts/` and `*.pt` are git-ignored: trained models and data never get committed.
- **Tests and smoke runs:**
  - Every test chdirs into a temp dir via the `workdir` fixture, because all paths are relative to the cwd.
  - For manual smoke runs, copy `configs/` into a scratch dir and run there. For example:
    `marketgpt pipeline --model synthetic_tiny --final` takes ~3–4 min on CPU.

## 5. What MarketGPT is (one-page technical summary; details in `docs/DESIGN.md`)

**Pipeline**

```
data download → data/raw/<source>/<interval>/<SYMBOL>.csv                  (canonical bars)
data build    → data/datasets/<dataset>/                                  (tokens + states + splits)
train         → models/<model>/                                           (best.pt, last.pt, card, log)
evaluate      → models/<model>/eval/<split>/                              (report.md, metrics.json, charts)
train --final → models/<model>-final/                                     (retrained on ALL data)
forecast      → forecasts/<model>/<SYMBOL>_<last-bar-date>/               (paths.csv, summary.csv, fan_chart.png)
```

**Data sources** (`src/marketgpt/sources/`)
- `yahoo`: yfinance; any Yahoo instrument (stocks, ETFs, `^GSPC`, `EURUSD=X`, `CL=F`, `BTC-USD`).
- `binance`: data.binance.vision monthly/daily zips. Handles µs timestamps from 2025 on.
- `csv`: the user's own files, with flexible column names; prefers Adj Close.
- `synthetic`: GARCH(1,1)-t + 24-bar volatility seasonality + MA(1), with known ground truth.

**Cleaning** (`cleaning.py`)
- Sort, dedup (keep the last row), and drop closes ≤ 0.
- Volume ≤ 0 → NA.
- Split into segments at gaps longer than max(30 bars, 5 days).
- Drop segments shorter than `min_bars`.
- A segment has no volume if more than 20% of its volume values are NA.

**Tokenizer v1** (`tokenizer.py`): fixed, analytic, no fitting, shared by every model ever trained.
- **Return token:**
  - z = log return ÷ causal EWMA volatility (λ = 0.94), clipped to ±8.
  - 129 tokens: 64 equal-probability bins per side (under a unit-variance Student-t with ν = 5), plus ZERO
    (id 64) for "no move". A ZERO bar leaves σ unchanged.
  - Warm-up: at least 64 bars and 10 nonzero returns.
- **Volume token:**
  - u = log volume minus its EWMA mean (λ = 0.95), clipped to ±5.
  - 16 bins plus NA (id 16).
- **Exactly invertible.** `advance()` turns sampled tokens back into prices and volumes with the same state
  updates. A test proves the round trip is token-exact.
- Changing *any* tokenizer constant means a new version: rebuild all datasets and retrain all models.
  `check_same_spec` enforces this.

**Model** (`model.py`)
- GPT-style decoder: pre-LayerNorm, RoPE, SDPA attention, KV cache.
- Input per position = return-token embedding + volume-token embedding + interval embedding + asset-class
  embedding.
- Two heads:
  - a 129-way next-return head;
  - a 16-way next-volume head conditioned on the next return (exact joint likelihood p(r)·p(v|r)).
- Presets:

  | preset | parameters | context length |
  |---|---|---|
  | tiny | 135,249 | 128 |
  | small (default) | 877,585 | 256 |
  | base | 14.6M | 512 |
  | large | 86.5M | 1024 |

**Training** (`train.py`)
- Next-bar cross-entropy (return + volume) on random full-length windows sampled uniformly.
- Dataset mixtures by weight.
- AdamW with warmup + cosine schedule.
- Early stopping on validation return cross-entropy.
- `--resume` and `--overwrite` flags.
- `--final` retrains from scratch on all data (all splits, held-out symbols included) for
  best_step × (all tokens / train tokens) steps, capped at 3×.

**Splits (honest evaluation)**
- By date. `us_stocks_daily`: train ≤ 2018-12-31, validation 2019–2021, test 2022+.
- About 1 in 10 symbols is held out entirely ("unseen"), chosen by a sha256 hash of the symbol.

**Generation** (`generate.py`)
- Samples N paths autoregressively (temperature 1, no top-k).
- Context = the last (context length − horizon) tokens, so the horizon must be ≤ context length − 64.

**Evaluation** (`evaluate.py`)
- **Next-bar likelihood:** model vs a no-context unigram baseline ("edge" in nats and bits), by year too.
- **Path forecasts** at 1/5/20 bars ahead (1/6/24 for hourly data), model vs two baselines:
  - "no-context" unigram rollout;
  - Gaussian random walk with EWMA volatility.
- **Metrics:** scaled CRPS and skill vs baselines, coverage of 50/80/90% ranges, PIT histograms, direction
  accuracy with a Wilson confidence interval, and volatility rank correlation.
- The report includes plain-English sentences, fan charts, a calibration chart and a PIT chart.

**Synthetic results** (the evidence it works; roughly reproducible)
- Next-bar edge ≈ +0.19 nats vs the no-context baseline, the same for seen and unseen instruments.
- 80% ranges contained the outcome 77–81% of the time (ideal 80%).
- CRPS about 9% better than the random walk 1 bar ahead and ~5% at 6 bars. The skill fades to about 0 at 24 bars.
- Direction ≈ 52–54% one bar ahead (the synthetic data has a small one-step signal). Beyond that it is a coin
  flip: 44–51%, within noise (see the confidence-interval caveat in §8).
- **Leakage control passed:** trained on i.i.d. random tokens, the model gained no edge.

## 6. Code map and public API (for building on top)

| module | key entry points |
|---|---|
| `constants.py` | `INTERVALS`, `ASSET_CLASSES` (list index = embedding id), `SOURCES`, `CALENDARS`, `IGNORE=-100`, `MarketGPTError` |
| `config.py` | `load_dataset_spec(name)`, `load_model_spec(name)`, `resolve_arch/resolve_train(spec)`, `resolve_eval(spec, interval, context_len)`, `PRESETS`, `TRAIN_DEFAULTS`, `EVAL_DEFAULTS` (strict YAML: unknown keys are errors) |
| `sources/*` | `get_source(name).download(spec, force)`, `yahoo.fetch_recent(sym, iv)`, `binance.fetch_recent(sym, iv, n_bars)`, `csv_import.parse_user_csv(path)`, `base.read_universe/sanitize_symbol/raw_dir` |
| `cleaning.py` | `clean_bars(df, interval, min_bars, max_na_volume_frac) -> list[Segment(suffix, ts, close, volume, has_volume)]` |
| `tokenizer.py` | `Tokenizer(TokenizerSpec())`, `.encode_series(ts, close, volume, has_volume) -> Encoded`, `.advance(price, sigma, m, vol_active, rt, vt, uu_r, uu_v)`, `.decode_ret/.decode_vol` |
| `dataset.py` | `build_dataset(name)`, `load_dataset(name) -> TokenDataset`, `TrainSampler`, `eval_windows`, `collate_windows`, `select_origins(ds, split, group, horizon, stride, max_origins, seed)`, `origin_context(ds, si, o, L, H)` |
| `model.py` | `MarketGPT(arch, tok_spec)`, `.forward(ret_in, vol_in, interval_id, asset_id, past=None, use_cache=False, pos_offset=0) -> (logits_ret, h, past)`, `.volume_logits(h, ret_next)`, `compute_loss(model, batch, reduction)`, `expected_param_count(arch)` |
| `train.py` | `train_model(name, resume, overwrite, final, max_steps, device)`, `nll_over_windows(...)`, `resolve_device` |
| `generate.py` | `sample_paths(model, tok, contexts, horizon, n_paths, temperature=1.0, seed=0, device="cpu") -> Paths(prices, volumes, ret_tok, vol_tok)`, each shaped `[n_contexts, n_paths, horizon]`. All contexts in one call must have **equal length** |
| `baselines.py` | `unigram_rollout(tok, contexts, unigram, H, N, seed) -> Paths`, `gaussian_random_walk(contexts, H, N, seed) -> prices` |
| `metrics.py` | `crps_samples`, `coverage`, `interval_width`, `pit_values`, `direction_hits`, `wilson`, `vol_rank_corr` (samples `[M, N]`, outcomes `[M]`) |
| `evaluate.py` | `evaluate_model(name, split, device) -> Path` |
| `forecast.py` | `run_forecast(model_name, symbol=None, csv=None, horizon=None, n_paths=200, temperature=1.0, seed=0, source=None, interval=None, asset_class=None, out=None, device=None) -> out_dir` |
| `registry.py` | `load_model(name, device) -> (model, tokenizer, ckpt)`, `list_models()`, `read_card/write_card`, `load_checkpoint` |
| `plots.py` | `plot_fan`, `plot_calibration`, `plot_pit`, `plot_training_curves` (static PNGs; reference data-viz palette, light theme) |
| `cli.py` | argparse CLI: `data download/build/info`, `new-dataset`, `new-model`, `train`, `evaluate`, `forecast`, `models list`, `pipeline` |

**A context** (the "prompt" for generation) is a dict with these keys:
- `ret`, `vol`: token arrays
- `interval_id`, `asset_id`
- `price`, `sigma`, `m`: the state after the last bar
- `vol_active`
- `origin_context` also adds `future`: the realized closes, for evaluation

**Checkpoint (`best.pt`)** keys:
- `model_state`, `arch`, `tokenizer`, `model_spec`, `step`, `best_val_ce_ret`
- `datasets`: a list of `{name, weight, interval, calendar, source, unigram, symbols}`, where `symbols` maps
  each symbol to its asset class
- `last.pt` also has the optimizer and RNG state.

**Processed dataset** files:
- `ret_tok.npy`, `vol_tok.npy`, `ts.npy`, `close.npy`, `sigma.npy`, `m.npy`, `z.npy`
- `meta.json` with `spec`, `tokenizer`, `unigram` and a `series` list. Each series has `symbol`,
  `base_symbol`, `asset_class`, `interval`, `has_volume`, `offset`, `length`, `train_end`, `val_end`,
  `holdout`, `first_ts`, `last_ts`.

**Verified snippets** (both ran successfully against a trained model):

```python
import numpy as np
from marketgpt.registry import load_model
from marketgpt.dataset import load_dataset, origin_context, select_origins
from marketgpt.generate import sample_paths

model, tok, ckpt = load_model("synthetic_tiny", device="cpu")
L, H = model.arch.context_len, 24

# A) simulate futures at historical points of a built dataset (for backtests / research)
ds = load_dataset("synthetic_hourly")
origins = select_origins(ds, "test", "seen", horizon=H, stride=24, max_origins=10, seed=0)
contexts = [origin_context(ds, si, o, L, H) for si, o in origins]
paths = sample_paths(model, tok, contexts, horizon=H, n_paths=200, seed=0)   # prices: (10, 200, 24)

# B) simulate futures from any raw price series (logic mirrors forecast.run_forecast)
from marketgpt.cleaning import clean_bars
from marketgpt.constants import ASSET_CLASSES, INTERVALS
from marketgpt.sources.csv_import import parse_user_csv

seg = clean_bars(parse_user_csv("prices.csv"), "1h", 1, 0.2)[-1]
enc = tok.encode_series(seg.ts, seg.close, seg.volume, seg.has_volume)
t0 = min(len(enc), L - H)
ctx = {"ret": enc.ret_tok[-t0:].astype(np.int64), "vol": enc.vol_tok[-t0:].astype(np.int64),
       "interval_id": INTERVALS.index("1h"), "asset_id": ASSET_CLASSES.index("other"),
       "price": float(enc.close[-1]), "sigma": float(enc.sigma[-1]), "m": float(enc.m[-1]),
       "vol_active": bool(seg.has_volume and np.isfinite(enc.m[-1]))}
one = sample_paths(model, tok, [ctx], horizon=H, n_paths=200, seed=0)       # prices: (1, 200, 24)
```

**Suggestion:** snippet B duplicates logic inside `forecast.run_forecast`. If a new component needs it,
extract it into a shared helper, e.g. `context_from_bars(...)`, rather than copying it again.

## 7. Invariants — do not break these

- **Tests stay green.** Never loosen a threshold or skip a test to get green (`docs/DESIGN.md` §15). The
  important ones:
  - tokenizer causality and round-trip
  - KV-cache equals the full forward pass
  - right-padding invariance
  - exact parameter counts
  - the i.i.d.-token leakage control
- **No look-ahead.** Tokenizer state is strictly causal. Training windows stay inside the train split.
  Held-out symbols never train.
- **Tokenizer v1 is shared by every model.** Changing it means a version bump plus rebuilding and retraining
  everything.
- **Evaluation honesty.** Out-of-sample only; always compared with the baselines; the test split is used for
  reporting, not tuning.
- **Final models (`*-final`) have no out-of-sample data.** `evaluate` refuses them; quote the parent's report.
- **Checkpoints load with `weights_only=False`** (local, trusted files only). Never load untrusted `.pt` files.

## 8. Known limitations and quirks (honest list)

- **No real-market data verified yet.** The yfinance path is tested only with a mocked yfinance. The Binance
  path is tested only with parser fixtures and URL generation. The first real run may surface API quirks.
- **Unfinished bar during market hours:** for daily Yahoo data, today's bar is included and treated as
  complete.
- **Survivorship bias:** the stock universe (329 symbols, `configs/universes/us_stocks_daily.csv`) is today's
  large caps. Delisted tickers fail to download; they are logged and skipped.
- **Refreshing data is manual.** `pipeline` downloads only when a raw dir is missing or empty, and builds only
  when the dataset is missing. To refresh, run `data download` (Yahoo skips files under 24 h old unless
  `--force`), then `data build`.
- **Overwrite guard:** `train` and `pipeline` refuse an existing model dir unless `--overwrite` or `--resume`
  is given.
- **Forecast output folders** are named `<SYMBOL>_<date of last bar>`. For intraday data, several runs on one
  day overwrite each other.
- **Memory for large presets on CPU:** evaluation generates up to `gen_batch_rows = 1024` rows at once. For
  `base`/`large` on CPU the KV cache can need ~13 GB or more; lower `evaluation: {gen_batch_rows: ...}` in the
  model YAML.
- **Direction confidence intervals are too narrow when forecasts overlap.** The Wilson interval assumes
  independent forecast origins. When `origin_stride` < horizon, consecutive forecasts share outcome bars, so
  the intervals come out too narrow and can look "significant" when they aren't. Example: the synthetic model's
  44% direction accuracy at 24 bars. A block or HAC correction, or stride ≥ horizon, would fix it.
- **Final model card:** `datasets[].n_train_tokens` shows the total across the mixture, not per dataset
  (cosmetic).
- **Intraday weekday calendars** (e.g. hourly stocks) get no estimated future dates in forecasts; they show
  steps only.
- **Deviations from the design** are listed in `docs/DESIGN.md` §0 "Status": the sampler returns extra
  `dataset`/`start` keys, and final retraining caps warmup at half its step count.

## 9. Starting the next piece of work

1. Ask the user what they want to build on top of MarketGPT, and what decision or outcome it should support.
   Use the AskUserQuestion tool with 2–4 plain-English options when choices are real.
2. Keep their workflow:
   - a no-ambiguity design doc in `docs/`, e.g. `docs/DESIGN_<feature>.md`, with its own milestones and tests;
   - commit it and stop;
   - they lower effort; implement milestone by milestone with tests green;
   - commit and push after each milestone.
3. Reuse MarketGPT through its public API (§6). Do not fork the tokenizer or model.
4. Verify in the sandbox with synthetic data (`synthetic_hourly` / `synthetic_tiny`) unless the user enables
   the market-data hosts.
5. Load the `dataviz` skill before writing any chart code.

**Idea starters** (not decided; only if the user wants suggestions):
- a risk dashboard (value-at-risk, probability of a drawdown) from simulated paths
- a portfolio simulator combining several instruments
- a strategy backtester that uses the forecast fan
- scheduled daily forecasts with a log of how each forecast changed
- alerts when the forecast range widens sharply

The design already has hooks for:
- calendar tokens
- OHLC range tokens
- multi-asset context
- new data-source adapters
- per-market fine-tuning via `init_from`

## 10. Commands cheat sheet

```bash
pip install -e ".[dev]"                                   # install (torch is a big download)
pytest                                                    # 52 fast tests (~10 s)
pytest -m slow                                            # 4 end-to-end tests (~2 min)
marketgpt pipeline --model stocks_daily_small --final     # real US stocks (needs Yahoo network access)
marketgpt forecast --model stocks_daily_small-final --symbol AAPL
marketgpt pipeline --model synthetic_tiny --final         # sandbox-friendly smoke run (~3-4 min)
marketgpt forecast --model synthetic_tiny-final --csv data/raw/synthetic/synthetic_hourly/SYN000.csv
marketgpt models list
marketgpt new-dataset --name fx_daily --source yahoo --interval 1d --universe configs/universes/fx.csv \
    --train-end 2018-12-31 --val-end 2021-12-31
marketgpt new-model --name mix --datasets "us_stocks_daily:1,crypto_hourly:1" --preset small
```
