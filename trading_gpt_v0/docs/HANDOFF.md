# trading_gpt_v0 — handoff for a new session

This document gets a new Claude session up to speed with no prior context. Read it fully before replying.

**Reading order**
1. This file.
2. `trading_gpt_v0/docs/DESIGN.md`, the exact specification (§0 "Status" lists deviations).
3. `trading_gpt_v0/README.md`, the user-facing guide.
4. `trading_gpt_v0/docs/reference_price_action.md`, the user's strategy document (Rule-Set A is at lines 113–119).

For the older sibling project, MarketGPT (the repo root), read `docs/HANDOFF.md` at the repo root.

---

## 1. Where things stand (TL;DR)

- **trading_gpt_v0 is designed, built, tested and pushed.**
  - It is a "GPT for trading signals": it reads 5-minute candles (time + open/high/low/close) and outputs actions.
  - It keeps the *shape* of the user's ICT strategy (Rule-Set A): session → higher-timeframe (HTF) bias →
    liquidity sweep → market-structure shift (MSS) → fair value gap (FVG) → entry.
  - It learns *how* to realise each piece from profit (reinforcement learning on replayed history).
- **Repo and branch:**
  - Repo `dizenon/neural_network_finance`; branch `claude/clever-franklin-vm7a6c` (also the default branch).
  - No pull request has been opened (never asked for).
  - Everything is pushed; the working tree was clean when this was written.
- **Code location:**
  - Everything is in the folder `trading_gpt_v0/`: a separate Python package `trading_gpt_v0`, CLI `tgpt`, about
    5,900 lines including tests.
  - It **never imports `marketgpt`**. Useful MarketGPT code was ported with `# Adapted from marketgpt/...`
    comments.
- **Tests (run from `trading_gpt_v0/`):**
  - 62 fast tests: `python -m pytest`, about 25 s.
  - 5 slow end-to-end tests: `python -m pytest -m slow`, **about 45 min**. All green.
- **Only verified on synthetic data.** The sandbox blocks market-data hosts. No real-market model exists yet.
- **Addition 1** (commission per lot, plus a cost input the model sees) is **implemented**.
  - The design is `docs/DESIGN_lot_commission.md`; the patches in `docs/patches/` are kept as a record.
- **The user's second addition** is not described yet. Ask about it after Addition 1. Do not assume.

## 2. The user: how to work with them

- **Non-technical.** They explain through analogies ("like an LLM, but for …"). Answer in plain English, short,
  with analogies; avoid unexplained jargon.
- **Workflow (keep it unless they say otherwise):**
  1. At high effort, write a design document that leaves **no room for implementation ambiguity**: exact formulas,
     constants, files, function signatures, tests and milestones.
     - It was done in plan mode: write the plan file, then copy it verbatim to `docs/…`, commit, push and stop.
     - If ExitPlanMode errors with "not in plan mode", plan mode has already ended: just commit the design.
  2. The user **lowers the reasoning effort** and says "implement …". You then implement milestone by milestone,
     tests green, and commit and push after each milestone.
- **Challenge them** whenever you genuinely disagree. This is their own rule (repo-root `CLAUDE.md`). Say it plainly
  and briefly, explain why, and offer the alternative, before doing the work.
- **List only real concerns.** In this session I put "needs candles, not just price" under concerns, although the
  design already used candles. They asked "have you not designed it to use candles? why is it a concern?". Keep
  confirmations ("I read 'price' as candles") separate from concerns.
- **Their answers often reshape the design.** When asked with AskUserQuestion they type rich "Other" answers.
  Their exits answer created the three management models and "close X%". Ask before finalising big designs, and
  fold their ideas in faithfully.
- **They value generality:** any instrument, a model factory, universal models, toggles (firm/flexible),
  model-chosen realisation, costs that can be switched on later, sizing as a % of initial capital K.
- **Be honest about markets.** Direction is near-unpredictable; retail ICT claims are unverified (their own
  reference document says so). "The model learns to mostly do nothing" is a valid outcome. Say "not financial
  advice" where it matters.
- **Reassure with facts.** When their browser crashed they asked "check for any damage". The answer was based on
  `git status`, a local-vs-remote check and running processes. Nothing was lost: work runs in the cloud container,
  not the browser.
- **They compact sessions** and ask for a handoff first, as now. Keep this file current after big changes.

## 3. Conversation history (this session, in order)

1. The user asked for a summary of the MarketGPT handoff, ran `/init` (which improved the root `CLAUDE.md`), and
   added the rule "Challenge whenever you genuinely disagree" to `CLAUDE.md`.
2. **The request** (lightly trimmed; their words):
   > "marketgpt inspired me about an idea… marketgpt is like an llm… So I want this time trading_gpt_v0 which
   > takes time and price and outputs trading signals within the shape of the rule-set a. It doesnt have to
   > strictly obey the exact rules such as trading only at 1hour discount or take-profit target 1:2 or counting
   > only asian session high/low and pivots as liquidity sweep target. For instance it can count london session
   > high/low as liquidty sweep target. The list isnt exhaustive, it is illustative dont restrict to these. I just
   > want the system to keep the shape of the strategy: session, htf bias, liq sweep at ltf, mss at ltf, fvg at
   > ltf, entry at ltf. (Make a toggle for the shape: firm or flexible, flexible being that model decides what
   > peice of shape to keep and firm being that the pieces cannot be dropped). How the shape is realised exactly
   > is decided by the model. It will be trained as such: given the input, time and price data, it generates
   > trading signal: do nothing, short/long at price x, (if it is already in a trade) hold the trade or close the
   > trade. The generated positive profit is its reward to learn. You can ignore costs for now, yet make it so
   > that cost data can be included alongside time and price data in case I want it in future. I want for now
   > only trading signal generating model. Position sizing can be some percentage (the model decides at each
   > trade) of some initial capital, K, to enable the model to learn making profit without blowing up an account.
   > Plan everything from scratch to the end. You can use pieces of marketgpt. The code of trading_gpt_v0 must be
   > seperated from the marketgpt. So create a folder for it and everthing about it will be done there. I will
   > have a lower effort level claude implement the plan…"
3. **Q&A decisions:**
   - *Flexible mode:* **"Anything can be dropped."** The model may enter on any bar.
   - *Reward:* **account growth with caution** (log-utility; the knob is `caution`, default 10).
   - *Exits (their own idea, verbatim essence):*
     - Replace "close the trade" with **"close some percentage (decided by the model) of the position"**.
     - Build **three models** for trade management:
       - **pure bar-by-bar**
       - **pure stop-target**: "do nothing, short/long with stop-loss at x and take-profit at y, (at stop loss or
         take profit level) close some percentage of the trade and place new stop-loss and take profit"
       - **mixed**: "as the model was deciding bar-by-bar suddenly it switches to stop-target placement and the
         mirror"
   - *Market:* "Lets start with forex but make the system able to be trained in other financial instruments as
     well like marketgpt."
4. **The design** was written and committed as `trading_gpt_v0/docs/DESIGN.md` (commit `328e147`).
   - The honest notes in its §0 were given to the user: candles; the model may learn to do nothing; costs off
     flatter results; a partial close at the stop is capped at 1.5× risk; RL overfits.
   - The user then asked the candles question (see §2).
5. **"implement trading_gpt_v0"** at lower effort: milestones T1–T9, commits `2bf4ca9`…`266bf3f`.
   - Bugs found and fixed:
     - the high/low repair in cleaning
     - live signals treated the last bar *in the file* as the end of the trading day (now uses the calendar)
     - two test-script mistakes
6. The browser crashed mid-run; there was no damage (see §2).
7. The user said they wanted an *addition* and asked for this handoff before compacting.
8. **Addition 1**, after the compaction. Their words:
   > "I want two things. Lets do them one by one. Firstly, I would like to add lump-sum commission as well in
   > addition to percentage commission which is implemented, if I am not mistaken. For example, i want the system
   > to be able to simulate a commission cost of 2.5$ per lot."
   - One question was asked: should the model also *see* the costs? They chose **"Let it see costs
     (Recommended)"**, accepting that older models must be retrained.
   - Mid-design they added: *"make sure that the design does not just tell what to do but also how to implement it
     exactly leaving no room for ambiguity, since i will have a lower effort model implement the design"*. Hence
     the exact code and the per-milestone patches.
   - The design was prototyped in a scratch copy (all fast tests passed) and committed.
   - It was then implemented as milestones L1–L3 by applying the patches.

## 4. The user's strategy: Rule-Set A (verbatim)

From `docs/reference_price_action.md`, lines 113–119. The full document also has Rule-Sets B and C and a cited
literature review.

> **RULE-SET A — ICT Liquidity-Sweep + FVG Day-Trader (5-min EUR/USD).** Fully mechanized Silver Bullet / SMC
> day-trading model.
> - **Session filter:** signals only during NY AM killzone 07:00–10:00 ET (or Silver Bullet 10:00–11:00 ET /
>   14:00–15:00 ET). Convert to broker/UTC with DST handling.
> - **Confluence entry (all five required):**
>   1. **HTF bias**: on 1H, price is in discount (below 50% of the last dealing range) for longs, premium for shorts.
>   2. **Liquidity sweep**: a 5-min wick takes out the Asian-session high/low or a prior swing, then closes back
>      inside within 1–3 bars.
>   3. **Market-structure shift**: a 5-min body close beyond the last opposing micro-swing (BOS/CHoCH).
>   4. **Fresh FVG**: a bullish (C1.high < C3.low) or bearish (C1.low > C3.high) gap forms in the displacement leg.
>   5. **Entry** = limit order at the FVG proximal edge, inside the killzone.
> - **Stop-loss:** beyond the swept swing extreme (or the far side of candle-1 of the FVG) + 2-pip buffer.
> - **Take-profit:** opposite liquidity pool (prior session high/low); minimum floor 1:2 R; time-exit at session
>   close.
> - **Position size:** risk 0.5–1% of equity; lots = (equity × risk%) ÷ (stop-pips × pip-value).

The code implements this literally as the **textbook baseline** (`baselines.Textbook`) and uses it as the warm
start.

## 5. Environment facts (cloud sandbox)

- **Machine:** 4 CPUs, ~15 GB RAM, no GPU, Python 3.11, torch 2.14 (CPU), numpy 2.4, pandas 3.0.
- **Install:** `cd trading_gpt_v0 && pip install -e ".[dev]"`. It is already installed in this container; reinstall
  after a fresh container.
- **Network:** PyPI works. Yahoo, Binance (`data.binance.vision`) and Stooq are blocked (HTTP 403). Use the
  synthetic datasets here.
- **Git:**
  - Pushes print a harmless "push negotiation failed"; verify with `git ls-remote origin <branch>`.
  - `data/`, `models/`, `runs/`, `signals/` and `*.pt` are git-ignored, so **no trained model or dataset is in
    the repo**. Recreate them with the commands in §12.
- **Containers restart:** files persist, but scratch dirs (`/tmp/...`) may vanish. Run experiments in a scratch dir
  with `configs/` copied in, because all paths are relative to the cwd.
- **Measured timings on 4 CPUs:**

  | task | time |
  |---|---|
  | `data import --dataset synthetic_fx` | ~8 s |
  | `data build --dataset synthetic_fx` (4 series × 520 days × 288 bars) | ~25 s |
  | tiny training for `syn_firm_bracket` (200 pre-train + 200 warm-start steps + 300 PPO iterations at ~1.3 s each) | ~8 min |
  | `evaluate --split test` (348 series-days), firm/bracket | ~1 min |
  | slow smoke test for `syn_firm_bar` (train 5 iterations + evaluate + replay + signal) | ~75 s |
  | slow smoke tests for `syn_firm_mixed` + `syn_flex_bracket` together | ~16 min |
  | slow test suite | ~45 min |

  The 20 random-trader runs dominate evaluation time.
- Use `python -m pytest`, not a bare `pytest`. Use Monitor-style `until …; do sleep …; done` waits; a plain
  `sleep N` gets blocked.

## 6. What trading_gpt_v0 is (technical summary; details in DESIGN.md)

**Pipeline** (all paths relative to the cwd, run from `trading_gpt_v0/`):

```
tgpt data import  → data/raw/<dataset>/<SYMBOL>.csv           canonical UTC candles (+volume, spread)
tgpt data build   → data/datasets/<dataset>/                  features.npy [N,145], levels.npy [N,18], aux.npy,
                                                               OHLC/atr/ts arrays, days.npy, meta.json
tgpt train        → models/<model>/                           best.pt, last.pt, train_log.csv, model_card.json,
                                                               training_curves.png
tgpt evaluate     → models/<model>/eval/<val|test>/           report.md, metrics.json, trades.csv, daily.csv, charts
tgpt train --final → models/<model>-final/                    retrained on train+val days for best_iter iterations
tgpt signal / replay / compare / models list / pipeline / new-dataset / new-model
```

**Data and calendar** (`sources/*`, `timeutil.py`, `cleaning.py`)
- **Sources:**
  - `csv`, with formats `generic`, `histdata` (EST fixed UTC−5, 1-minute files), `metatrader` (needs `data_tz`;
    usually `ny_plus_7`) and `dukascopy`
  - `binance` (ported from MarketGPT)
  - `synthetic`: forex-like 5-minute candles with session volatility and an optional **planted edge**. After a
    sweep of the London low/high during 07:00–10:00 ET, a drift of 0.3σ per bar runs for 36 bars.
- **Trading day:** FX runs 17:00→17:00 New York time (288 bars on 5m). The label is the date the day ends.
- **Grid:** bars sit on a regular grid with forward-filled gaps (flagged). Days with more than 20% filled bars are
  not used as episodes. Live mode does not fill into the future.

**Shape detectors** (`detectors.py`; every value at bar t uses only bars ≤ t)
- ATR(14, Wilder).
- Fractal swings of orders 1, 2 and 3, each known only k bars after its pivot.
- HTF: 1h and 4h bars aligned to the day start; dealing-range position `pd`; HTF trend; previous-day range.
- **Pools:**
  - Asia (20–24 ET), London (02–05) and NY AM (07–10) session highs/lows, valid after each session ends
  - previous-day high/low
  - 5m order-2 swing pools (96-bar lookback)
  - 1h swing pools (5 days)
- **Sweep:** a wick through a pool, then a close back inside within 1–3 bars.
- **MSS:** the first close beyond the latest unbroken swing (orders 1–3).
- **FVG:** the 3-candle rule; removed once touched.
- **Chain:** active sweep + MSS since the sweep + FVG in the leg. A **chain event** fires when the chain is complete
  and some piece fires on that bar.
- **Mirror trick:** bearish logic = bullish code run on negated prices (`run_side`).

**Features** (`features.py`, version `f1`)
- 145 per bar:
  - candle shape (8), time and the 6 killzone flags (11), HTF (8)
  - pools: distance, valid and taken (32)
  - events per side (38), state per side (38)
  - chain events and bias flags (10)
- 18 level columns per bar: sweep extreme, FVG near/mid/far/c1, MSS level, swing, two nearest pools; for each side.
- Aux targets: the 12-bar forward return, max favourable move and max adverse move, in ATRs.

**Environment** (`env.py`, `DayEnv`: one trading day)
- **Decision kinds:**
  - `entry`: when flat. Firm mode needs a firm candidate = chain event ∧ any of `firm_windows` ∧ any of
    `firm_bias_rules`. Flexible mode allows any bar.
  - `mgmt`: in a position. bar/mixed are asked every bar; bracket only after a stop or target partially filled.
  - `none`
- **Timing:** decide at the close of bar i; act from bar i+1.
  - Market orders fill at the next open (cancelled if that gaps beyond the stop).
  - Limit orders fill at the limit, live 6 bars, and never fill on the last bar.
  - In a limit order's fill bar only adverse levels count.
- **Worst-case fills:**
  - gap checks at the open
  - the stop before the target inside a candle
  - the target only if nothing adverse happened in that bar
- **Sizing and risk:**
  - Risk sizing: `q = min(f/d0, 30/price)` and `f_eff = q·d0`.
  - Each trade has a **hard stop** so its total loss ≤ 1.5 × `f_eff` (recomputed after partial closes).
  - A 3% daily loss flattens and blocks further entries that day.
  - Everything is flat at the calendar's last bar.
- **Costs:** half-spread on every fill; slippage on market and stop fills; commission × notional
  (`commission_rate`) and/or money per lot per side (`commission_per_lot`).
  - The per-lot amount is converted to the price currency: X/USD as is, USD/X by the price, crosses by
    `commission_fx`.
  - Gross P&L is tracked too, and the trade log has `commission_pct`.
  - All costs are zero by default.
  - Dataset costs are read from the dataset YAML at training time.
- **Reward:** the per-bar change of `u(P) = (100/L)·ln(1+L·P)`, with L = caution = 10 and P = the day's P&L as a
  fraction of K. Rewards telescope to `u(P_day)`.

**Actions and masks**
- **The action vector** has 13 ints (`constants.ACTION_FIELDS`):
  `type, entry, size, mode, sl, slfrac, tp, tpfrac, mtype, msl, mslfrac, mtp, mtpfrac` (−1 = inactive).
- **Menus** (`constants.py`):

  | menu | items |
  |---|---|
  | entry (8) | market, fvg_near/mid/far, mss_retest, pull 0.25/0.5/1 ATR |
  | stop (9) | sweep, fvg_c1, swing, atr 0.5–4 |
  | target (9) | r1–r6, pool_1/2, none |
  | stop fractions | 0.5 / 1 |
  | target fractions | 0.25 / 0.5 / 1 |
  | size menu | 0.25 / 0.5 / 1 / 2 % of K |
  | management types | hold, close_25/50/100, set_levels, remove_levels |

- The env gives a mask for every head. The stop and target masks are indexed by the entry item.

**Policy** (`policy.py`)
- A causal transformer encoder: Linear(145→d) + asset-class embedding + RoPE blocks (ported from MarketGPT).
- A trunk on h ⊕ position features (the first 20) ⊕ level features (36). The 21st position feature, `cost_atr`
  (round-trip cost ÷ ATR), enters through its own zero-start layer `cost_in` (`ZeroLinear`), so with costs off
  training is bit-for-bit identical to before Addition 1.
- Masked categorical heads sampled in a fixed order; side-specific entry heads. Every model has every head.
- **Presets:**

  | preset | d_model | layers | heads |
  |---|---|---|---|
  | tiny | 64 | 2 | 2 |
  | small | 128 | 4 | 4 |
  | base | 256 | 6 | 8 |

  Context = 96 prefix + 300 day bars.

**Training** (`train.py`, `ppo.py`)
1. **Pre-training** on the aux targets.
2. **Warm start** = behaviour cloning of the textbook policy; non-trivial rows are weighted 20×.
3. **PPO:** GAE λ 0.95, γ 1, clip 0.2, KL early stop, entropy decaying 0.01→0.001, aux loss 0.1.
4. Early stopping on the greedy validation utility, using a fixed validation subset (rng 12345). Firm mode samples
   only days that have a chain event.
5. The card notes "did not beat doing nothing on validation" when the best validation utility ≤ 0.

**Evaluation** (`evaluate.py`, `metrics.py`, `backtest.py`)
- **Policies compared** per dataset × group (seen/unseen):
  - the model (greedy, with a 20% drawdown kill switch)
  - the textbook
  - 20 random traders with the model's entry rate
  - doing nothing (= 0)
- **Statistics:**
  - a 5-day block bootstrap gives the 95% range of mean daily P&L, and the paired difference vs the textbook
  - the break-even cost in pips
  - realisation shares: entry/stop/target/window/swept pool
  - piece presence in trades vs on all bars
- **Outputs:** `report.md` in plain English, plus `equity.png`, `r_hist.png`, `monthly.png`, `realization.png`,
  `pieces.png` (flexible only) and `trade_1..6.png`.

**Live use** (`signal.py`)
- `tgpt signal` takes a CSV of recent candles (≥ 6 days) and an optional position JSON, and prints the action for
  the last closed bar, e.g. "LONG: buy limit … stop … target … (closes 50%)".
- `tgpt replay` runs a model over any candle file.

## 7. Code map and public API (for building additions)

| module | key entry points |
|---|---|
| `constants.py` | menus, `ACTION_FIELDS` and `A` (field → index), `WINDOW_NAMES`, `POOL_KINDS`, `BIAS_RULES`, `DETECTOR`, `scaled_detector(interval)`, `TGPTError` |
| `config.py` | `DatasetSpec`, `ModelSpec`, `ArchSpec`, `TrainSpec`, `TradingSpec`; `load_dataset_spec(name)`, `load_model_spec(name)`, `dataset_spec_from_dict`, `model_spec_from_dict`, `resolve_arch(spec, interval)`, `resolve_train`, `resolve_trading`, `resolve_costs(spec, ds_costs)`, `dataset_costs(name, built_costs)`; `TRADING_DEFAULTS`, `TRAIN_DEFAULTS`, `PRESETS`, `COSTS_DEFAULT` (strict YAML) |
| `timeutil.py` | `to_utc(values, data_tz)`, `session_clock(ts_utc, calendar) -> (minute, label, keep)`, `day_grid(label, calendar, interval_min)`, `label_to_date`, `date_to_label` |
| `sources/` | `get_source(name).import_data(spec, force)`, `csv_import.parse_file(path, fmt, data_tz, spread_scale)`, `csv_import.read_raw(path)`, `synthetic.generate_series(i, cfg)`, `binance.fetch_symbol(...)` |
| `cleaning.py` | `prepare_bars(df, spec, live=False) -> Bars` (arrays + `days` DataFrame) |
| `detectors.py` | `compute_shape(bars, spec, det) -> dict` (raw per-side outputs) |
| `features.py` | `build_features(bars, spec) -> {features, levels, atr, aux}`, `FEATURE_NAMES`/`FI`, `LEVEL_NAMES`/`LI` |
| `dataset.py` | `build_dataset(name)`, `load_dataset(name) -> TGDataset` (`.days`, `.a[...]` mmaps, `.series`, `.day_rows(splits)`), `series_arrays(bars, spec)`, `DaySampler`, `val_subset`, `make_windows(picks, datasets, prefix_bars)` |
| `env.py` | `make_day(arrays, start, end, trading, costs, pip, …, asset_class, lot_size) -> DayData`, `DayEnv(day, trading, management, shape)` with `.kind() .observe() .masks() .step(action) .round_trip_cost(i) .day_pnl .trades`, `utility(P, caution)`, `firm_candidates(feats, trading)`, `fx_pair(symbol)`, `lot_commission_terms(costs, symbol, asset_class, lot_size)`, `check_lot_commission(datasets, costs_list)` |
| `policy.py` | `TradingPolicy(arch, n_sizes)` with `.encode(x, asset_id)`, `.run_heads(h, pos, lv, masks, kinds, style, actions=None, greedy=False, gen=None) -> (actions, logp, entropy, value)`, `.aux(h)` |
| `baselines.py` | `Textbook(management)`, `RandomTrader(management, p_enter, seed)`, `DoNothing()`, `blank(n)` |
| `backtest.py` | `run_days(policy, datasets, picks, trading, management, shape, costs_list, record=False) -> DayRun(daily, trades, opportunities, entries, records, rewards)`, `NeuralPolicy(model, management, device, greedy=True)`, `apply_kill_switch(daily, trades, max_dd)` |
| `ppo.py` | `gae`, `rollout`, `ppo_update`, `pretrain_step`, `collect_demos`, `bc_step` |
| `train.py` | `train_model(name, resume, overwrite, final, iters, device)`, `resolve_device`, `Context` |
| `registry.py` | `load_policy(name, device) -> (model, ckpt)` (ckpt has `trading`, `costs`, `management`, `shape`, `datasets[].spec`, `n_pos`), `check_n_pos`, `read_card`, `write_card`, `list_models` |
| `metrics.py` | `wilson`, `max_drawdown`, `profit_factor`, `break_even_pips`, `cost_pips`, `block_bootstrap_ci`, `paired_diff_ci`, `daily_metrics`, `trade_metrics` |
| `evaluate.py` | `evaluate_model(name, split, device) -> out_dir`, `compare_models(names, split)` |
| `signal.py` | `run_signal(model, csv, position=None, …)`, `run_replay(model, csv, start, end, …)`, `MemDataset` (one in-memory series shaped like `TGDataset`) |
| `plots.py` | `plot_training_curves`, `plot_equity`, `plot_r_hist`, `plot_monthly`, `plot_realization`, `plot_pieces`, `plot_trade` (reference palette: blue model, orange textbook, aqua random) |
| `cli.py` | `main(argv)`; every user error is a `TGPTError` → `error: …`, exit 1 |

**A policy** is any object with `prepare(picks, datasets)` and `act(rows) -> dict(actions=[n,13])`, where
`rows = [(b, env, obs)]` and `obs = {kind, pos, lv, masks, bar}`. That is the extension point for new strategies
and baselines.

**Verified snippets** (all three ran against a trained `syn_firm_bracket` in a scratch dir):

```python
import numpy as np
from trading_gpt_v0.backtest import NeuralPolicy, apply_kill_switch, run_days
from trading_gpt_v0.baselines import Textbook, blank
from trading_gpt_v0.config import TradingSpec, load_dataset_spec
from trading_gpt_v0.constants import A
from trading_gpt_v0.dataset import load_dataset, series_arrays
from trading_gpt_v0.registry import load_policy

# A) backtest the model and the textbook on test days of a built dataset
ds = load_dataset("synthetic_fx")
picks = [(0, int(r)) for r in ds.day_rows(splits=(2,))]           # (dataset index, day row); 2 = test
model, ckpt = load_policy("syn_firm_bracket", "cpu")
trading = TradingSpec(**ckpt["trading"])
style, shape, costs = ckpt["management"], ckpt["shape"], ckpt["costs"]
res = run_days(NeuralPolicy(model, style, "cpu"), [ds], picks, trading, style, shape, costs)
daily, trades = apply_kill_switch(res.daily, res.trades, trading.max_drawdown_stop)
tb = run_days(Textbook(style), [ds], picks, trading, style, shape, costs)

# B) a custom policy: go long at every firm candidate, market entry, 1-ATR stop, 2R target
class LongEveryCandidate:
    def prepare(self, picks, datasets):
        pass
    def act(self, rows):                                            # rows = [(b, env, obs)]
        a = blank(len(rows))
        for r, (_, env, obs) in enumerate(rows):
            if obs["kind"] == "entry":
                a[r, A["type"]] = 1 if obs["masks"]["type"][1] else 0
                if a[r, A["type"]] == 1:
                    a[r, A["entry"]], a[r, A["size"]] = 0, 1            # market, 0.5% risk
                    a[r, A["sl"]], a[r, A["slfrac"]] = 4, 1             # atr_1 stop, closes 100%
                    a[r, A["tp"]], a[r, A["tpfrac"]] = 2, 2             # r2 target, closes 100%
            else:
                a[r, A["mtype"]] = 3                                    # bracket event: close all
        return dict(actions=a)
mine = run_days(LongEveryCandidate(), [ds], picks, trading, "bracket", "firm", costs)

# C) features for any raw candle file (what signal/replay do)
from trading_gpt_v0.cleaning import prepare_bars
from trading_gpt_v0.sources.csv_import import parse_file
spec = load_dataset_spec("synthetic_fx")
bars = prepare_bars(parse_file("SYN000.csv", "generic", "UTC"), spec, live=True)
arrays = series_arrays(bars, spec)       # features [N,145], levels [N,18], atr, OHLC, ts, ...
```

## 8. Results so far (synthetic data only)

**Planted edge** (`syn_firm_bracket`, tiny, firm + bracket, 300 PPO iterations):
- **Validation:**
  - The warm start reached utility 0.018/day.
  - PPO dipped below zero around iterations 50–100: entropy rose from 0.35 to 1.7 and KL ran above target, so it
    was exploring.
  - It then climbed to a **best of 0.239 at iteration 250** (+0.30% of K per day). The textbook scored 0.007.
- **Test (348 unseen series-days):**
  - **+89.9% of K**, with a 95% range per day of +0.14% to +0.36% (convincingly positive).
  - The textbook made +33.9%; the random median was −15.0%; the model beat all 20 random traders.
  - 438 trades (6.3 per week), win rate 50% (45–54), average R 0.21, profit factor 1.81, worst drop 9.7%.
  - Break-even cost 3.0 pips.
- **Its realisation:**
  - entry `market` 47% (the planted drift rarely retraces to fill the gap)
  - stop `atr_2` 61%
  - target `r1` 65%
  - swept pool `ltf_swing` 79%
- In firm mode every trade had all the shape pieces (a test asserts this).

**No edge** (`syn_noedge_bracket`, 150 iterations, pure noise):
- Test: −37.2% (95% range per day −0.23% to +0.02%), 327 trades; the textbook made −36.6% and the random median
  −19.3%.
- So it found **no phantom profit**, which means no look-ahead.
- **But the selected checkpoint still trades.** The best checkpoint was iteration 0 (the warm start, i.e. textbook
  imitation, validation utility −0.124).
- The card says "did not beat doing nothing on validation", but **nothing forces it to stand aside** (see §10).

**Current reference: the rerun of 2026-10-02.**
- **What it was:** the full slow suite on the Addition 1 code. Zero-cost training is bit-for-bit the earlier code's.
  The figures above came from an earlier session.
- **Planted edge:**
  - best validation 0.3705 at iteration 300
  - test **+103.9%**, with a 95% range per day of +0.151% to +0.426%, over 358 trades
  - the textbook made +33.9% and the median random trader −8.7%
- **No edge:**
  - test −11.5%, with a 95% range per day of −0.063% to −0.011%, over 172 trades; the textbook made −36.6%
  - the card again says "did not beat doing nothing on validation"

## 9. Invariants — do not break these

- **Tests stay green.** Never loosen a threshold or skip a test. If the planted-edge test fails, follow DESIGN
  §16's ladder: more iterations, then plant strength 0.45, then debug. Never tune around a failure.
- **No look-ahead.** `tests/test_tg_causality.py` requires features and levels at bar t to be bit-identical when
  later bars are removed. Decisions at the close of bar i act from bar i+1. Aux targets are labels only.
- **Worst-case fills stay worst-case:** the stop before the target inside a candle, limits fill at the limit
  price, and in the fill bar of a limit order only adverse levels count.
- **Feature version.** Changing any feature formula or name means bumping `FEATURE_VERSION` and rebuilding
  datasets. Checkpoints store the feature version; `TGDataset` refuses a mismatch.
- **Honest evaluation:**
  - The test split is for reporting only; validation picks checkpoints.
  - Always compare with the textbook, random traders and doing nothing.
  - `-final` models refuse `evaluate`.
- **Separation:** nothing in `trading_gpt_v0/` imports `marketgpt`, and nothing in MarketGPT depends on
  trading_gpt_v0.
- Load the `dataviz` skill before any chart code. Checkpoints load with `weights_only=False` (local trusted files
  only).
- **Position inputs.** `N_POS` (21, including the cost input) is stored in checkpoints as `n_pos`. Changing the
  position inputs means retraining every model; older checkpoints are refused.

## 10. Known limitations, gaps and quirks (honest list)

- **No real-data run yet.**
  - The HistData, MetaTrader and Dukascopy parsers are tested with small fixtures only; Binance with parser
    fixtures only.
  - Real time-zone quirks may surface on the first real import.
- **No "stand aside" fallback.**
  - A model that did not beat doing nothing on validation still trades. The warning lives only in
    `model_card.json["notes"]`.
  - **The report (`report.md`) and `tgpt signal` do not show that warning yet.** This is an easy, valuable fix.
- **PPO only exercised at the tiny preset on synthetic data.** It is noisy early on (the dip described above).
  `small`/`base` and real data are untried, and hyperparameters are untuned for real data.
- **Firm candidates are permissive by design.** There are ~26 chain events per day per side on synthetic data,
  because MSS of orders 1–3 and FVGs of any size count; the model learns to filter.
  - Stricter "firm" knobs: `trading.firm_windows` and `trading.firm_bias_rules` (model YAML).
  - Detector constants (`DETECTOR`) need a feature-version bump.
- **Evaluation is slow** for flexible models in particular (an entry decision on every flat bar), mainly because
  of the 20 random traders, each a full backtest.
- **Signal:**
  - The user must keep the position JSON in sync with their broker.
  - Pending (unfilled) limit orders are not supported.
  - `trades_today` defaults to 1 when a position is given.
  - Bracket models give a management decision only with `"event": true`.
  - Parsing uses the model's first dataset's `csv_format`/`data_tz` unless `--format`/`--tz` are given.
- **Trading limits:**
  - One position per instrument; no adding to a position; flat at the end of the day.
  - No news calendar; no portfolio risk across instruments.
  - P&L is in the quote currency (currency conversion ignored).
- **Commission and costs:**
  - Crosses convert the per-lot commission with one fixed `commission_fx` rate.
  - A model is evaluated only with the costs it was trained with.
  - `signal`/`replay` take the symbol, pip size and lot size from the file name. Name files after the symbol
    (`EURUSD.csv`), otherwise the dataset defaults apply.
- **The planted-edge test depends on luck in the starting weights.** A prototype that shifted the random
  initialisation (costs off, nothing else changed) made +43% instead of +89.9% on the test days and failed the test
  (daily range −0.009% to +0.26%). The current code keeps the initialisation unchanged, so the test passes as
  before. A sturdier test (several seeds, or more iterations) is a possible follow-up.
- **Kill switch and replay quirks:**
  - The 20% drawdown kill switch is applied after the fact in backtests (exact, because sizing uses a fixed K).
  - `replay` marks every day of the file as "test".
- **DESIGN §0 Status** lists the six deliberate deviations: the mirror trick, an extra hard-stop check after a
  gapped partial stop, the calendar-based end of day, piece presence over all bars, the bracket signal needing
  `event: true`, and HistData `raw_interval` 1m.

## 11. Starting the next piece of work (the user's additions)

0. **Addition 1 is implemented.** Next, ask about the user's second addition, using the steps below.
1. **Ask what the addition is**, and what decision or outcome it should support. Use AskUserQuestion with 2–4
   plain-English options when the choices are real. Expect a rich "Other" answer that reshapes things, and fold
   it in.
2. **Keep their workflow:**
   - write a no-ambiguity design for the addition (e.g. `trading_gpt_v0/docs/DESIGN_<feature>.md`, or a new
     section with its own milestones and tests)
   - commit and push it, then stop
   - they lower the effort and say "implement …"
   - implement milestone by milestone, tests green, pushing after each
3. **Build on the public API (§7).** New strategies and baselines are just policies (`prepare`/`act`). New inputs
   mean new features (bump `FEATURE_VERSION`, extend `features.py`, keep the causality test passing) or new level
   columns. New actions need new menus plus env masks and heads (all models have all heads; `init_from` requires
   the same arch, features and size menu).
4. **Verify in the sandbox** with `synthetic_fx` / `synthetic_noedge` and tiny models. Run the slow suite before
   claiming success; it takes ~45 min, so run it in the background.
5. **Ready hooks and ideas** (not decided; offer only if useful):
   - surface the "did not beat doing nothing" warning in report/signal, or add an automatic stand-aside fallback
   - costs on by default
   - MarketGPT forecast features as inputs
   - Rule-Set B (pin bar / engulfing) or C (supply-demand / patterns) as new shapes (see the reference doc)
   - order blocks / OTE as extra realisations
   - multi-day holds
   - a broker connector
   - walk-forward retraining

## 12. Commands cheat sheet (from `trading_gpt_v0/`)

```bash
pip install -e ".[dev]"
python -m pytest                                         # 62 fast tests, ~25 s
python -m pytest -m slow                                 # 5 end-to-end tests, ~45 min
python -m pytest tests/test_tg_env.py::test_partial_stop_and_hard_ceiling   # one test
python -m pytest -m slow -k smoke                        # one slow group (needs -m slow)

# sandbox experiment: copy configs into a scratch dir first (paths are relative to the cwd)
S=<scratch>/run && mkdir -p $S && cp -r configs $S/ && cd $S
tgpt data import --dataset synthetic_fx && tgpt data build --dataset synthetic_fx
tgpt train --model syn_firm_bracket                      # ~8 min on 4 CPUs
tgpt evaluate --model syn_firm_bracket --split test      # report in models/syn_firm_bracket/eval/test/report.md
tgpt signal --model syn_firm_bracket --csv recent.csv [--position pos.json] [--drop-last]
tgpt replay --model syn_firm_bracket --csv file.csv [--from 2022-11-01 --to 2022-12-31]
tgpt compare --models syn_firm_bracket,syn_firm_bar,syn_firm_mixed
tgpt models list
tgpt new-model --name x --datasets "synthetic_fx:1" --preset tiny --shape flexible --management mixed

# real data (user's machine): HistData EUR/USD M1 files in data/import/histdata/
tgpt pipeline --model eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed --final
```
