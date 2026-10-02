# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this folder.

**Start here:** read `docs/HANDOFF.md` (this folder) before replying to the user. It has where the project stands,
the conversation history and decisions, how to work with this user, the public API, results, invariants, known
gaps and how to start the next piece of work. The user's strategy is in `docs/reference_price_action.md`
(Rule-Set A, lines 113–119).

`trading_gpt_v0/` is a **separate project** from MarketGPT (the repo root). It never imports `marketgpt`; useful
MarketGPT code was ported with an `# Adapted from marketgpt/...` comment. `docs/DESIGN.md` is the exact
specification (its §0 "Status" lists deviations); `README.md` is the user-facing guide. The user is non-technical:
plain English, design first, then lower-effort implementation; challenge them when you genuinely disagree.

## Commands (run from `trading_gpt_v0/`)

```bash
pip install -e ".[dev]"
python -m pytest                                   # fast tests (~30 s); slow tests excluded via addopts
python -m pytest tests/test_tg_env.py::test_partial_stop_and_hard_ceiling   # one test
python -m pytest -m slow                           # end-to-end on synthetic forex (~50 min; run in background)
tgpt pipeline --model syn_firm_bracket             # sandbox smoke run (in a scratch dir with configs/ copied in)
```

Use `python -m pytest` (a bare `pytest` may belong to another interpreter). Market-data hosts are blocked in the
cloud sandbox: verify with `synthetic_fx` (planted edge) and `synthetic_noedge`.

## Architecture

`sources/*` → `cleaning.prepare_bars` (regular trading-day grid, New York session clock) → `detectors.compute_shape`
(sessions, pools, sweeps, MSS, FVG, chains) → `features.build_features` (145 features, 18 level columns, aux targets)
→ `dataset` (day table, splits, sampler, windows) → `env.DayEnv` (one trading day) ← policies (`policy.TradingPolicy`
via `backtest.NeuralPolicy`, `baselines.Textbook/RandomTrader/DoNothing`) → `train`/`ppo` → `evaluate`, `signal`.

- **Every path is relative to the cwd**; tests use the `workdir` fixture.
- **Bearish detection = bullish detection on negated prices** (`detectors.run_side`); `features.py` maps back.
- **The market is exogenous:** features are precomputed once; the transformer encodes a whole day in one pass and a
  small head combines it with the position state each bar. All envs in a batch step in lockstep (`backtest.run_days`).
- **Actions** are a 13-int vector (`constants.ACTION_FIELDS`, −1 = inactive); the env supplies masks for every head.
  `firm` vs `flexible` is only a mask; `bar`/`bracket`/`mixed` change which heads are active and when the env asks
  for a decision.
- **Money** is a fraction of K inside the env; reports use % of K.

## Rules

- Keep all tests green; never loosen a threshold or skip a test. If the planted-edge test fails, follow the
  calibration ladder in DESIGN §16.
- `tests/test_tg_causality.py` is the look-ahead guard: features at bar t must not change when later bars are removed.
- Changing any feature formula or name requires bumping `FEATURE_VERSION` and rebuilding datasets.
- The position inputs (`N_POS`, which includes the cost input) are stored in checkpoints as `n_pos`; changing them
  means retraining every model (older checkpoints are refused).
- An addition that is off by default must not change existing results. New layers must not draw random numbers
  when created (`nn.Linear` does; use a zero-created parameter registered last, like `policy.ZeroLinear`). Prove
  it with a small bit-for-bit training comparison before running the slow suite.
- The do-nothing punishment (`training.do_nothing`, `docs/DESIGN_do_nothing.md`) is a learning signal only: never let
  it into the validation score, reports, `compare` or signals.
- Every design must say not just what to do but exactly how to implement it, leaving no room for ambiguity: the
  user lowers the reasoning effort for implementation, and a lower-effort model may deviate or guess badly at any
  gap. So designs ship tested per-milestone patches (`docs/patches/`) and a mechanical §A procedure; see HANDOFF
  §11.3.
- Fill rules stay worst-case (stop before target inside a candle; limit fills at the limit price).
- Do not import `marketgpt`.
- Load the `dataviz` skill before writing chart code.
- `data/`, `models/`, `runs/`, `signals/` and `*.pt` are git-ignored.
