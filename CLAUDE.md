# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Current focus (as of 2026-10-02): `trading_gpt_v0/`.** Addition 1 (commission per lot) is implemented. Addition 2
(a learning toggle that can punish doing nothing) is designed in `trading_gpt_v0/docs/DESIGN_do_nothing.md`;
implement it only when the user says so, by following its §A. Read `trading_gpt_v0/docs/HANDOFF.md` first.

**For MarketGPT work, start here:** read `docs/HANDOFF.md` before replying to the user. It covers:
- where the project stands and what the user wants next
- how to work with this user: non-technical, plain English, design-first, then lower-effort implementation
- the public API, the invariants and the known limitations

`docs/DESIGN.md` is the exact specification; its §0 "Status" lists deviations. `README.md` is the user-facing guide.

`trading_gpt_v0/` is a separate project; when working there, read `trading_gpt_v0/CLAUDE.md` and
`trading_gpt_v0/docs/DESIGN.md`.

## Commands

```bash
pip install -e ".[dev]"                     # torch comes from PyPI (download.pytorch.org is blocked here)
python -m pytest                            # fast tests (~10 s); slow tests are excluded via addopts
python -m pytest -m slow                    # 4 end-to-end tests: train on synthetic data (~2 min)
python -m pytest tests/test_tokenizer.py::test_edges_and_mirror          # one test
python -m pytest -m slow tests/test_end_to_end.py::test_evaluation_calibrated   # one slow test needs -m slow
marketgpt pipeline --model synthetic_tiny --final   # sandbox smoke run (~3–4 min); run in a scratch dir with configs/ copied in
```

- Use `python -m pytest`. A bare `pytest` on PATH may belong to another interpreter that lacks the dependencies.
- No linter or formatter is configured.

## Architecture (the big picture)

Pipeline: `sources/*` → `cleaning.py` → `tokenizer.py` → `dataset.py` → `train.py` / `model.py` → `generate.py` →
`evaluate.py` / `forecast.py`. `cli.py` wires them up as `data download|build|info`, `train`, `evaluate`,
`forecast`, `models list`, `pipeline`, and `new-dataset` / `new-model`.

- **Every path is relative to the current working directory.** That covers `configs/`, `data/`, `models/` and
  `forecasts/`. Tests use the `workdir` fixture in `tests/conftest.py`, which chdirs into a temp directory and
  writes YAMLs there. New tests that touch files must do the same.
- **Config-driven factory.** A dataset is `configs/datasets/<name>.yaml`; a model is `configs/models/<name>.yaml`,
  naming one or more datasets with weights. Loading is strict: unknown keys raise `MarketGPTError`. Presets and
  defaults live in `config.py`. Evaluation settings are resolved per dataset, by interval.
- **One shared tokenizer is the lingua franca.**
  - Each bar becomes a return token (129: log return ÷ causal EWMA volatility, binned) and a volume token
    (16 + NA).
  - `Tokenizer.encode_series` (history → tokens) and `Tokenizer.advance` (sampled tokens → prices) are exact
    inverses that share the same state updates for `sigma` and `m`. A change to one must be mirrored in the
    other; the round-trip test enforces this.
  - The tokenizer spec is stored in every dataset and checkpoint and checked for equality. That is what lets
    datasets mix and models fine-tune from each other.
- **The model is a plain GPT decoder** with a KV cache. Its inputs are return, volume, interval and asset-class
  embeddings. It has a return head and a volume head conditioned on the next return. Generation prefills the
  context once, then steps with the cache. Python-side numpy state (`price`, `sigma`, `m`) is carried alongside
  through `advance`.
- **A "context"** is the prompt for generation: a dict with `ret`, `vol`, `interval_id`, `asset_id`, `price`,
  `sigma`, `m` and `vol_active`.
  - `dataset.origin_context` builds one from a built dataset and adds `future` for evaluation.
  - `forecast.run_forecast` builds one from raw bars.
  - `sample_paths` requires all contexts in a call to have equal length.
- **Checkpoints are self-describing.** `best.pt` carries `arch`, `tokenizer`, `model_spec` and per-dataset
  metadata (interval, calendar, source, unigram, symbol → asset class). Forecasting needs only the checkpoint,
  never the YAMLs. `-final` models have no YAML and refuse `evaluate`.
- **Honest evaluation is structural.**
  - Splits are by date per series. Held-out symbols are chosen by sha256 and never produce training windows.
  - Every path metric compares the model with two baselines (`baselines.py`): a unigram rollout and a Gaussian
    random walk.

## Rules

- Challenge the user whenever you genuinely disagree with a request or decision. Say so plainly and briefly,
  explain why, and offer the alternative. Do this before doing the work, not after.
- Every design must say not just what to do but exactly how to implement it, leaving no room for ambiguity. The
  user lowers the reasoning effort for implementation to save tokens, and a lower-effort model may deviate or guess
  badly wherever the design has a gap. Give exact code, file paths, test contents, expected test counts and commit
  messages. In `trading_gpt_v0/`, ship tested per-milestone patches and a mechanical §A procedure
  (`trading_gpt_v0/docs/HANDOFF.md` §11.3).
- Keep all tests green. Never loosen a threshold or skip a test to get green.
- The end-to-end tests are the guards against look-ahead: the i.i.d.-token leakage control, plus the causality,
  KV-cache and padding tests.
- Do not change tokenizer v1 constants. That needs a version bump plus a rebuild and retrain of everything.
- Build new features on the public API (`docs/HANDOFF.md` §6); do not fork the tokenizer or model.
- Load the `dataviz` skill before writing chart code.
- Market-data hosts (Yahoo, Binance) are blocked in this sandbox. Verify with `synthetic_hourly` /
  `synthetic_tiny`.
- `data/`, `models/`, `forecasts/` and `*.pt` are git-ignored.
