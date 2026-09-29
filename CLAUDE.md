# CLAUDE.md

**Start here:** read `docs/HANDOFF.md` before replying. It has:
- where the project stands
- how to work with this user (non-technical; plain English; design-first, then lower-effort implementation)
- the code map and public API
- invariants and known limitations

`docs/DESIGN.md` is the exact specification. `README.md` is the user-facing guide.

**Project:** MarketGPT is a GPT-style model for price and volume series. It tokenizes bars, trains a
decoder-only transformer, and samples future price paths. Package: `src/marketgpt/`. CLI: `marketgpt`.

**Setup and checks**
- Install: `pip install -e ".[dev]"`
- Fast tests: `pytest` (52 tests, ~10 s). Slow end-to-end tests: `pytest -m slow` (~2 min).
- In this sandbox, market-data hosts (Yahoo, Binance) are blocked. Verify with the synthetic dataset and model
  (`synthetic_hourly` / `synthetic_tiny`).

**Rules**
- Keep all tests green. Never loosen a threshold or skip a test to pass.
- Do not change tokenizer v1 constants. Doing so needs a version bump and a rebuild and retrain of everything.
- Build new features on the public API (`docs/HANDOFF.md` §6). Do not fork the tokenizer or model.
- Load the `dataviz` skill before writing chart code.
