# Addition 1 — commission per lot, and the model sees costs

**Status:** designed on 2026-10-02; **not implemented yet**. Implement it when the user says "implement", by
following **§A exactly**.

**This document holds two things:**
- **§A, the procedure.** It is mechanical: apply three ready patches, run the tests, commit and push.
- **§0–§12, the explanation.** What each patch changes and why, with the exact code. Use these sections to review
  the change, and for the hand-edit fallback in §A.4.

**The code was prototyped and tested before this document was committed:**
- The patches in `docs/patches/` were generated from the prototype, byte for byte.
- After L1: 60 fast tests passed. After L2: 62 fast tests passed.
- A small train → evaluate → replay → signal run with costs on worked.
- The full slow suite passed (5/5); details in §12.
- With costs off, training was shown to be bit-for-bit identical to the code before this addition (§4).

**What wins when sources differ:** the patch beats the prose in this document, and this document beats `DESIGN.md`.
`DESIGN.md` itself is updated in L3.

---

## A. How to implement — follow literally, in order

### A.1 Before you start (once)
1. Work from the repository root (the folder that contains `trading_gpt_v0/`), on the branch
   `claude/clever-franklin-vm7a6c`.
   - `git status --short` must print nothing. If it prints anything, stop and ask the user.
   - Then `git pull origin claude/clever-franklin-vm7a6c`.
2. Make sure the package is installed: `cd trading_gpt_v0 && pip install -e ".[dev]" && cd ..`. Repeat this after
   a fresh container.
3. Take the baseline: `cd trading_gpt_v0 && python -m pytest -q; cd ..`.
   - It must end with `52 passed, 5 deselected`.
   - Use `python -m pytest`, never a bare `pytest`.

### A.2 Each milestone: the same five steps
For milestone `M` (L1, then L2, then L3), with `P = trading_gpt_v0/docs/patches/lot_commission_M.patch`:

1. `git apply --check P` must print nothing. If it prints an error, go to §A.4.
2. `git apply P`.
3. `git status --short` must list exactly the files in the table in §A.3 (`M` = modified, `??` = new file).
4. Run the tests the table names. They must show exactly the expected count, with no failures and no errors.
5. Commit and push:
   1. `git add` the files listed in the table.
   2. `git commit` with the message from the table, followed by the session's attribution lines.
   3. `git push -u origin claude/clever-franklin-vm7a6c`.
   - If the push fails because of the network, retry after 2, 4, 8 and 16 s.
   - The message "push negotiation failed" is harmless. Confirm the push with
     `git ls-remote origin claude/clever-franklin-vm7a6c`, which must equal `git rev-parse HEAD`.

### A.3 The milestones

| M | what it does (sections) | `git status --short` after applying | tests (run in `trading_gpt_v0/`) | commit message |
|---|---|---|---|---|
| **L1** | settings, commission per lot in the simulator, cost input, refusal of older checkpoints, signal/replay, cost text in the report (§2, §3, §4, §5, §7, `_costs_on`/`_costs_text` of §8) | `M` `src/trading_gpt_v0/{backtest,config,constants,env,evaluate,policy,registry,signal,train}.py`, `M` `tests/test_tg_env.py`, `M` `tests/test_tg_policy.py`, `??` `tests/test_tg_costs.py` | `python -m pytest -q` → `60 passed, 5 deselected` | `trading_gpt_v0 L1: commission per lot; the model sees trading costs` |
| **L2** | costs read from the dataset YAML, final models keep their parent's costs, cost lines in the report (§6, the rest of §8, §9.3, §9.5) | `M` `src/trading_gpt_v0/{config,evaluate,metrics,train}.py`, `M` `tests/test_tg_ppo.py`, `M` `tests/test_tg_end_to_end.py`, `M` `configs/models/syn_firm_bar.yaml`, `??` `tests/test_tg_cost_report.py` | `python -m pytest -q` → `62 passed, 5 deselected` | `trading_gpt_v0 L2: costs from dataset YAML; cost lines in the report` |
| **L3** | docs (§10) | `M` `README.md`, `M` `CLAUDE.md`, `M` `docs/DESIGN.md`, `M` `docs/HANDOFF.md`, `M` `docs/DESIGN_lot_commission.md` (all under `trading_gpt_v0/`) | `python -m pytest -q` → `62 passed, 5 deselected`; commit and push; **then the slow suite (§A.5)** | `trading_gpt_v0 L3: docs for addition 1` |

All paths in the table are inside `trading_gpt_v0/`. `git add` them with that prefix, e.g.
`git add trading_gpt_v0/src trading_gpt_v0/tests trading_gpt_v0/configs` for L1 and L2, and
`git add trading_gpt_v0/README.md trading_gpt_v0/CLAUDE.md trading_gpt_v0/docs` for L3.

### A.4 If `git apply --check` fails (should not happen)
It means a file changed after this design was committed.

**Do not:**
- use `--reject`, `--3way` or a forced merge
- edit the patch
- change any test's expected value

**Do instead:**
1. Run `git apply -v --check P` to see which file and hunk fail.
2. Make that milestone's edits by hand.
   - The patch file is the exact target: lines starting with `-` are removed, lines starting with `+` are added,
     and the other lines are context to find the place.
   - §2–§9 show the same edits as readable code.
3. Run the milestone's tests. They must show the table's count.
4. Commit as usual, and tell the user in one sentence that the patch did not apply and why.

### A.5 After L3: the slow suite, then the report to the user
1. **Run the slow suite in the background.** From `trading_gpt_v0/` run
   `python -m pytest -m slow -q --basetemp=/tmp/tgpt_slow > /tmp/tgpt_slow.log 2>&1` (about 45 minutes on 4 CPUs).
   - Wait with a Monitor-style `until …; do sleep 60; done` loop, not a plain `sleep`.
   - It must end with `5 passed`.
   - The trained test models are kept under `/tmp/tgpt_slow/e2e0/models/`.
2. **If `test_learns_planted_edge` fails:**
   1. With costs off, training is identical to before this addition (§4). In this container it should reproduce
      the prototype numbers in §12. Compare `/tmp/tgpt_slow/e2e0/models/syn_firm_bracket/model_card.json`
      (`training.best_iter`, `training.best_val_utility`) with §12. If they differ, first check that `git diff`
      of `policy.py` against the L1 commit is empty.
   2. If they match §12 and the test still fails, follow DESIGN §16's ladder and change nothing else:
      - Set `training: {iters: 600}` in `configs/models/syn_firm_bracket.yaml` and rerun that test.
      - If it still fails, set the plant `strength` to `0.45` in `configs/datasets/synthetic_fx.yaml` and rerun.
      - If it still fails, there is a bug: debug env fills, features and masks. Never loosen a threshold.
   3. Commit any config change with the message `trading_gpt_v0: planted-edge calibration (DESIGN §16)` and push.
3. **If any other slow test fails:** debug it. Do not skip, mark xfail or loosen anything.
4. **Tell the user, in plain English and briefly:**
   - what changed (§1)
   - how to switch it on, e.g. `costs: {commission_per_lot: 2.5}` in a model YAML
   - that older models must be retrained
   - the test results
   - then ask about their second addition

---

## 0. Context

### 0.1 The request (the user's words)
> "I want two things. Lets do them one by one. Firstly, I would like to add lump-sum commission as well in addition
> to percentage commission which is implemented, if I am not mistaken. For example, i want the system to be able
> to simulate a commission cost of 2.5$ per lot."

**Q&A.** *"Should the model also see the costs when it decides, or only feel them in its profit?"* The user chose
**"Let it see costs (Recommended)"**. The option text they agreed to said that models trained before this change
must be retrained, and that the tool says so.

**Later instruction from the user:** *"make sure that the design does not just tell what to do but also how to
implement it exactly leaving no room for ambiguity, since i will have a lower effort model implement the design"*.
That is why §A, the patches and the exact code exist.

The user's **second addition** is not described yet. Ask about it after this one.

### 0.2 Decisions (told to the user in plain words)
1. **New setting `commission_per_lot`:** money per lot, in addition to the existing `commission_rate` (a share of
   notional). Both can be on at once.
2. **Charged per side.** It is charged on every fill: the opening fill and every closing fill. A partial close pays
   its share, so a full round trip costs 2 × the amount. If a broker quotes the round trip, the user enters half.
3. **Scales with size.** A lot is `lot_size` units of the instrument (the universe's `lot_size` column; 100,000 for
   forex). A 0.4-lot trade pays 0.4 × the amount on each side. It is not a flat fee per order.
4. **Currency.** A new setting `commission_currency` (default `USD`) gives the currency of the amount. It is
   converted into the instrument's price currency, the currency every profit is computed in (§3.2):
   - pairs priced in that currency (EUR/USD): used as is, exactly
   - pairs that start with it (USD/JPY): converted with the pair's own price, exactly
   - crosses (EUR/JPY with a dollar commission): a fixed rate the user gives in `commission_fx`. Without one, the
     tool stops with a message that says what to add.
5. **The model sees costs.** Position input #21, `cost_atr`, is the cost of a round trip at this candle (spread,
   slippage and commission) divided by the ATR. A fixed amount per lot weighs much more in a quiet hour than at the
   New York open. With this input the model can learn to skip trades or use wider stops when costs bite.
   - The input enters the network through its own small layer, which starts at zero and draws no random numbers.
   - So **with costs off, a model trains exactly as it did before this addition**: same starting weights, same
     updates, same results.
6. **The report shows what costs did:**
   - the result before costs
   - how much the costs took, and how much of that was commission
   - the average cost of a round trip in pips, next to the existing break-even cost
7. **Two related fixes found while designing this:**
   - **Costs in a dataset YAML were only read when the dataset was built**, so changing them meant a rebuild, and
     forgetting that silently trained without them. Costs are a simulation setting, so they are now read from the
     dataset YAML when training starts (§6). A `-final` model keeps its parent's costs exactly.
   - **The break-even sentence read "a round-trip cost above −8.49 pips would erase the profit"** when trades lost
     money even before costs. It now says so plainly (§8).

### 0.3 Honest notes
- **Older models must be retrained.** The policy gets a new layer, and checkpoints from before this change are
  refused with a clear message (§5). One simple rule; there are no real-market models yet.
  - Datasets do **not** need a rebuild: `features.npy` is unchanged and `FEATURE_VERSION` stays `f1`.
- **A model is evaluated with the costs it was trained with.** Train with the costs you expect to pay.
- **The planted-edge test depends on luck in the starting weights.** The first prototype fed the cost input in as
  one more column of the trunk's first layer. That shifted the random starting weights, although costs were off.
  - Validation was as good as before: 0.2405 against 0.2386.
  - But on the test days the model made +43% instead of +89.9%, with a 95% range per day of −0.009% to +0.26%, so
    `test_learns_planted_edge` failed.
  - The fix is the zero-start layer in §4. With costs off, training is now bit-for-bit what the code before this
    addition produces (proved in §4), and the full slow suite passes (§12).
  - A second prototype used `nn.Linear` plus zeroing. It still shifted the weights, because `nn.Linear` draws
    random numbers when it is created. Hence `ZeroLinear`.
  - The sensitivity itself is older; it is recorded in HANDOFF §10.
- **Crosses use one fixed rate for all years.** For example, yen per dollar ranged from about 76 to 160 between 2010
  and 2024, so the commission on JPY crosses is approximate. It is a small part of the cost: about 0.4 pips per
  side, against spreads of 1–2 pips on crosses.

### 0.4 Not included (say so if asked)
- **A flat fee per order regardless of size.** It would make results depend on the capital K. Today K only scales
  printed money amounts.
- Minimum commission per order, and rounding sizes to 0.01 lots.
- Overnight swap or financing (positions are flat at the end of each day).
- Separate commissions per instrument inside one dataset. A dataset has one `costs` dict.
- Evaluating a trained model under different costs. It always uses its training costs.

---

## 1. In plain words

A broker charging "$2.5 per lot" takes $2.5 for every lot you buy and $2.5 for every lot you sell. On EUR/USD,
1 lot moves $10 per pip, so $2.5 is a quarter of a pip each way: half a pip for a full round trip.

The simulator now charges exactly that on every fill. The model also gets told, on every candle, how big a round
trip's total cost is compared with the size of a typical candle, so it can learn when costs make a trade not worth
taking. The report then shows profit before and after costs.

| instrument (account in USD, `commission_per_lot: 2.5`) | per side, per unit, in price units | in pips |
|---|---|---|
| EUR/USD | 2.5 / 100000 = 0.000025 | 0.25 |
| USD/JPY at 150.00 | 0.000025 × 150 = 0.00375 | 0.375 (pip 0.01) |
| EUR/JPY with `commission_fx: {JPY: 150}` | 0.000025 × 150 = 0.00375 | 0.375 |
| EUR/USD at 1.10 with `commission_currency: EUR` | 0.000025 × 1.10 = 0.0000275 | 0.275 |

---

## 2. Settings (`config.py`) — L1

**The costs dict** (dataset YAML `costs:` or model YAML `costs:`) gets three keys:

| key | type | default | meaning |
|---|---|---|---|
| `commission_per_lot` | number ≥ 0 | `0.0` | money per lot, charged on every fill (per side) |
| `commission_currency` | 3 capital letters | `"USD"` | currency of `commission_per_lot` (normally the account currency) |
| `commission_fx` | mapping `CCY: rate > 0` | `{}` | for crosses: units of `CCY` per 1 `commission_currency`, e.g. `{JPY: 150}` |

**Validation.** All cost values are now validated, the old ones too: numbers must be ≥ 0, `spread_from_data` must
be a boolean, and so on. Every check raises `TGPTError`.

**Code.** Add `import math` (after `import datetime as dt`). Then replace the `COSTS_DEFAULT` line with:

```python
COSTS_DEFAULT = dict(spread_pips=0.0, spread_from_data=False, slippage_pips=0.0, commission_rate=0.0,
                     commission_per_lot=0.0, commission_currency="USD", commission_fx={})
COST_NUMBERS = ("spread_pips", "slippage_pips", "commission_rate", "commission_per_lot")
```

**`DatasetSpec.costs` default.** Because of the nested dict, `field(default_factory=lambda: dict(COSTS_DEFAULT))`
becomes:

```python
    costs: dict = field(default_factory=lambda: copy.deepcopy(COSTS_DEFAULT))
```

**New helpers.** Insert them directly above `def parse_hhmm`:

```python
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
```

**Call it at both merge sites.** In `dataset_spec_from_dict` and in `model_spec_from_dict`:

```python
    spec.costs = _merge(COSTS_DEFAULT, spec.costs, f"{where}.costs")
```

becomes

```python
    spec.costs = _check_costs(_merge(COSTS_DEFAULT, spec.costs, f"{where}.costs"), f"{where}.costs")
```

In `model_spec_from_dict` the line stays indented under `if spec.costs is not None:`.

**Older stored specs still load.** `meta.json` of datasets built before this change has the old four keys only.
`_merge` adds the new keys with their defaults, so nothing needs rebuilding.

`resolve_costs` and `dataset_costs` change in L2 (§6).

---

## 3. The per-lot commission in the simulator (`constants.py`, `env.py`, `backtest.py`) — L1

### 3.1 Units and formula
Inside the environment, money is a fraction of K (K = 1). `q` is units per K (DESIGN §9.1). A fill of `u` units
per K (`u = q` at the entry, `u = q·g` for a close of fraction g) at raw price `y` pays:

```
fee(y, u) = u · ((commission_rate + lot_comm_rate) · y + lot_comm_unit)        (a fraction of K)
```

`(lot_comm_rate, lot_comm_unit)` are fixed per instrument by `lot_commission_terms` (§3.2). Then:
- **Entry fill:** `realized = −fee(fill, q)` (it was `−commission_rate·fill·q`).
- **Close of fraction g at y:** `realized += q·g·side·(y_eff − e) − fee(y, q·g)` (it was `− commission_rate·y·q·g`).
- **Commission paid:** the trade's total is kept in `pos.fees` and logged as `commission_pct = 100·fees`.
- **Gross P&L** (zero costs) is unchanged.
- **Hard stop, R, mark-to-market and reward** use `realized` as before, so they include commission automatically,
  exactly like the percentage commission did.

**Why the capital K drops out.** With K in the price currency (the existing convention), the units are q·K and the
lots are q·K/lot_size. A commission of c per lot is therefore c·q·K/lot_size, which is c·q/lot_size as a fraction
of K.

**Check (EUR/USD, K = $10,000, 1% risk, 10-pip stop).**
- q = 0.01/0.0010 = 10 units per K, so 100,000 units = 1 lot.
- Per side: $2.5 = 0.025% of K.
- Formula: 2.5·10/100000 = 0.00025 ✓.

### 3.2 Which currency: the conversion rule
`lot_commission_terms(costs, symbol, asset_class, lot_size)` returns `(lot_comm_rate, lot_comm_unit)`. Let
`c = commission_per_lot`, `per_unit = c / lot_size` and `ccy = commission_currency`.

1. `c == 0` → `(0, 0)`. This is never an error, whatever the instrument.
2. `asset_class != "fx"` → `(0, per_unit)`. The price is taken to be in `ccy`; for example BTCUSDT counts USDT as
   USD.
3. **FX: find the pair in the symbol.**
   - Upper-case the symbol, delete everything except A–Z, then scan left to right. The first position where two
     adjacent 3-letter codes are both in `CURRENCIES` and different gives `(base, quote)`.
   - This reads `EURUSD`, `eurusd_5m`, `EURUSDm`, `DAT_ASCII_USDJPY_M1` and `my_latest_eurusd_5m` correctly.
   - No pair found (e.g. `SYN000`): `(0, per_unit)`, with a warning when `warn=True`.
4. **Choose by currency:**

   | case | result |
   |---|---|
   | `quote == ccy` | `(0, per_unit)` |
   | `base == ccy` | `(per_unit, 0)`: scales with price, as y units of ccy per unit |
   | `quote in commission_fx` | `(0, per_unit · commission_fx[quote])` |
   | otherwise | `TGPTError("<symbol> is priced in <quote> but commission_per_lot is in <ccy>: add commission_fx: {<quote>: <<quote> per 1 <ccy>>} to the costs")` |

### 3.3 Code

**`constants.py`.** Below `N_LV = 36`:

```python
# Currency codes recognised inside forex symbols, to convert a per-lot commission (DESIGN_lot_commission §3).
CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK", "SGD", "HKD", "CNH",
              "CNY", "MXN", "ZAR", "TRY", "PLN", "HUF", "CZK", "ILS", "RUB", "INR", "KRW", "BRL", "THB", "XAU",
              "XAG", "XPT", "XPD")
```

**`env.py` imports.** Add `import logging` and `import re` (alphabetical, around `import math`). Add `CURRENCIES`
and `TGPTError` to the `from .constants import (...)` list. After `from .features import FI, LI`, add
`log = logging.getLogger(__name__)`.

**`DayData`.** New last fields, after `n_grid`:

```python
    lot_comm_rate: float = 0.0  # per-lot commission that scales with price (fraction of notional per fill)
    lot_comm_unit: float = 0.0  # per-lot commission per unit, in price units, per fill
```

**`env.py` new functions.** Insert directly above `def make_day`:

```python
def fx_pair(symbol: str):
    """(base, quote) of a forex symbol such as EURUSD, eurusd_5m or DAT_ASCII_USDJPY_M1; None if none is found."""
    s = re.sub("[^A-Z]", "", str(symbol).upper())
    for k in range(len(s) - 5):
        base, quote = s[k:k + 3], s[k + 3:k + 6]
        if base in CURRENCIES and quote in CURRENCIES and base != quote:
            return base, quote
    return None


def lot_commission_terms(costs: dict, symbol: str, asset_class: str, lot_size: float,
                         warn: bool = False) -> tuple[float, float]:
    """The per-lot commission of one instrument as (lot_comm_rate, lot_comm_unit), in its price currency.

    A fill of u units (per K) at price y pays u * (lot_comm_rate * y + lot_comm_unit) on top of the percentage
    commission (DESIGN_lot_commission §3).
    """
    c = float(costs.get("commission_per_lot", 0.0))
    if c <= 0:
        return 0.0, 0.0
    per_unit = c / float(lot_size)
    if asset_class != "fx":
        return 0.0, per_unit
    pair = fx_pair(symbol)
    if pair is None:
        if warn:
            log.warning("%s: no currency pair found in the symbol; commission_per_lot is taken to be in its price "
                        "currency", symbol)
        return 0.0, per_unit
    base, quote = pair
    ccy = costs.get("commission_currency", "USD")
    if quote == ccy:
        return 0.0, per_unit
    if base == ccy:
        return per_unit, 0.0
    fx = costs.get("commission_fx") or {}
    if quote in fx:
        return 0.0, per_unit * float(fx[quote])
    raise TGPTError(f"{symbol} is priced in {quote} but commission_per_lot is in {ccy}: add "
                    f"commission_fx: {{{quote}: <{quote} per 1 {ccy}>}} to the costs")


def check_lot_commission(datasets, costs_list) -> None:
    """Fail before any work starts if a per-lot commission cannot be converted for some instrument."""
    for ds, c in zip(datasets, costs_list):
        for s in ds.series:
            lot_commission_terms(c, s["symbol"], s["asset_class"], s["lot_size"], warn=True)
```

`check_lot_commission` is defined in L1, but its callers come in L2 (§6).

**`make_day`.**
- New signature:
  `def make_day(arrays, start, end, trading, costs, pip, symbol="", label=0, series=0, asset_class: str = "fx", lot_size: float = 100000.0)`.
- Directly after `cu, cd = firm_candidates(feats, trading)` add
  `lot_rate, lot_unit = lot_commission_terms(costs, symbol, asset_class, lot_size)`.
- In the `DayData(...)` call, the last argument becomes
  `n_grid=int(arrays["n_grid"][start]), lot_comm_rate=lot_rate, lot_comm_unit=lot_unit)`.

**`Position.__slots__`.** Append `"fees"`.

**`DayEnv`.** New methods at the top of the `# ---- money` section, above `def mark`:

```python
    def _fee(self, price: float, units: float) -> float:
        """Commission of a fill of `units` (per K) at `price`, as a fraction of K: percentage + per lot."""
        d = self.d
        return units * ((d.commission + d.lot_comm_rate) * price + d.lot_comm_unit)

    def round_trip_cost(self, i: int) -> float:
        """Cost of opening and closing one unit around bar i's close, in price units: the spread, slippage on
        both sides and commission on both sides (DESIGN_lot_commission §4)."""
        d = self.d
        return float(d.spread[i] + 2 * d.slippage + 2 * self._fee(d.C[i], 1.0))
```

**`_open`.** `pos.realized = -self.d.commission * price * pos.q` becomes:

```python
        pos.fees = self._fee(price, pos.q)
        pos.realized = -pos.fees
```

**`_close`.** `p.realized += p.q * g * p.side * (y_eff - p.e) - self.d.commission * y * p.q * g` becomes:

```python
        fee = self._fee(y, p.q * g)
        p.realized += p.q * g * p.side * (y_eff - p.e) - fee
        p.fees += fee
```

**`_finish`.** In the trade record, after `gross_pnl_pct=100 * p.gross,` add `commission_pct=100 * p.fees,`. Then
`hold_bars=...` continues on the next line.

**`backtest.env_for`.** Pass the instrument:

```python
    d = make_day(ds.a, first, first + n, trading, costs, ser["pip_size"], ser["symbol"], int(day["label"]), sid,
                 asset_class=ser["asset_class"], lot_size=ser["lot_size"])
```

---

## 4. The cost input (`constants.py`, `env.py`, `policy.py`) — L1

**`constants.py`.** `N_POS = 20` becomes
`N_POS = 21  # position features (§9.11) + the cost input (DESIGN_lot_commission §4)`.

The position vector the environment hands to every policy now has 21 entries, and the cost input is the last one.

**`policy.py`: the cost input gets its own zero-start layer.**

*Why.* With a plain 21st trunk column, the first layer would draw more random numbers at initialisation. Every
weight after it would change, and with it the whole training path, even with costs off (§0.3). This design avoids
that, so with costs off the model is exactly the pre-cost model:
- **`cost_in` is a `ZeroLinear`:** its weight is created as zeros and its constructor draws no random numbers.
  - A standard `nn.Linear(1, dh)` would not do. Its constructor always draws a default initialisation, even if
    the weight is zeroed afterwards.
  - A second prototype did exactly that and trained differently.
- **It is created last** (after `aux_head`), so its parameter comes last in `model.parameters()`. The optimizer and
  gradient clipping then treat every other weight exactly as before.
- **`_init_weights` skips it automatically:** it only re-initialises `nn.Linear`/`nn.Embedding`.
- **The cost input is zero when costs are off**, so `cost_in` adds exact zeros: identical outputs and identical
  gradients for every other weight.
- **`cost_in` gets zero gradient** and stays at zero.
- **With costs on,** its gradient is non-zero and it learns.

**Proof (prototype).**
- Setup: a tiny zero-cost model (flexible, mixed: 20 pre-training steps, 20 warm-start steps, 6 PPO iterations),
  trained once with the old code and once with the new.
- Result: identical starting weights, identical final weights (all except `cost_in`) and an identical
  `train_log.csv` apart from the elapsed-time column. `cost_in` stayed exactly 0.

*Edit: a new class* directly above `class TradingPolicy(nn.Module):`:

```python
class ZeroLinear(nn.Module):
    """y = x @ weight.T with the weight created as zeros: building it draws no random numbers, unlike nn.Linear,
    whose constructor always draws an initialisation (DESIGN_lot_commission §4)."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_out, n_in))

    def forward(self, x):
        return F.linear(x, self.weight)
```

*Edits in `TradingPolicy.__init__`.*
- The trunk line becomes:

  ```python
        # The trunk sees the position features except the last one, the cost input; that enters through its own
        # zero-start layer (cost_in, created last), so with costs off the model is exactly the pre-cost model, from
        # its initial weights on (DESIGN_lot_commission §4).
        self.trunk = nn.Sequential(nn.Linear(d + N_POS - 1 + N_LV, dh), nn.GELU(), nn.Linear(dh, dh), nn.GELU())
  ```

- Directly after `self.aux_head = nn.Linear(d, 3)` (the last module created before the RoPE buffers), add:

  ```python
        self.cost_in = ZeroLinear(1, dh)
  ```

- `_init_weights` is **not** changed.

*Edit in `run_heads`.* `z = self.trunk(torch.cat([h, pos, lv], dim=-1))` becomes:

```python
        x = torch.cat([h, pos[:, :-1], lv], dim=-1)
        z = self.trunk[1:](self.trunk[0](x) + self.cost_in(pos[:, -1:]))
```

`self.trunk[1:]` is the rest of the trunk (GELU, Linear, GELU), as an `nn.Sequential`.

**`DayEnv.pos_features`.** Directly after `f[19] = float(self.d.cand_dn[i])`:

```python
        f[20] = np.clip(self.round_trip_cost(i) / a, 0, 5)
```

**Definition (DESIGN §9.11, row 21).** `cost_atr = clip((spread_i + 2·slippage + 2·commission per unit at C_i) / ATR_i, 0, 5)`.
- It is computed at every decision, flat or in a trade. With costs off it is 0.
- It is causal: it uses only bar i's spread, close and ATR, plus the cost settings.
- Example: EUR/USD with a 0.8-pip spread, 0.2-pip slippage and $2.5/lot costs 1.7 pips per round trip. That is
  0.85 at a 2-pip ATR (a quiet hour) and 0.28 at a 6-pip ATR (the New York open).

---

## 5. Older checkpoints are refused (`registry.py`, `train.py`) — L1

**`registry.py`.** Import `N_POS` from `.constants` and add, above `load_policy`:

```python
def check_n_pos(ckpt: dict, what: str) -> None:
    """Checkpoints written before the cost input have 20 position inputs; they cannot be loaded."""
    n = ckpt.get("n_pos", 20)
    if n != N_POS:
        raise TGPTError(f"{what} was trained by an older version of trading_gpt_v0 ({n} position inputs, now "
                        f"{N_POS} with the cost input): train it again with --overwrite")
```

In `load_policy`, call `check_n_pos(ckpt, f"model {name}")` directly after loading the checkpoint, before building
the model.

**`train.py`.**
- Imports: `N_POS` from `.constants`; `check_n_pos` from `.registry`.
- `Context.payload` adds `"n_pos": N_POS,` next to `"feature_version"`, so both `best.pt` and `last.pt` carry it.
- `_init_model` (`init_from`): `check_n_pos(parent, f"init_from {ctx.spec.init_from}")` directly after loading the
  parent.
- `_run` (`--resume`): `check_n_pos(st, f"the run in {out}")` directly after `st = load_checkpoint(out / "last.pt")`.
- `_train_final`: `check_n_pos(pck, f"model {parent}")` directly after loading the parent's `best.pt`.

---

## 6. Costs from the dataset YAML; final models keep their parent's costs (`config.py`, `train.py`, `evaluate.py`) — L2

**The trap being fixed.** `TGDataset.spec` comes from `meta.json`, which is written at build time. So a `costs:`
line added to a dataset YAML after `tgpt data build` was silently ignored. The fix reads costs from the YAML at
training time. `resolve_costs` now takes a costs dict.

**`config.py`.** Replace `resolve_costs` with:

```python
def dataset_costs(name: str, built_costs: dict) -> dict:
    """A dataset's costs as its YAML says now: costs are a simulation setting, so no rebuild is needed.
    Falls back to the costs stored at build time when the YAML is gone (DESIGN_lot_commission §6)."""
    if (Path(CONFIG_DIR) / "datasets" / f"{name}.yaml").exists():
        return load_dataset_spec(name).costs
    return copy.deepcopy(built_costs)


def resolve_costs(spec: ModelSpec, ds_costs: dict) -> dict:
    """The model's own costs override every dataset's; otherwise the dataset's (from dataset_costs)."""
    return copy.deepcopy(spec.costs if spec.costs is not None else ds_costs)
```

**`train.py`.**
- Add `import copy`, and import `dataset_costs` from `.config` and `check_lot_commission` from `.env`.
- `Context.__init__` gains `costs: list | None = None`. The `self.costs = ...` line becomes:

  ```python
        if costs is not None:  # a final model reuses its parent's costs
            self.costs = copy.deepcopy(costs)
        else:
            self.costs = [resolve_costs(spec, dataset_costs(ds.name, ds.spec.costs)) for ds in self.datasets]
        check_lot_commission(self.datasets, self.costs)
  ```

- `_train_final`: `ctx = Context(spec, tspec, device)` becomes `ctx = Context(spec, tspec, device, costs=pck["costs"])`.
  A `-final` model must be trained with the same costs as the parent it copies.

**`evaluate.py`.** Directly after `costs = ckpt["costs"]`, add `check_lot_commission(datasets, costs)`, and import
it from `.env`. Evaluation always uses the checkpoint's costs.

---

## 7. Signal and replay (`signal.py`) — L1

**Imports.** The `.env` import becomes `from .env import DayEnv, Position, lot_commission_terms, make_day`.

**New helper**, above `_fmt_price`:

```python
def _check_commission(costs: dict, symbol: str, ac: str, lot: float) -> None:
    """The model's training costs must convert for this file's instrument (DESIGN_lot_commission §3)."""
    try:
        lot_commission_terms(costs, symbol, ac, lot, warn=True)
    except TGPTError as e:
        raise TGPTError(f"{e}. The model was trained with these costs, so train it again with that setting, or run "
                        "it on the instruments it was trained on") from None
```

**Edits:**
- **`run_signal`.** Directly after `costs = ckpt["costs"][0]`, add `_check_commission(costs, symbol, ac, lot)`. The
  `make_day` call becomes
  `make_day(arrays, start, end, trading, costs, pip, symbol, int(last["label"]), asset_class=ac, lot_size=lot)`.
- **`run_replay`.** Directly after `ds = MemDataset(...)`, add `_check_commission(ckpt["costs"][0], symbol, ac, lot)`.
  `env_for` already passes `asset_class` and `lot_size` from `ds.series`.
- **`_position_from_json`.** After `p.items, p.pieces, p.exits = {}, {}, []`, add `p.fees = 0.0`. Commission paid
  before the file was written is already in `realized_R`.

**Prototype check.** `tgpt signal` on a file named `my_latest_eurjpy_5m.csv`, with a dollar commission and no
`commission_fx`, prints:
`error: my_latest_eurjpy_5m is priced in JPY but commission_per_lot is in USD: add commission_fx: {JPY: <JPY per 1 USD>} to the costs. The model was trained with these costs, so train it again with that setting, or run it on the instruments it was trained on`.

---

## 8. Report (`metrics.py`, `evaluate.py`) — `_costs_on` and `_costs_text` in L1, the rest in L2

**L1, `evaluate.py`.** Replace `_costs_text` with the two functions below.

**Why this must be in L1:** the old `_costs_text` called `float(v)` on every cost value. Once L1 adds the text and
dict values, it would crash.

```python
def _costs_on(c: dict) -> bool:
    return bool(c["spread_pips"] > 0 or c["spread_from_data"] or c["slippage_pips"] > 0 or c["commission_rate"] > 0
                or c["commission_per_lot"] > 0)


def _costs_text(costs) -> str:
    c = costs[0] if isinstance(costs, list) else costs
    if not _costs_on(c):
        return "none (switched off — results look better than real trading would)"
    parts = [f"spread {c['spread_pips']:g} pips{' (from data)' if c['spread_from_data'] else ''}",
             f"slippage {c['slippage_pips']:g} pips"]
    if c["commission_rate"] > 0:
        parts.append(f"commission {c['commission_rate']:g} of notional per fill")
    if c["commission_per_lot"] > 0:
        parts.append(f"commission {c['commission_per_lot']:g} {c['commission_currency']} per lot per side")
    return ", ".join(parts)
```

**L2, `metrics.py`.** Insert above `block_bootstrap_ci`:

```python
def cost_pips(trades: list, pip_of: dict) -> tuple[dict, dict]:
    """Per series: the round-trip cost actually paid per unit, in pips: (all costs, commission alone).

    Same convention as break_even_pips: the sum over the trades divided by sum(q)."""
    allc, comm = {}, {}
    df = pd.DataFrame(trades)
    if df.empty:
        return allc, comm
    for sym, g in df.groupby("symbol"):
        q = g["q"].sum()
        if q > 0:
            pip = pip_of.get(sym, 0.0001)
            allc[sym] = float(((g["gross_pnl_pct"] - g["pnl_pct"]).sum() / 100) / q / pip)
            comm[sym] = float((g["commission_pct"].sum() / 100) / q / pip)
    return allc, comm
```

**L2, `evaluate.py`.** Import `cost_pips`, and add these after `_costs_text`:

```python
def _break_even_lines(be: float) -> list[str]:
    if not np.isfinite(be):
        return []
    if be > 0:
        return [f"The average trade earned {be:.2f} pips before costs, so a round-trip cost above {be:.2f} pips "
                f"would erase the profit.\n"]
    return [f"Even before costs the average trade lost {-be:.2f} pips, so there was no profit for costs to erase.\n"]


def _median(d: dict) -> float:
    return float(np.median(list(d.values()))) if d else float("nan")


def _cost_lines(m: dict) -> list[str]:
    """Result before costs, what the costs took and the cost per round trip (only when the model traded)."""
    mm = m["model"]
    if not mm["n_trades"]:
        return []
    gross, net, comm = m["gross_total_pnl_pct"], mm["total_pnl_pct"], m["commission_total_pct"]
    line = (f"Before costs the model made {gross:+.1f}%; costs took {gross - net:.1f}% of capital, of which "
            f"commission {comm:.1f}%.")
    if np.isfinite(m["cost_pips_median"]):
        line += (f" A round trip cost {m['cost_pips_median']:.2f} pips on average (commission "
                 f"{m['commission_pips_median']:.2f} pips).")
    return [line + "\n"]
```

**L2, `_evaluate_group`.**
- After `be = break_even_pips(trades, pip_of)`, add `cp, mp = cost_pips(trades, pip_of)`.
- In the `metrics = dict(...)` call, after `break_even_pips_median=...`, add:

```python
                   gross_total_pnl_pct=float(daily["gross_pnl_pct"].sum()),
                   commission_total_pct=float(sum(t["commission_pct"] for t in trades)),
                   cost_pips=cp, commission_pips=mp, cost_pips_median=_median(cp),
                   commission_pips_median=_median(mp),
```

`daily` and `trades` are the kill-switched ones, so the stopped days count as zero in both the gross and the net.

**L2, `_report_block`.**
- New signature: `_report_block(ds_name, group, res, trading, costs_on: bool)`.
- The caller in `evaluate_model` passes `_costs_on(costs[di])`.
- The four lines starting at `be = m["break_even_pips_median"]` become:

```python
    lines += _break_even_lines(m["break_even_pips_median"])
    if costs_on:
        lines += _cost_lines(m)
```

**What the report says** (prototype run: tiny model, 3 iterations, spread 0.5 pips, $2.5 per lot):

```
Shape **firm**, trade management **bracket**, costs: spread 0.5 pips, slippage 0 pips, commission 2.5 USD per lot per side.
...
Even before costs the average trade lost 8.49 pips, so there was no profit for costs to erase.

Before costs the model made -27.6%; costs took 4.5% of capital, of which commission 2.2%. A round trip cost 1.00 pips on average (commission 0.50 pips).
```

(0.5 pips of spread + 2 × 0.25 pips of commission = 1.00 pips per round trip ✓.) `metrics.json` gains the keys
above, and `trades.csv` gains the column `commission_pct`.

---

## 9. Tests (52 existing + 10 new = 62 fast tests, about 25–35 s)

### 9.1 `tests/test_tg_env.py` — L1
**Import.** Use
`from trading_gpt_v0.constants import (ACTION_FIELDS, ENTRY_ITEMS, MGMT_TYPES, MSL_ITEMS, MTP_ITEMS, N_POS, SL_ITEMS, TP_ITEMS)`.

**The `day()` helper:**
- signature `def day(rows, n=40, spread=0.0, slippage=0.0, commission=0.0, cand=None, lot_rate=0.0, lot_unit=0.0):`
- the `DayData(...)` call ends with
  `slippage=slippage, commission=commission, lot_comm_rate=lot_rate, lot_comm_unit=lot_unit)`

**Add, above `test_rewards_telescope`:**

```python
def test_lot_commission_exact_and_gross_unchanged():
    # $2.5 per lot on a dollar-priced pair: 2.5 / 100000 per unit, on the entry fill and on the exit fill
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1025, 1.1, 1.1)}
    env = DayEnv(day(rows, lot_unit=2.5e-5), trading(), "bracket", "flexible")
    run(env, {0: long_bracket()})
    t = env.trades[0]
    q = 0.01 / 0.001  # 1% risk over a 1-ATR stop: 10 units per K (= 1 lot on a 10,000 account)
    assert t["commission_pct"] == pytest.approx(100 * 2 * q * 2.5e-5)  # 0.05% of K = $5 on $10,000
    assert t["pnl_pct"] == pytest.approx(100 * (q * 0.002 - 2 * q * 2.5e-5))
    assert t["gross_pnl_pct"] == pytest.approx(100 * q * 0.002)


def test_lot_commission_partial_closes_pay_their_share():
    # price-scaled per-lot commission (a USD/JPY-style pair): each fill pays units * rate * price
    rows = {1: (1.1, 1.1, 1.1, 1.1), 2: (1.1, 1.1012, 1.1, 1.1008), 4: (1.1008, 1.1008, 1.0995, 1.1)}
    env = DayEnv(day(rows, lot_rate=2.5e-5), trading(), "bracket", "flexible")
    run(env, {0: long_bracket(tp="r1", tpfrac=1)})  # target 1.101 closes 50%; the rest closes at the day's end
    t = env.trades[0]
    assert [e["reason"] for e in t["exits"]] == ["tp", "day_end"]
    q = 10.0
    fees = q * 2.5e-5 * (1.1 + 0.5 * 1.101 + 0.5 * 1.1)
    assert t["commission_pct"] == pytest.approx(100 * fees)
    assert t["pnl_pct"] == pytest.approx(100 * (q * 0.5 * 0.001 - fees))


def test_cost_input():
    env = DayEnv(day({}, spread=0.0002, slippage=0.0001, commission=1e-5, lot_unit=2.5e-5), trading(), "bracket",
                 "flexible")
    f = env.pos_features()
    assert len(f) == N_POS
    # (spread + 2 slippage + 2 commission per unit) / ATR = (0.0002 + 0.0002 + 2 * (1.1e-5 + 2.5e-5)) / 0.001
    assert f[20] == pytest.approx(0.472)
    assert DayEnv(day({}), trading(), "bracket", "flexible").pos_features()[20] == 0.0
    assert DayEnv(day({}, spread=0.01), trading(), "bracket", "flexible").pos_features()[20] == 5.0
```

### 9.2 `tests/test_tg_policy.py` — L1
- The import becomes `from trading_gpt_v0.constants import A, N_POS`.
- The two hard-coded position widths become `N_POS`: `torch.randn(n, N_POS)` in
  `test_sampled_actions_respect_masks` and `torch.randn(50, N_POS)` in `test_greedy_deterministic`.
- This adapts a dimension; nothing is loosened.

**Add, above `test_encoder_causal_and_padding_invariant`:**

```python
def test_cost_input_starts_switched_off():
    pol = tiny()
    rng = np.random.default_rng(2)
    m = masks_to_torch(random_masks(50, rng), "cpu")
    h, pos, lv = torch.randn(50, 64), torch.randn(50, N_POS), torch.randn(50, 36)
    kinds = torch.zeros(50, dtype=torch.long)
    pos2 = pos.clone()
    pos2[:, -1] += 3.0
    with torch.no_grad():
        a = pol.run_heads(h, pos, lv, m, kinds, "bracket", greedy=True)
        b = pol.run_heads(h, pos2, lv, m, kinds, "bracket", greedy=True)
        assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])  # zero-initialised: no effect until it learns
        pol.cost_in.weight.fill_(0.5)
        c = pol.run_heads(h, pos2, lv, m, kinds, "bracket", greedy=True)
    assert not torch.allclose(a[3], c[3])  # once its weights move, the cost input changes the decision
```

### 9.3 `tests/test_tg_ppo.py` — L2
- `SMOKE` gains `"costs": {"spread_pips": 0.5, "commission_per_lot": 2.5},` after `"management": "bracket",`.
- `test_training_smoke` gains `assert card["costs"][0]["commission_per_lot"] == 2.5` after the existing card assert.

### 9.4a New file `tests/test_tg_costs.py` — L1 (exact contents)

```python
"""Addition 1: commission-per-lot settings, the currency rule and older checkpoints."""

from dataclasses import asdict

import pytest

from trading_gpt_v0.config import (COSTS_DEFAULT, PRESETS, TRADING_DEFAULTS, ArchSpec, dataset_spec_from_dict,
                                   model_spec_from_dict)
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.env import fx_pair, lot_commission_terms
from trading_gpt_v0.registry import load_policy, model_dir, save_checkpoint

CSV = {"name": "h", "source": "csv", "csv_dir": "x", "split": {"train_end": "2024-01-15", "val_end": "2024-01-19"}}


def test_cost_settings_defaults_and_validation():
    c = dataset_spec_from_dict({**CSV, "costs": {"commission_per_lot": 2.5}}).costs
    assert c["commission_per_lot"] == 2.5 and c["commission_currency"] == "USD" and c["commission_fx"] == {}
    assert c["commission_rate"] == 0.0
    for bad in ({"commission_per_lot": -1}, {"commission_per_lot": "2.5"}, {"commission_per_lot": True},
                {"commission_currency": "usd"}, {"commission_fx": {"JPY": 0}}, {"commission_fx": {"yen": 150}},
                {"commission_fx": [150]}, {"commision_per_lot": 2.5}):
        with pytest.raises(TGPTError):
            dataset_spec_from_dict({**CSV, "costs": bad})
    m = model_spec_from_dict({"name": "m", "datasets": [{"name": "d", "weight": 1}], "architecture": "tiny",
                              "costs": {"commission_per_lot": 3, "commission_fx": {"JPY": 150}}})
    assert m.costs["commission_per_lot"] == 3.0 and m.costs["commission_fx"] == {"JPY": 150.0}


def test_fx_pair():
    assert fx_pair("EURUSD") == ("EUR", "USD")
    assert fx_pair("my_latest_eurusd_5m") == ("EUR", "USD")
    assert fx_pair("DAT_ASCII_USDJPY_M1") == ("USD", "JPY")
    assert fx_pair("EURUSDm") == ("EUR", "USD")
    assert fx_pair("SYN000") is None and fx_pair("GER40") is None


def test_lot_commission_terms():
    c = {**COSTS_DEFAULT, "commission_per_lot": 2.5}
    assert lot_commission_terms(c, "EURUSD", "fx", 100000) == (0.0, pytest.approx(2.5e-5))  # priced in dollars
    assert lot_commission_terms(c, "USDJPY", "fx", 100000) == (pytest.approx(2.5e-5), 0.0)  # starts with dollars
    with pytest.raises(TGPTError, match="commission_fx"):
        lot_commission_terms(c, "EURJPY", "fx", 100000)  # a cross needs a rate
    jpy = {**c, "commission_fx": {"JPY": 150.0}}
    assert lot_commission_terms(jpy, "EURJPY", "fx", 100000) == (0.0, pytest.approx(2.5e-5 * 150))
    assert lot_commission_terms(c, "SYN000", "fx", 100000) == (0.0, pytest.approx(2.5e-5))
    assert lot_commission_terms(c, "BTCUSDT", "crypto", 1) == (0.0, pytest.approx(2.5))
    eur = {**c, "commission_currency": "EUR"}
    assert lot_commission_terms(eur, "EURUSD", "fx", 100000) == (pytest.approx(2.5e-5), 0.0)
    assert lot_commission_terms(COSTS_DEFAULT, "EURJPY", "fx", 100000) == (0.0, 0.0)  # off: never an error


def test_older_checkpoint_refused(workdir):
    save_checkpoint(model_dir("old") / "best.pt", {"arch": asdict(ArchSpec(**PRESETS["tiny"])), "model_state": {},
                                                  "trading": dict(TRADING_DEFAULTS), "costs": [dict(COSTS_DEFAULT)]})
    with pytest.raises(TGPTError, match="older version"):
        load_policy("old")
```

### 9.4b New file `tests/test_tg_cost_report.py` — L2 (exact contents)

```python
"""Addition 1: dataset costs without a rebuild, and the cost lines of the report."""

import pytest

from conftest import SYN_SMALL, write_yaml
from trading_gpt_v0.cli import main
from trading_gpt_v0.config import COSTS_DEFAULT, dataset_costs
from trading_gpt_v0.dataset import load_dataset
from trading_gpt_v0.evaluate import _break_even_lines, _cost_lines, _costs_text
from trading_gpt_v0.metrics import cost_pips


def test_dataset_yaml_costs_apply_without_rebuild(workdir):
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    built = load_dataset("syn_small").spec.costs
    write_yaml(workdir / "configs/datasets/syn_small.yaml", {**SYN_SMALL, "costs": {"commission_per_lot": 2.5}})
    assert dataset_costs("syn_small", built)["commission_per_lot"] == 2.5
    (workdir / "configs/datasets/syn_small.yaml").unlink()
    assert dataset_costs("syn_small", built)["commission_per_lot"] == 0.0


def test_cost_pips_and_report_lines():
    trades = [dict(symbol="X", q=10.0, gross_pnl_pct=0.3, pnl_pct=0.25, commission_pct=0.02),
              dict(symbol="X", q=10.0, gross_pnl_pct=-0.1, pnl_pct=-0.15, commission_pct=0.02)]
    allc, comm = cost_pips(trades, {"X": 0.0001})
    assert allc["X"] == pytest.approx(0.5) and comm["X"] == pytest.approx(0.2)
    assert _costs_text([dict(COSTS_DEFAULT)]).startswith("none (switched off")
    assert _costs_text({**COSTS_DEFAULT, "commission_per_lot": 2.5}) == \
        "spread 0 pips, slippage 0 pips, commission 2.5 USD per lot per side"
    m = {"model": {"n_trades": 3, "total_pnl_pct": 4.0}, "gross_total_pnl_pct": 6.5, "commission_total_pct": 1.0,
         "cost_pips_median": 1.25, "commission_pips_median": 0.5}
    assert _cost_lines(m) == ["Before costs the model made +6.5%; costs took 2.5% of capital, of which commission "
                              "1.0%. A round trip cost 1.25 pips on average (commission 0.50 pips).\n"]
    assert _cost_lines({**m, "model": {"n_trades": 0, "total_pnl_pct": 0.0}}) == []
    assert _break_even_lines(2.0) == ["The average trade earned 2.00 pips before costs, so a round-trip cost above "
                                      "2.00 pips would erase the profit.\n"]
    assert _break_even_lines(-8.49) == ["Even before costs the average trade lost 8.49 pips, so there was no profit "
                                        "for costs to erase.\n"]
    assert _break_even_lines(float("nan")) == []
```

### 9.5 Slow test and smoke config — L2
- **`configs/models/syn_firm_bar.yaml`.** Add the line `costs: {spread_pips: 0.5, commission_per_lot: 2.5}` after
  `management: bar`. This smoke model now trades with costs on end to end: train, evaluate, replay and signal.
- **`tests/test_tg_end_to_end.py::test_smoke_all_styles`.** After the loop that checks the eval files exist, add:

```python
    if model == "syn_firm_bar":  # this smoke model trades with costs switched on
        assert "commission 2.5 USD per lot per side" in (out / "report.md").read_text()
```

---

## 10. Docs — L3 (exact text in `lot_commission_L3.patch`)

### 10.1 `trading_gpt_v0/README.md`
- **"## Costs".** The section is replaced with:
  - the YAML example `costs: {spread_pips: 0.8, slippage_pips: 0.2, commission_per_lot: 2.5}`
  - one bullet per setting: `spread_pips`, `slippage_pips`, `commission_per_lot` (per side; enter half of a
    round-trip quote), `commission_rate` and `commission_currency` with `commission_fx`
  - the EUR/USD example (0.25 pips each way)
  - a paragraph saying that the model sees the costs, that a model is evaluated with its training costs, and what
    the report shows
- **"Reading the report":** a bullet for the cost lines.
- **"Known limitations":** older models must be retrained.

### 10.2 `trading_gpt_v0/docs/DESIGN.md`
- **§0 Status:** a bullet pointing to this document.
- **§5.2:** the new `costs` default, read at training time.
- **§9.1:** the `fee(y, u)` formula.
- **§9.7:** two bullets on the per-lot commission and dataset costs.
- **§9.11:** heading "(21, head input)" and row 21 `cost_atr`.
- **§10:** the trunk formula with `cost_in`.
- **§9.12:** `commission_pct`.
- **§12.5:** `n_pos` in checkpoints.
- **§13.4:** the two new sentences.

### 10.3 `trading_gpt_v0/docs/HANDOFF.md`
- **§1:** Addition 1 is implemented; 62 fast tests.
- **§3, item 8:** marked implemented.
- **§6:** costs and the 21 position inputs, including the zero-start `cost_in` layer.
- **§7:** the new functions.
- **§9:** the `n_pos` invariant.
- **§10:** the new limitations, including the planted-edge test's sensitivity to starting weights.
- **§11:** next is the second addition.
- **§12:** the test count.

### 10.4 `trading_gpt_v0/CLAUDE.md` and this document
- **`CLAUDE.md`:** a rule that `N_POS` is stored as `n_pos` and that changing it means retraining.
- **This document:** the status line becomes "implemented".

---

## 11. Milestones (summary of §A.3)

| milestone | sections | fast tests after it |
|---|---|---|
| L1 | §2, §3, §4, §5, §7, §8 (`_costs_on`/`_costs_text`), §9.1, §9.2, §9.4a | 60 passed |
| L2 | §6, §8 (the rest), §9.3, §9.4b, §9.5 | 62 passed |
| L3 | §10, then the slow suite (§A.5) | 62 passed; slow: 5 passed |

---

## 12. Verification

1. **Fast tests:**
   - after L1: `60 passed, 5 deselected`
   - after L2 and L3: `62 passed, 5 deselected`
2. **Slow tests:** `python -m pytest -m slow` → `5 passed` (~45 min).
   - With costs off, training is identical to what the code before this addition produces (§4).
   - If the planted-edge test fails anyway, see §A.5.
   - **Prototype result** (the same code as the patches, the full slow suite, run in this container before this
     document was committed):
     - `test_learns_planted_edge` passed.
       - Model card: `best_iter` 300, `best_val_utility` 0.3705; the textbook scored 0.0071 on validation.
       - Test, 348 series-days: **+103.9%** of K, 95% range per day **+0.151% to +0.426%**, 358 trades, win rate
         49%, worst drop 17.3%, break-even 5.3 pips.
       - Baselines: the textbook made +33.9%, the median random trader −8.7%.
     - `test_no_phantom_profit_on_noise` passed.
       - Test: −11.5%, 95% range per day −0.063% to −0.011%, 172 trades. The textbook made −36.6%.
       - The card again says "did not beat doing nothing on validation" (best at iteration 150).
     - The three smoke tests passed.
       - `syn_firm_bar` now trades with costs on, and its report header reads "…costs: spread 0.5 pips, slippage
         0 pips, commission 2.5 USD per lot per side."
     - Whole suite: `5 passed in 2969.79s` (49.5 min).
   - **Why these differ from HANDOFF §8.** HANDOFF §8 recorded best 0.239 at iteration 250 and +89.9% on the test
     days, measured in an earlier session. This addition leaves zero-cost training bit-for-bit unchanged (§4), so
     the difference is not caused by it. L3 adds this rerun to HANDOFF §8.
3. **Manual check with costs on** (done on the prototype; optional to repeat), in a scratch dir with `configs/`
   copied in:
   1. Make a small synthetic dataset and a tiny model with `costs: {spread_pips: 0.5, commission_per_lot: 2.5}`.
   2. Run `train` → `evaluate --split test` → `replay` → `signal`.
   3. `report.md` shows the lines of §8; `trades.csv` has `commission_pct`.
   4. A file named `…eurjpy…` stops with the `commission_fx` message of §7.

_Backtests on past data. Not financial advice._
