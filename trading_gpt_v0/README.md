# trading_gpt_v0: trading signals in the shape of Rule-Set A

An LLM reads words and writes the next word. MarketGPT (the main project in this repository) reads price history and
writes possible futures. **trading_gpt_v0** reads 5-minute candles (time + open, high, low, close) and decides the
next **trading action**:

- **do nothing**
- **long / short at price x**, with a size, a stop and a target
- while in a trade: **hold**, **close X%**, or **move the stop and target**

It keeps the *shape* of the ICT liquidity-sweep + fair-value-gap day-trading model (Rule-Set A):

**session → higher-timeframe bias → liquidity sweep → market-structure shift → fair value gap → entry**

The model decides *how* each piece is read: which liquidity pools count, which session windows, which bias reading,
where to enter, where to put the stop and target, how big to trade and how much to close. It learns this from
**profit as its reward**: it replays years of history thousands of times and keeps the choices that grew the account.

The full technical design is in [`docs/DESIGN.md`](docs/DESIGN.md).

## What to expect (please read)

- **The honest result may be "mostly do nothing".** Independent tests of retail strategies like this one are often
  negative after costs, and no independent evidence supports ICT win-rate claims. If there is no real edge, a
  correctly built model learns to stay out, and the report says so.
- **Costs are switched off by default** (your choice), which flatters every result. On 5-minute forex the spread can
  be a big share of a small stop. Every report prints the **break-even cost**: the round-trip cost per trade that
  would wipe out the profit. Turn costs on before believing a result (see "Costs" below).
- **Backtests can be fooled by luck and overfitting.** Each model is trained on early years, picked on the middle
  years and graded once on the last years it never saw, against the textbook rules, 20 random traders and doing
  nothing. Never tune on the test years.
- **This is not financial advice.** It produces signals; it does not trade.

## How it learns (three stages, like an LLM)

1. **Pre-training:** learns to anticipate the next hour of price (how far up, how far down).
2. **Warm start:** copies the textbook Rule-Set A, so it starts from something sensible.
3. **Reinforcement learning (PPO):** trades thousands of historical days and keeps what increases a
   *cautious-growth* score: a loss hurts more than an equal gain helps, so it learns to bet bigger only when more
   confident. The `caution` setting controls how strongly.

## The three switches you choose per model

**Shape** (`shape:`)
- `firm`: it may only enter where all pieces are present (session, bias, sweep, structure shift, gap), each read in
  the way it chooses.
- `flexible`: anything can be dropped; it may enter on any candle. The report shows which pieces it actually kept.

**Trade management** (`management:`); each choice trains a different model:
- `bar`: on every candle in a trade, hold or close 25 / 50 / 100%. A fixed emergency stop protects the trade.
- `bracket`: the entry comes with a stop and a target. When one is reached it closes part (its choice) and places a
  new stop and target.
- `mixed`: on every candle it may hold, close a part, set or move a stop and target, or remove them — switching
  between the two styles whenever it likes.

**Doing nothing while learning** (`do_nothing:` under `training:`)
- `free` (the default): while it learns, a day without a trade scores 0, exactly as in a real account.
- `punished`: while it learns, a day on which it had a chance to trade but opened no trade costs a small
  punishment. This keeps it trying trades early in learning, instead of giving up before it has found what works.
  Only trades that actually open count, and a day without any chance to trade is never punished.
  - `do_nothing_punishment` is the size, in % of your starting capital K per idle day (default 0.05). It is
    the most the model may give up on average per day to avoid sitting out.
  - `do_nothing_fade: true` (the default) shrinks the punishment to zero halfway through learning. The second half
    is free, so the model can drop trades it only took to avoid the punishment, and the finished model trades only
    where it expects real profit. With `false` it stays: the model keeps an urge to trade and may take trades
    expected to lose up to the punishment per day.
- The punishment exists only while learning. Choosing the best model, the report and signals use real profit.
- When to try it: the training log `models/<model>/train_log.csv` has a column `train_idle_share`, the share of
  training days on which the model could have traded but did not. If it climbs towards 1 early while the
  validation result stays near 0, the model gave up on trading. Train a copy with `do_nothing: punished` and
  compare the two with `tgpt compare`. Otherwise keep `free`: on practice data the punishment did not make learning
  more reliable (`docs/DESIGN_do_nothing.md` §9).

```yaml
training: {do_nothing: punished, do_nothing_punishment: 0.05, do_nothing_fade: true}
```

**Safety built in:** size is the % of your starting capital K you would lose if the first stop is hit (0.25–2%, its
choice); no trade can lose more than 1.5× its planned risk (plus gaps); a 3% daily loss stops trading for the day;
backtests stop an account after a 20% drop.

## Install

Python 3.10 or newer. From this folder:

```bash
cd trading_gpt_v0
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

All commands below run from inside `trading_gpt_v0/`.

## Getting forex data (free)

**HistData.com (recommended):**
1. Go to histdata.com → "Download free forex data" → "ASCII" → "1-Minute Bar Quotes" → EUR/USD.
2. Download each year you want (e.g. 2010 to last year), and unzip them all.
3. Put the files (named like `DAT_ASCII_EURUSD_M1_2019.csv`) into `data/import/histdata/`.

These files use New York winter time all year (UTC−5), which the config already knows. The 1-minute candles are
combined into 5-minute candles automatically. For more pairs, add their files too and use `fx_majors_5m`.

**MetaTrader export:** export 5-minute bars to CSV, set `csv_format: metatrader`, and set `data_tz` to your broker's
clock — most brokers run on New York time + 7 hours, which is `data_tz: ny_plus_7`. Wrong time zone = wrong
sessions, so check this carefully.

**Dukascopy CSV:** `csv_format: dukascopy` (times are in UTC).

**Crypto:** `crypto_5m` downloads Binance's free archive automatically.

## Quickstart: the three EUR/USD models

```bash
tgpt pipeline --model eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed --final
tgpt compare --models eurusd_firm_bracket,eurusd_firm_bar,eurusd_firm_mixed
tgpt signal --model eurusd_firm_bracket-final --csv my_latest_eurusd_5m.csv
```

1. `pipeline` imports and prepares the data, trains each model, grades it on validation and test years, and then
   retrains a `-final` copy on all but the test years, for real use. Training a `small` model on CPU takes hours.
2. `compare` prints the three management styles side by side.
3. `signal` prints the action for the latest **closed** candle in your file, for example:

   ```
   LONG: buy limit 1.08421 (valid until 11:05 ET), risk 0.50% of K = 50 → 41,700 units (0.42 lots)
         stop 1.08301 (closes 100%), target 1.08661 (closes 50%)
   ```

   Add `--drop-last` if the newest row is a candle that has not closed yet. If you are in a trade, describe it in a
   small JSON file and pass `--position pos.json`:

   ```json
   {"side": "long", "fill": 1.0842, "d0": 0.0012, "size_pct": 0.5, "open_fraction": 1.0, "realized_R": 0.0,
    "stop": {"price": 1.0830, "frac": 1.0}, "target": {"price": 1.0866, "frac": 0.5},
    "mode": "bracket", "fill_time": "2026-10-01T14:35:00Z", "event": false}
   ```

   `d0` is the distance from your entry to the first stop. For a stop-target model, set `"event": true` right after
   a stop or target closed part of the trade; that is when it decides the new levels.

## Reading the report

Open `models/<model>/eval/test/report.md`. It says, in plain sentences:

- how much the model made, with a 95% range and whether that is distinguishable from luck
- how it did against the textbook Rule-Set A, 20 random traders and doing nothing
- its worst drop from a peak
- the break-even cost
- with costs on: the result before costs, what the costs took and the cost per round trip
- how doing nothing was treated while it learned (free or punished)
- **how it realised the shape**: its favourite entry, stop, target, window and swept pool, and which shape pieces
  were present in its trades

Charts in the same folder: `equity.png` (profit over time vs the baselines), `r_hist.png` (trade results),
`monthly.png`, `realization.png`, `pieces.png` (flexible models) and `trade_1..6.png` (six trades drawn on their
candles).

## Your own markets and models

```bash
tgpt new-dataset --name gbpusd_5m --source csv --csv-dir data/import/histdata --format histdata \
    --raw-interval 1m --train-end 2019-12-31 --val-end 2022-12-31
tgpt new-model --name gbpusd_flex_mixed --datasets gbpusd_5m --preset small --shape flexible --management mixed
tgpt pipeline --model gbpusd_flex_mixed
```

- A **universal** model mixes datasets: `--datasets "eurusd_5m:1,gbpusd_5m:1"`.
- **Index futures:** in the dataset YAML set `calendar: {day_start: "18:00", day_end: "17:00"}` and adjust
  `windows:` (e.g. `ny_am_kz: ["08:30", "11:00"]`).
- **Model sizes:** `tiny` (tests), `small` (default, CPU), `base` (GPU).
- **Punishing doing nothing while it learns:** add `--do-nothing punished` to `new-model` (see "Doing nothing while
  learning" above). `tgpt compare` shows which models learned that way.

## Costs

Costs are switched off by default. To switch them on, add a `costs:` line to a model YAML (it then applies to all
its datasets) or to a dataset YAML (no rebuild needed):

```yaml
costs: {spread_pips: 0.8, slippage_pips: 0.2, commission_per_lot: 2.5}
```

- `spread_pips`: the bid-ask spread; half is paid when a trade opens and half when it closes. Or set
  `spread_from_data: true` when your file has a spread column (MetaTrader exports do).
- `slippage_pips`: extra price lost on market orders and stops (not on limit entries or targets).
- `commission_per_lot`: money per lot, charged **each time an order fills**: when the trade opens and again when it
  closes (a partial close pays its share). So `2.5` costs 5 per lot for a full round trip; if your broker quotes
  the round trip, enter half of it. A lot is 100,000 units of the first currency for forex (the `lot_size` column
  of the universe file).
- `commission_rate`: a commission as a share of the trade's value, per fill (`0.000035` = 3.50 per 100,000
  traded). Both kinds of commission can be on together.
- `commission_currency` (default `USD`): the currency of `commission_per_lot`, normally your account currency.
  Pairs priced in it (EUR/USD) use the amount as it is; pairs that start with it (USD/JPY) are converted with the
  pair's own price. For crosses such as EUR/JPY with a dollar commission, add an approximate rate,
  `commission_fx: {JPY: 150}` (yen per dollar); the tool tells you when one is missing.

On EUR/USD, 2.5 dollars per lot is 0.25 pips each way, 0.5 pips for a round trip.

The model **sees** the costs: on every candle it gets the cost of a round trip compared with the candle size, so it
can learn to trade less when costs bite. Train with the costs you expect to pay; a model is always evaluated with
the costs it was trained with. The report then shows the result before costs, how much the costs took (and how
much of that was commission), and the cost of a round trip in pips next to the break-even cost.

## All commands

| command | what it does |
|---|---|
| `tgpt data import --dataset D` | read your files / download / generate synthetic data |
| `tgpt data build --dataset D` | find sessions, sweeps, structure shifts and gaps; build the features |
| `tgpt data info --dataset D` | summary of a built dataset |
| `tgpt train --model M [--resume\|--overwrite] [--final]` | train (pre-training → warm start → PPO) |
| `tgpt evaluate --model M [--split val\|test]` | write the report card |
| `tgpt signal --model M --csv F [--position P]` | the action for the latest closed candle |
| `tgpt replay --model M --csv F [--from D --to D]` | run a model over any candle file |
| `tgpt compare --models a,b,c` | side-by-side table |
| `tgpt models list` | all trained models |
| `tgpt pipeline --model M[,M2] [--final]` | everything above in order |
| `tgpt new-dataset …` / `tgpt new-model …` | write config files |

## Testing

```bash
pip install -e ".[dev]"
python -m pytest            # fast tests (~30 s)
python -m pytest -m slow    # trains on synthetic forex with a hidden pattern (~45 min)
```

The slow tests check that the model **finds a hidden pattern** planted in synthetic data, that it **finds no profit
in pure noise** (which would mean it is peeking at the future), and that every management style and the flexible
mode run end to end.

## Known limitations

- One position per instrument; no adding to positions; flat at the end of each trading day.
- Fills use candle data with worst-case ordering inside each candle; tick data would be more precise.
- No news calendar; no portfolio risk across instruments.
- Profit is computed in the instrument's quote currency (conversion ignored for intraday holds).
- Live signals rely on you keeping the position file in sync with your broker.
- Models trained before the cost input was added (Addition 1) must be retrained.

_Backtests on past data. Not financial advice._
