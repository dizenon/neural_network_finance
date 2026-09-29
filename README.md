# MarketGPT — a "GPT for prices"

MarketGPT works like a large language model, but for markets. An LLM reads words and predicts the next word.
MarketGPT reads a history of **price and volume** and predicts what comes next: not one guess, but
**hundreds of plausible future price paths**. Together they form a "fan" of likely outcomes.

| An LLM… | MarketGPT… |
|---|---|
| learns from millions of documents | learns from thousands of price histories |
| turns text into words (tokens) | turns each bar (e.g. each trading day) into a two-part "word": *how much the price moved compared with its usual moves* and *how busy trading was* |
| continues your prompt | continues the recent history of a stock, ETF, index, coin… |
| can write many different continuations | samples many future price paths, which give ranges and probabilities |

The full technical design is in [`docs/DESIGN.md`](docs/DESIGN.md).

## What to expect (please read)

- **Nobody can reliably predict whether a price will go up or down tomorrow, and this model can't either.**
  Expect it to call the direction right about 50–52% of the time.
- What it *can* learn:
  - calm and wild periods tend to persist
  - big surprises happen more often than a bell curve suggests
  - trading volume and price swings are linked
- So its real value is a **calibrated range** of future prices, a measure of risk, not a crystal ball.
- Every trained model gets an honest report card comparing it with simple rules on data it never saw.
- **This is not financial advice.** Never trade on these forecasts alone.

## Install

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

## Quickstart: US stocks, daily

Two commands:

```bash
marketgpt pipeline --model stocks_daily_small --final
marketgpt forecast --model stocks_daily_small-final --symbol AAPL
```

1. **The first command** does everything in order:
   - downloads about 330 US stocks, ETFs and indices from Yahoo Finance
   - turns them into tokens
   - trains a small model (about 1–3 hours on a normal computer; minutes with a GPU)
   - grades it on data it never saw
   - retrains it on all the data (`-final`) for real forecasting
2. **The second command** prints a summary like this:

   ```
   In 20 bars (~2026-10-27): median 231.40 | 80% range 212.10–251.90 | chance above today 53%
   ```

   It also saves `forecasts/stocks_daily_small-final/AAPL_<date>/`, containing:
   - `fan_chart.png`: the picture of the forecast
   - `summary.csv`: price percentiles for each future day
   - `paths.csv`: every simulated path

### How to read the fan chart
- The **black line** is recent history.
- The **dark blue line** is the median forecast: half the simulated paths end above it, half below.
- The **shaded bands** hold 50%, 80% and 90% of the simulated paths. A wide band means the model expects big
  moves (high risk). A narrow band means it expects calm.
- In evaluation charts, the **orange line** shows what really happened.

### How good is the model?
Open `models/stocks_daily_small/eval/test/report.md`. It includes sentences such as *"out of every 100 cases,
the model's 80% range contained the real outcome 79 times (ideal: 80)"*. `marketgpt models list` shows all
your trained models side by side.

## Your own markets and models

The system is a **model factory**. A *dataset* is one short config file. A *model* is another config file
naming one or more datasets.

**A new market** (any instrument Yahoo covers: stocks, ETFs, indices, FX like `EURUSD=X`, futures like `CL=F`,
crypto like `BTC-USD`):
1. Create a CSV with a `symbol,asset_class` header and one row per instrument. Asset classes: `equity`,
   `etf`, `index`, `fx`, `crypto`, `commodity`, `rate`, `other`.
2. Run:

   ```bash
   marketgpt new-dataset --name fx_daily --source yahoo --interval 1d \
       --universe configs/universes/fx.csv --train-end 2018-12-31 --val-end 2021-12-31
   marketgpt new-model --name fx_small --datasets fx_daily --preset small
   marketgpt pipeline --model fx_small --final
   ```

**Crypto (hourly):** `configs/datasets/crypto_hourly.yaml` uses Binance's free archive; see
`configs/models/crypto_hourly_base.yaml`.

**Your own CSV files:**
- Use `--source csv --csv-dir path/to/folder`, one file per instrument.
- Columns: a date/time column, a close (or adjusted close) column, and optionally volume.

**A universal model** trained on several markets at once:

```bash
marketgpt new-model --name universal --datasets "us_stocks_daily:1.0,crypto_hourly:1.0" --preset small
```

**Fine-tuning:** add `--init-from <existing model>` to start from a trained model's weights. The existing model
must use the same preset.

**Model sizes:** `tiny` (tests), `small` (default, runs on a laptop), `base` and `large` (need a GPU and far
more data).

## All commands

| command | what it does |
|---|---|
| `marketgpt data download --dataset D` | download raw bars |
| `marketgpt data build --dataset D` | clean, tokenize and split into train / validation / test periods |
| `marketgpt data info --dataset D` | print a dataset summary |
| `marketgpt train --model M [--resume\|--overwrite] [--final]` | train (early-stops automatically) |
| `marketgpt evaluate --model M [--split val\|test]` | write the report card |
| `marketgpt forecast --model M (--symbol S \| --csv F)` | forecast future prices |
| `marketgpt models list` | compare all trained models |
| `marketgpt pipeline --model M [--final]` | everything above in order |
| `marketgpt new-dataset …` / `marketgpt new-model …` | write new config files |

## Testing

```bash
pip install -e ".[dev]"
pytest              # fast tests (< 1 minute)
pytest -m slow      # end-to-end: trains on simulated markets with known patterns (~2 minutes)
```

The end-to-end tests train a model on simulated prices with known volatility patterns and check that:
- the model learns those patterns
- its forecast ranges are honest
- it cannot "learn" from pure noise, which proves it never peeks at the future

## Known limitations

- **Survivorship bias:** the stock list is today's large companies.
- **Yahoo Finance** is unofficial and rate-limited.
- **Negative prices** (e.g. oil in April 2020) are dropped.
- **Intraday history on Yahoo** is short.

_Probabilistic estimates, not financial advice._
