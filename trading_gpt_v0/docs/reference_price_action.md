# Updated Deliverable: Verified Citations + Algorithm-Ready Rule-Sets for Price-Action Forex Strategies

## TL;DR
- **Part 1 (citations):** Nearly every important claim in the original report is now verified to a primary or best-available source. The academic anchors (Alanazi 2020, Osler 2003, Taylor & Allen 1992, Park & Irwin 2007, Lo/Mamaysky/Wang 2000, Wangchailert & Paireekreng 2025, Uddin 2021, ESMA 2018) all check out with exact DOIs/URLs and verbatim quotes. Promoter-sourced win rates (ICT "70–80%," any Nial Fuller "%") remain unverifiable and are flagged; the one "independent" ICT Silver Bullet backtest (62.5% over 10 days) traces only to a social-media post and is statistically meaningless.
- **Part 2 (mechanization):** All 15 price-action building blocks can be reduced to deterministic numeric rules with strong multi-source support — the FVG 3-candle rule, TA-Lib CDLENGULFING body-engulf logic, the Williams 5-bar fractal, ICT killzone windows, and the order-block "last opposite candle before BOS" rule are each confirmed across 3–7 independent code/library sources.
- **Three complete, zero-ambiguity bot specs** are provided (ICT liquidity-sweep+FVG day-trader; pin-bar/engulfing-at-key-level swing; supply-demand/chart-pattern swing), each with exact entry, stop, target, sizing and session logic, and each matched to existing open-source implementations a developer can validate against.

---

## Key Findings

### Part 1 — Citation verification status

**Fully verified — primary academic sources:**
- **Alanazi (2020)** — "The bullish and the bearish engulfing patterns: beating the forex market or being beaten?" *The European Journal of Finance*, Vol. 26, No. 15, pp. 1484–1505 (published online 16 Apr 2020). DOI: 10.1080/1351847X.2020.1748679. Confirms 112,792 in-sample daily + 148,992 out-of-sample 4-hour candles, >3 million spot observations, 24 currency pairs, 2000–2018. The "24 pairs / >3 million observations" claim is accurate. **Important correction to flag:** the "~600% / 1,252% gross returns" figure the original report attached to the engulfing study actually belongs to Alanazi & Alanazi's *sister* paper on the piercing line/dark cloud cover patterns — "The profitability of technical analysis: Evidence from the piercing line and dark cloud cover patterns in the forex market," *Cogent Economics & Finance*, DOI 10.1080/23322039.2020.1768648 — which reports "returns of more than 600% after accounting for the transaction costs." The two are frequently conflated online; cite each figure to the correct paper.
- **Osler (2003)** — "Currency Orders and Exchange Rate Dynamics: An Explanation for the Predictive Success of Technical Analysis," *The Journal of Finance*, Vol. 58, No. 5, pp. 1791–1819. DOI: 10.1111/1540-6261.00588. Verbatim: "Take-profit orders cluster particularly strongly at round numbers... Stop-loss orders cluster strongly just beyond round numbers." Round-number clustering confirmed.
- **New York Fed Staff Report 125** (Osler) — Verbatim in the PDF at newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf: "the increase in bounce frequency associated with round numbers in actual exchange rates... averages 4.6 percentage points across three currencies (dollar-mark, dollar-yen, dollar-pound; Osler (2001))."
- **Taylor & Allen (1992)** — "The use of technical analysis in the foreign exchange market," *Journal of International Money and Finance*, Vol. 11, No. 3, pp. 304–314. DOI: 10.1016/0261-5606(92)90048-3. Verbatim: "it is revealed that at least 90 per cent of respondents place some weight on this form of non-fundamental analysis... There is also a skew towards reliance on technical, as opposed to fundamentalist, analysis at shorter horizons." Bank of England survey, November 1988. (The "60% rate it as important as fundamentals" detail is consistent with the paper's within-text tables but the headline verified figure is the 90%; cite the 90%.)
- **Park & Irwin (2007)** — "What do we know about the profitability of technical analysis?" *Journal of Economic Surveys*, Vol. 21, No. 4, pp. 786–826. DOI: 10.1111/j.1467-6419.2007.00519.x. Verbatim: "Among a total of 95 modern studies, 56 studies find positive results regarding technical trading strategies, 20 studies obtain negative results, and 19 studies indicate mixed results."
- **Lo, Mamaysky & Wang (2000)** — "Foundations of Technical Analysis: Computational Algorithms, Statistical Inference, and Empirical Implementation," *The Journal of Finance*, Vol. 55, No. 4, pp. 1705–1765. DOI: 10.1111/0022-1082.00265 (also NBER WP 7613). Kernel-regression pattern recognition; the algorithmic H&S/double-top definitions are used directly in Part 2.
- **Wangchailert & Paireekreng (2025)** — "Enhancing FOREX Market Predictions: A Comparative Study of Candlestick Patterns and the MIDDAM Patterns," *ECTI-CIT Transactions*, Vol. 19, No. 1, pp. 121–134 (Jan 2025). Confirms doji "unreliable indicators of reversals in the FOREX market"; 8 pairs (EUR/USD, EUR/GBP, GBP/USD, GBP/JPY, USD/JPY, USD/CHF, AUD/USD, XAU/USD), 13 years of data.
- **Uddin (2021)** — "Analyzing the Effectiveness of Confluence of Price Action Disciplines in Forex Market," *Journal of Stock & Forex Trading*, Vol. 9:201 (Longdom). Confirms: price-action confluence strategy, 10 pairs, 1 Jul–23 Dec 2020, $5,000 demo account, MT4, 267 trades.
- **ESMA (23 March 2018 Board decision; press release ESMA71-98-128)** — Verbatim: "NCAs' analyses on CFD trading across different EU jurisdictions shows that 74-89% of retail accounts typically lose money on their investments, with average losses per client ranging from €1,600 to €29,000."

**Verified — original backtest/data publishers:**
- **Trading Heroes / Hugh Kimura** — "Backtesting Results: Trending Pin Bar (TPB) on $EURUSD H4 Chart" (author Hugh Kimura; published 17 Sep 2018). Confirmed verbatim: **Jan 2001 – Aug 2018, EUR/USD, 4-hour, 78% win rate, 446.13% total compounded return, tested in Forex Tester.** Exact rules also confirmed (1% risk, tail ≈ 2/3 of total range, stop ~5 pips beyond pin bar, TP at next major S/R or 1R+5 pips). Author bio (former hedge-fund and bank trading-desk experience) confirmed.
- **Bulkowski / thepatternsite.com** — head-and-shoulders bottom (inverse H&S): "Break even failure rate: 11% / Average rise: 45% / Throwback rate: 65% / Percentage meeting price target: 71%" over 3,197 perfect trades, confirmed verbatim. Separately, throwbacks "occur 45 percent of the time in a bull market" (this is the figure the original report cited alongside the 65% — they are two different Bulkowski measures; the 65% is the H&S-bottom throwback rate, the 45% is the general chart-pattern throwback rate). Book: *Encyclopedia of Chart Patterns*, 3rd ed., Wiley, 2021.
- **StockDataAnalytics** — "The Inverse Head and Shoulders pattern succeeds 43% of the time when price retests the neckline after the breakout (a throwback), and 85% of the time when it doesn't... from 67,041 completed trades we tracked across a systematic daily scan of 6,000+ stocks." Confirmed verbatim, including its explicit contradiction of Bulkowski's textbook 89% figure.
- **QuantifiedStrategies.com** — London Breakout on EUR/USD: breakout-above-high "loses money," fading is "better... but average gains are hovering around zero," and "the London breakout strategy needs a lot more parameters or risk management to make it work for the EUR/USD pair." Confirmed.
- **GitHub MHZardary/london-strategy-backtest** — Verbatim: "My investigation shows weak results when applying this strategy. (At least with the most common variations on the mentioned markets)." Tested on EUR/USD, GBP/USD, GBP/JPY with MACD/RSI/news filters, MT5 integration.
- **Nial Fuller / Million Dollar Trader Competition** — Confirmed via PR Newswire, Newswire.com (17 May 2016) and AxiTrader: won the inaugural AxiTrader Million Dollar Trader Competition, **369% return over Feb–Apr 2016**, USD $1 million prize. Independent scrutiny (jltrader.com review) notes the competition entry name "Maverick," a $5,000 minimum stake, and a large drawdown during the run — reinforcing that a competition result achieved with aggressive pyramiding is not evidence of a repeatable win rate.

**FLAGGED — promoter-sourced / unverifiable:**
- **ICT Silver Bullet "70–80% win rate"** — promoter-sourced only. howtotrade.com states "it is said that the ICT silver bullet strategy has a win rate of around 70%-80% if... used properly"; innercircletrader.net gives a self-reported "55–65% win rate at a 1:3 risk-reward target." No independent verification exists. Treat as marketing.
- **ICT Silver Bullet 62.5% / +$6,179.09 on $25k over 10 days** — traces only to a Threads social-media post by @iambriancharles. A 10-day, single-account, non-reproducible sample. Statistically meaningless; flag as anecdote, not a backtest.
- **Nial Fuller specific win-rate %** — as with the previously-flagged "60–65%/67%," no verifiable primary-source win-rate percentage for Fuller's pin-bar method exists. His only verifiable performance claim is the competition return (369%), which is not a win rate. Continue to flag any circulated Fuller win-rate figure as uncited.
- **Pipster.io "throwbacks occur 65% of the time"** — Pipster is restating Bulkowski's H&S-bottom throwback rate. Secondary aggregator; cite Bulkowski (thepatternsite.com) as the primary source.

**Partially verified / needs a direct link before publication:**
- **Ameen (2013), MSc dissertation, British University in Dubai** — candlestick-reversal study across 7 currencies / 3,129 observations could not be independently located within budget. Flag as unverified secondary claim pending BUiD repository access.
- **Forexop engulfing "contrarian across 5 million+ candles / 6 major pairs"** — original-publisher claim (forexop.com) not re-confirmed within budget; verify the specific link.
- **DailyForex London breakout "profit factor >1.5 at 1.5 R:R on GBP/USD"** — corroborated indirectly: QuantifiedStrategies (and secondary Strefa Tradingu) found a profit factor above 1.5 "only showed up with a properly set target (a 1.5 RR)." Attach the specific DailyForex link before citing.
- **NYC Servers "5–10% monthly likely overfitted,"** **FXGlory Python break-and-retest negative expectancy**, and **Schulmeister (2000) MA/momentum on yen/dollar** — treat as secondary/original-publisher. Schulmeister (2000) is a genuine Austrian Institute of Economic Research (WIFO) working paper on the profitability of moving-average and momentum models.

### Part 2 — The 15 building blocks reduced to exact rules
(Full parameters, disagreements, and sources in Details.)

1. **Swing/fractal (Williams):** 5-bar rule — middle bar is the highest high (up-fractal) or lowest low (down-fractal) of 5 consecutive bars (2 before, 2 after). Generalizes to N bars each side. Broadest adoption: **5-bar (order = 2)**; code libraries also use order 3, 5, 6, 10.
2. **BOS / CHoCH:** BOS = a **body close** beyond the most recent confirmed swing in trend direction; CHoCH = first such break against the prevailing trend. Displacement (a fast leg leaving an FVG) is typically required. **Close-based is the more robust and widely adopted convention** (vs wick-based).
3. **Liquidity sweep / stop hunt / Judas swing:** a wick exceeds a prior swing point (or session high/low) then price **closes back inside within 1–3 bars**, leaving a false break.
4. **FVG:** 3-candle rule — **bullish when candle-1 high < candle-3 low; bearish when candle-1 low > candle-3 high.** The single most universally-agreed definition in the toolkit. "Fill/mitigation" = price re-enters the gap.
5. **Order block:** the **last opposite-colored candle before an impulsive, structure-breaking (BOS) move**. Bullish OB = last down candle before an up-move; bearish OB = last up candle before a down-move. Zone = open-to-close (some use full high-low).
6. **Supply/demand zone + freshness:** base = tight consolidation (small-range candles) then a departure move; ATR operationalization — base candles range < ~0.5×ATR, departure > ~1.5–2×ATR. "Fresh/unmitigated" = price has not returned to the zone since creation.
7. **Premium/discount (equilibrium):** 50% of the most recent dealing range (swing high↔low); above = premium (sell), below = discount (buy); refined with the 0.618–0.786 OTE band.
8. **Pin bar:** tail ≥ 2/3 of total range, body ≤ 1/3, close in the opposite third. Compare TA-Lib **CDLHAMMER** (lower shadow ≥ 2× the real body, small/no upper shadow).
9. **Engulfing:** TA-Lib **CDLENGULFING** is body-only — current real body opens beyond and closes beyond the prior real body (+100 bullish / −100 bearish; ±80 when one end matches). Retail educators often demand full-range (wick) engulfing, which is stricter. **Body-engulf is the standard library definition.**
10. **Horizontal S/R clustering:** collect pivot highs/lows, cluster those within a fixed pip band or a fraction of ATR, require ≥2–3 touches, over a lookback window.
11. **Round-number proximity:** .00/.50 handles; coded strategies use a small pip band (typically within ~10–20 pips of a big figure for majors); academic support = Osler clustering.
12. **Session/killzone windows (New York time, DST-adjusted):** London Open 02:00–05:00, NY AM 07:00–10:00 (forex) / 08:30–11:00 (indices), London Close 10:00–12:00, Asia ~20:00–00:00; Silver Bullet 10:00–11:00 and 14:00–15:00.
13. **Break-and-retest:** after a **body-close** break of a level, price returns within a fraction of ATR (or a pip band) of the level **without closing back through it**, within Y bars (commonly ≤10), then resumes — the retest is the trigger.
14. **Chart patterns (H&S, double top/bottom):** two independent code lineages — **Lo-Mamaysky-Wang** (shoulders/tops within **1.5%** of their average; double tops ≥ **22 trading days** apart; 5 extrema from kernel-regression smoothing, **35–38-day** window) and **neurotrader888** (rolling-window pivots **order = 6**; head above both shoulders; shoulder "balance" via a midpoint rule; time-symmetry within a **2.5× ratio**; neckline-break confirmation). TradingView double-top scripts default to **2% peak tolerance + 5% pullback + pivot lookback 5**.
15. **Trendline:** two philosophies — **regression-seed + slope optimization** (neurotrader: `np.polyfit` least-squares over a **30-bar lookback**, then shift the line to the furthest pivot so no candle pierces beyond **1e-5**, scored by squared error) and **pivot-pair connection** (minimum **2 touches** via `scipy.stats.linregress`; pytrendline exhaustively fits lines between pivots, scoring touches against average candle range and rewarding more touches via `2.5 ** num_points`).

---

## Details

### 1. Full citation table (Part 1)

| Claim | Confirmation type | Source & locator |
|---|---|---|
| Engulfing study, 24 pairs, >3M obs, 2000–2018 | Primary academic | Alanazi 2020, *Eur. J. Finance* 26(15):1484–1505, DOI 10.1080/1351847X.2020.1748679 |
| Chart-pattern/candlestick gross returns >600% (net of costs) | Primary academic (sister paper — correct attribution) | Alanazi & Alanazi 2020, *Cogent Econ. & Finance*, DOI 10.1080/23322039.2020.1768648 |
| Round-number order clustering | Primary academic | Osler 2003, *J. Finance* 58(5):1791–1819, DOI 10.1111/1540-6261.00588 |
| 4.6 pp round-number bounce frequency (3 currencies) | Primary (working paper) | NY Fed Staff Report 125 (Osler), newyorkfed.org/…/sr125.pdf |
| ≥90% dealers weight chartist input; skew to technical at short horizons | Primary academic | Taylor & Allen 1992, *JIMF* 11(3):304–314, DOI 10.1016/0261-5606(92)90048-3 |
| 95 studies: 56 pos / 20 neg / 19 mixed | Primary academic | Park & Irwin 2007, *J. Econ. Surveys* 21(4):786–826, DOI 10.1111/j.1467-6419.2007.00519.x |
| Kernel-regression pattern recognition; H&S/DTOP definitions | Primary academic | Lo, Mamaysky & Wang 2000, *J. Finance* 55(4):1705–1765, DOI 10.1111/0022-1082.00265 |
| Doji unreliable in FX; engulfing weak | Primary academic | Wangchailert & Paireekreng 2025, *ECTI-CIT* 19(1):121–134 |
| Confluence system, 10 pairs, 267 trades, H2 2020 | Primary academic (open access) | Uddin 2021, *J. Stock & Forex Trading* 9:201, longdom.org |
| 74–89% retail CFD accounts lose; €1,600–€29,000 avg loss | Primary regulatory | ESMA press release ESMA71-98-128, 23 Mar 2018 decision, esma.europa.eu |
| Trending pin bar 78% WR / 446.13% / Forex Tester | Original backtest publisher | Hugh Kimura, tradingheroes.com/backtesting-results-tpb-eurusd-h4 |
| Inverse H&S 11% / 45% / 65% throwback / 71% target | Original data publisher | Bulkowski, thepatternsite.com/hsb.html; *Encyclopedia of Chart Patterns* 3rd ed. (Wiley 2021) |
| Inverse H&S 43% w/throwback vs 85% w/o; 67,041 trades | Original backtest publisher | stockdataanalytics.com |
| Nial Fuller 369% competition win, Feb–Apr 2016 | Primary press release | PR Newswire / AxiTrader / Newswire.com, May 2016 |
| London breakout weak/losing on EUR/USD | Original backtest publisher | quantifiedstrategies.com/london-breakout-strategy |
| London strategy "weak results" | Source code repo | github.com/MHZardary/london-strategy-backtest |
| ICT Silver Bullet 70–80% WR | Promoter — FLAG | howtotrade.com; innercircletrader.net (self-reported 55–65%) |
| ICT Silver Bullet 62.5% / +$6,179 (10 days) | Social post — FLAG | threads.com/@iambriancharles |
| Ameen 2013 MSc, 7 currencies, 3,129 obs | Unverified — FLAG | British University in Dubai (not located) |
| Forexop engulfing 5M+ candles, 6 pairs | Original publisher — needs link | forexop.com |
| DailyForex profit factor >1.5 at 1.5 RR (GBP/USD) | Secondary corroborated — needs link | dailyforex.com; corroborated by QuantifiedStrategies |
| Pipster 65% throwback | Secondary aggregator | pipster.io — cite Bulkowski as primary |

### 2. Building-block source corroboration (Part 2)

- **FVG (7 sources):** FTMO/Forex Tester, NinjaTrader, LuxAlgo, journalplus.co, 3Commas, extremetomean, and TradingView open-source "FVG Maxing" script all give the identical candle-1/candle-3 non-overlap rule.
- **CDLENGULFING (3 sources):** TA-Lib C source (`ta_CDLENGULFING.c`: "second: white (black) real body that engulfs the prior real body… 100 is returned when the second candle's real body begins before and ends after the first candle's real body"); cloudquantai/TALIB GitHub ("CDLENGULFING is for the body of the candle only, not the wicks"); Medium/Tobi Lux walkthrough.
- **Williams fractal (6 sources):** TradingView support doc, MetaTrader 5 help ("a series of at least five successive bars, with the highest HIGH in the middle"), MQL5 article, LuxAlgo, IFCM, PatternsWizard.
- **Killzones (5 sources):** TradingView scripts by ICTFusion, EmpArchitect, SpxGh0st, RuntimeRascal, skullp (times cross-checked; note some scripts default to UTC and others to America/New_York with DST handling — reconcile before coding).
- **Order block (6 sources):** LuxAlgo library, Strike.money, TradingStrategyGuides, ForexMT4Indicators, pinescriptmarket.com, Falcon AI — all "last opposite candle before a structure-breaking impulse."
- **Chart patterns / trendlines (source code + academic):** neurotrader888/TechnicalAnalysisAutomation (`head_shoulders.py`, `trendline_automation.py`, `rolling_window.py`), LMW 2000 (NBER/UPenn/MIT PDFs), ednunezg/pytrendline, techflare blog, and TradingView jobkouen double-top script.

**Where sources disagree (code as tunable inputs, not hard-coded):**
- Swing/pivot window: order = 2 (5-bar Williams) vs 3 (argrelextrema default in neurotrader's commented SciPy line) vs 5 (TradingView default) vs 6 (neurotrader H&S) vs 10 (neurotrader example).
- BOS: wick vs body close (body-close preferred).
- H&S shoulder equality: LMW uses a **1.5% price tolerance**; neurotrader uses a **geometric midpoint balance rule** (no percentage) plus a **2.5× time-symmetry** ratio — report both; they are genuinely different mechanizations.
- Trendline: regression-optimize (neurotrader) vs 2-point/pivot-pair (techflare, pytrendline).
- FVG: some educators additionally require the middle (displacement) candle to be unusually large; the bare 3-candle geometry does not.

### 3. The three complete, programmable rule-sets

#### RULE-SET A — ICT Liquidity-Sweep + FVG Day-Trader (5-min EUR/USD)
Fully mechanized Silver Bullet / SMC day-trading model.
- **Session filter:** signals only during NY AM killzone 07:00–10:00 ET (or Silver Bullet 10:00–11:00 ET / 14:00–15:00 ET). Convert to broker/UTC with DST handling.
- **Confluence entry (all five required):** (1) **HTF bias** — on 1H, price is in discount (below 50% of the last dealing range) for longs, premium for shorts; (2) **liquidity sweep** — a 5-min wick takes out the Asian-session high/low or a prior swing, then closes back inside within 1–3 bars; (3) **market-structure shift** — a 5-min body close beyond the last opposing micro-swing (BOS/CHoCH); (4) **fresh FVG** — a bullish (C1.high < C3.low) or bearish (C1.low > C3.high) gap forms in the displacement leg; (5) **entry** = limit order at the FVG proximal edge, inside the killzone.
- **Stop-loss:** beyond the swept swing extreme (or the far side of candle-1 of the FVG) + 2-pip buffer.
- **Take-profit:** opposite liquidity pool (prior session high/low); minimum floor 1:2 R; time-exit at session close.
- **Position size:** risk 0.5–1% of equity; lots = (equity × risk%) ÷ (stop-pips × pip-value).
- **Existing implementations:** TradingView "ICT Silver Bullet (JadeCap)" strategy (5-min, FVG in SB window after a liquidity raid, SL at candle-1 body/wick, min-FVG-ticks and max-daily-wins parameters); LuxAlgo Silver Bullet / Price Action Concepts toolkit; multiple GitHub ICT/SMC bots.

#### RULE-SET B — Pin-Bar / Engulfing at Key Level Swing Model (Daily)
Fully mechanized Nial Fuller / Hugh Kimura pin-bar-at-confluence model.
- **Session filter:** act on the daily close only; skip Mondays and 19:00–23:00 GMT entries (Kimura's optimization); avoid high-impact news days.
- **Confluence entry (≥5):** (1) daily trend via stacked MAs or a higher-high/higher-low structure; (2) a **valid pin bar** (tail ≥ 2/3 of range, body ≤ 1/3, close in the opposite third) OR a **CDLENGULFING** body-engulf; (3) the signal candle sits at a **horizontal S/R level with ≥2 prior touches** (pivots clustered within 0.5×ATR); (4) confluence with a **round number** (within ~15 pips of a .00/.50 handle) or a 50–61.8% Fibonacci retracement; (5) minimum 1R of clear room to the next S/R target.
- **Stop-loss:** ~5 pips beyond the pin-bar tail / engulfing extreme (Kimura's exact rule).
- **Take-profit:** next major S/R; if none, 1R + 5 pips (Kimura's rule); optionally 2R given his documented 6.7R average maximum-R on winners.
- **Position size:** 1% risk per trade (Kimura's exact rule).
- **Existing implementations:** Trading Heroes' documented backtests (78% WR TPB, 446% return); numerous MQL4/MQL5 pin-bar EAs; TradingView pin-bar-at-S/R scripts.

#### RULE-SET C — Supply/Demand Zone & Chart-Pattern Swing Model (4H/Daily)
Fully mechanized supply/demand and classic-pattern swing model.
- **Confluence entry (≥5):** (1) automated swing detection via rolling-window pivots (order = 5 or 6); (2) a **fresh (unmitigated) demand/supply zone** — base candles with range < 0.5×ATR followed by a departure > 2×ATR; (3) OR a **validated chart pattern** — double bottom (two troughs within 1.5–2% of their average, ≥22 bars apart, neckline break) or inverse H&S per the LMW/neurotrader rules; (4) HTF trend alignment; (5) a **break-and-retest** confirmation — after the neckline/zone breaks on a body close, price retests within 0.5×ATR without closing back through, within ~10 bars.
- **Stop-loss:** beyond the zone's distal edge / below the pattern's right shoulder or second trough.
- **Take-profit:** measured move (pattern height projected from the neckline) or the next HTF S/R; minimum 1:2.
- **Position size:** 1–2% risk; scale to 2% only with 3+ confluence factors (Uddin/Bulkowski-style confluence grading).
- **Existing implementations:** neurotrader888/TechnicalAnalysisAutomation (Python H&S, double-top and trendline detectors); ednunezg/pytrendline; TradingView supply/demand-zone scripts; QuantConnect/backtrader pattern strategies.

### 4. Summary table — building block, chosen rule, independent confirmations

| # | Building block | Exact numeric rule chosen | # independent confirming sources |
|---|---|---|---|
| 1 | Swing/fractal | 5-bar Williams (middle extreme of 2+1+2); order = N generalization | 6 (TradingView, MT5, MQL5, LuxAlgo, IFCM, PatternsWizard) |
| 2 | BOS / CHoCH | Body close beyond last confirmed swing; CHoCH = first counter-trend break | 4 (LuxAlgo, TradingStrategyGuides, Falcon AI, ACY) |
| 3 | Liquidity sweep | Wick exceeds prior swing then closes back inside within 1–3 bars | 3 (LuxAlgo, innercircletrader.net, TradingView LunqFX) |
| 4 | FVG | Bull: C1.high < C3.low; Bear: C1.low > C3.high | 7 (FTMO, NinjaTrader, LuxAlgo, journalplus, 3Commas, extremetomean, TradingView) |
| 5 | Order block | Last opposite-colored candle before structure-breaking impulse | 6 (LuxAlgo, Strike, TSG, ForexMT4Indicators, pinescriptmarket, Falcon AI) |
| 6 | Supply/demand + freshness | Base range < 0.5×ATR; departure > ~2×ATR; unmitigated = untouched | 3 (Falcon AI, LuxAlgo, Strike) |
| 7 | Premium/discount | 50% of last dealing range; OTE 0.618–0.786 | 2 (LuxAlgo, innercircletrader.net) |
| 8 | Pin bar | Tail ≥ 2/3 range, body ≤ 1/3, close in opposite third; cf. CDLHAMMER shadow ≥ 2× body | 2 (Trading Heroes, TA-Lib) |
| 9 | Engulfing | TA-Lib CDLENGULFING body-only (open beyond & close beyond prior body) | 3 (TA-Lib C source, cloudquantai GitHub, Medium/Tobi Lux) |
| 10 | Horizontal S/R | Cluster pivots within a pip band or fraction of ATR; ≥2–3 touches | 2 (journalplus, TradingView pivot scripts) |
| 11 | Round number | Within ~10–20 pips of a .00/.50 handle | 2 (Osler academic, howtotrade) |
| 12 | Killzones (ET) | London 02:00–05:00; NY AM 07:00–10:00; London Close 10:00–12:00; Asia ~20:00–00:00; SB 10–11 & 14–15 | 5 (ICTFusion, EmpArchitect, SpxGh0st, RuntimeRascal, skullp) |
| 13 | Break-and-retest | Return within 0.5×ATR of broken level, no close back through, within ~10 bars | 2 (QuantifiedStrategies, Strefa Tradingu) |
| 14 | H&S / double top | LMW: 1.5% tol, ≥22 bars, 5 extrema; neurotrader: order = 6 pivots, 2.5× time symmetry, neckline break; TV: 2% + 5% pullback, lookback 5 | 3 (LMW 2000, neurotrader888, TradingView jobkouen) |
| 15 | Trendline | Regression-seed + optimize (lookback 30, pierce tol 1e-5) OR ≥2-touch pivot connect | 3 (neurotrader888, pytrendline, techflare) |

---

## Recommendations

1. **Publish with the flagged claims clearly demoted.** Keep the eight academic anchors as the report's evidentiary backbone. Explicitly label the ICT win-rate figures (70–80%, 62.5%) and any Nial Fuller "%" as promoter/anecdotal and non-reproducible — never present them as evidence of an edge. Correct the Alanazi attribution so the "600%+" return figure is cited to the *Cogent* piercing-line paper, not the engulfing paper.
2. **Chase the three partially-verified items** (Ameen 2013, Forexop, DailyForex) directly via their source pages before final publication; if a primary link cannot be produced, downgrade to "claimed, unverified."
3. **Build Rule-Set A first as the reference bot.** It has the most existing open-source implementations to validate against (JadeCap, LuxAlgo) and its logic is the most fully deterministic. Benchmark: if a faithful cost-inclusive backtest fails to beat a 1:2-R breakeven over 12+ months and 200+ trades, discard the discretionary "edge" narrative for that model.
4. **Hard-code parameters only where sources agree** (FVG geometry, CDLENGULFING, 5-bar fractal, killzone windows) and expose the disputed parameters as tunable inputs (swing order 2/3/5/6; wick vs body BOS; zone ATR multiples; H&S 1.5% tolerance vs midpoint-balance rule; trendline regression vs 2-point). Run walk-forward optimization only on the disputed set to avoid overfitting.
5. **Decision-changing thresholds:** if out-of-sample net profit factor < 1.1 after realistic spread/commission, treat the strategy as un-mechanizable edge and revert to the academic conclusion — technical edges in FX are real but small and highly cost-sensitive (Alanazi's 7.6-pip average transaction cost; Park & Irwin's degradation of TA profitability since the early 1990s).

## Caveats
- Most "win rate" claims in this space are marketing. The only rigorous, reproducible numbers are academic (small, cost-sensitive edges) and a handful of transparent independent backtests (Kimura, QuantifiedStrategies, StockDataAnalytics) — several of which are **negative** on popular retail strategies (London breakout on EUR/USD; inverse-H&S throwbacks; doji in FX).
- Discretionary concepts (order blocks, S/D "freshness," "valid" liquidity sweeps, "displacement") can be coded, but every mechanization forces judgment calls that change results; the parameter disagreements above are material and should be treated as first-class model risk.
- The ICT 62.5% figure rests on a single social-media post over a 10-day window — statistically meaningless. The 70–80% figures have no primary source at all. Nial Fuller's 369% is a real, verified competition result achieved via aggressive pyramiding with a large drawdown — not a win rate and not a repeatable expectancy.
- Headline backtest returns (446%, 600%+, 1,252%) are generally gross or pre-slippage; Alanazi's own central finding is that transaction costs materially erode the pattern edge, and the London-breakout and inverse-H&S-throwback tests show popular retail rules often carry negative or near-zero net expectancy.