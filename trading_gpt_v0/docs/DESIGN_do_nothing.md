# Addition 2 — a learning toggle: is doing nothing free or punished?

**Status:** designed and tested as a prototype; **not implemented yet.** Implement it by following §A literally.

**This document holds two things:**
- **§A, the procedure.** It is mechanical: apply two ready patches, run the tests, commit and push.
- **§0–§10, the explanation.** What each patch changes and why, with the exact code. Use these sections to review
  the change, and for the hand-edit fallback in §A.4.

**The code was prototyped and tested before this document was committed:**
- The patches in `docs/patches/` were generated from the prototype, byte for byte, and were checked to apply
  cleanly in order (N1, then N2) on a copy of the repository as committed with this document.
- After N1: 68 fast tests passed (the 62 existing ones plus 6 new ones).
- With the toggle off (`free`, the default), training was shown to be **bit-for-bit identical** to the code before
  this addition (§6).
- 18 training runs on practice data (§9). There, the punishment did **not** make learning more reliable; read §9
  before recommending it.
- The full slow suite passed (5/5) on the prototype (§10).

**What wins when sources differ:** the patch beats the prose in this document, and this document beats `DESIGN.md`.
`DESIGN.md` itself is updated in N2.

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
   - It must end with `62 passed, 5 deselected`.
   - Use `python -m pytest`, never a bare `pytest`.

### A.2 Each milestone: the same five steps
For milestone `M` (N1, then N2), with `P = trading_gpt_v0/docs/patches/do_nothing_M.patch`:

1. `git apply --check P` must print nothing. If it prints an error, go to §A.4.
2. `git apply P`.
3. `git status --short` must list exactly the files in the table in §A.3, nothing more and nothing less
   (`M` = modified, `??` = new file).
4. Run the tests the table names. They must show exactly the expected count, with no failures and no errors.
5. Commit and push:
   1. `git add` exactly the paths the table names.
   2. `git commit` with the message from the table, followed by the session's attribution lines.
   3. `git push -u origin claude/clever-franklin-vm7a6c`.
   - If the push fails because of the network, retry after 2, 4, 8 and 16 s.
   - The message "push negotiation failed" is harmless. Confirm the push with
     `git ls-remote origin claude/clever-franklin-vm7a6c`, which must equal `git rev-parse HEAD`.

### A.3 The milestones

All paths are relative to the repository root, exactly as `git status --short` prints them when run there.

| M | what it does (sections) | `git status --short` after applying | tests (run in `trading_gpt_v0/`) | `git add` | commit message |
|---|---|---|---|---|---|
| **N1** | the setting, the punishment in PPO, the training log and card, the report/compare/list labels, the `new-model` flag, the tests and one smoke config (§2–§5, §7) | `M trading_gpt_v0/configs/models/syn_flex_bracket.yaml`, `M trading_gpt_v0/src/trading_gpt_v0/cli.py`, `M trading_gpt_v0/src/trading_gpt_v0/config.py`, `M trading_gpt_v0/src/trading_gpt_v0/constants.py`, `M trading_gpt_v0/src/trading_gpt_v0/evaluate.py`, `M trading_gpt_v0/src/trading_gpt_v0/ppo.py`, `M trading_gpt_v0/src/trading_gpt_v0/registry.py`, `M trading_gpt_v0/src/trading_gpt_v0/train.py`, `M trading_gpt_v0/tests/test_tg_end_to_end.py`, `?? trading_gpt_v0/tests/test_tg_do_nothing.py` | `python -m pytest -q` → `68 passed, 5 deselected` | `git add trading_gpt_v0/src trading_gpt_v0/tests trading_gpt_v0/configs` | `trading_gpt_v0 N1: a learning toggle that can punish doing nothing` |
| **N2** | docs (§8) | `M CLAUDE.md`, `M trading_gpt_v0/CLAUDE.md`, `M trading_gpt_v0/README.md`, `M trading_gpt_v0/docs/DESIGN.md`, `M trading_gpt_v0/docs/DESIGN_do_nothing.md`, `M trading_gpt_v0/docs/HANDOFF.md` | `python -m pytest -q` → `68 passed, 5 deselected`; commit and push; **then the slow suite (§A.5)** | `git add CLAUDE.md trading_gpt_v0/CLAUDE.md trading_gpt_v0/README.md trading_gpt_v0/docs` | `trading_gpt_v0 N2: docs for addition 2` |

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
   - §2–§7 show the same N1 edits as readable code. §8 lists the N2 edits.
3. Run the milestone's tests. They must show the table's count.
4. Commit as usual, and tell the user in one sentence that the patch did not apply and why.

### A.5 After N2: the slow suite, then the report to the user
1. **Run the slow suite in the background.** From `trading_gpt_v0/` run, with `run_in_background`:
   `python -m pytest -m slow -q --basetemp=/tmp/tgpt_slow > /tmp/tgpt_slow.log 2>&1; echo "exit $?" >> /tmp/tgpt_slow.log`
   - It takes about 30–50 minutes on 4 CPUs.
   - Wait with `until grep -q "^exit" /tmp/tgpt_slow.log; do sleep 30; done` in Bash calls with a timeout of at most
     590 s, repeated as needed. A plain `sleep N` is blocked.
   - It must end with `5 passed` and `exit 0`.
   - The trained test models are kept under `/tmp/tgpt_slow/e2e0/models/`.
2. **If `test_learns_planted_edge` or `test_no_phantom_profit_on_noise` fails:**
   1. Both models train with `do_nothing: free`, which is bit-for-bit the code before this addition (§6). In a
      container with 4 CPUs they reproduce the numbers in §10. Compare
      `/tmp/tgpt_slow/e2e0/models/syn_firm_bracket/model_card.json` (`training.best_iter`,
      `training.best_val_utility`) with §10.
   2. If they differ, check `python -c "import os; print(os.cpu_count())"`: the reference numbers need 4. A
      different number of CPUs changes the arithmetic order inside PyTorch, and with it every training result (§9.1).
      Report that to the user; do not change anything.
   3. If they match §10 and a test still fails, follow DESIGN §16's ladder and change nothing else:
      - Set `training: {iters: 600}` in `configs/models/syn_firm_bracket.yaml` and rerun that test.
      - If it still fails, set the plant `strength` to `0.45` in `configs/datasets/synthetic_fx.yaml` and rerun.
      - If it still fails, there is a bug: debug env fills, features and masks. Never loosen a threshold.
   4. Commit any config change with the message `trading_gpt_v0: planted-edge calibration (DESIGN §16)` and push.
3. **If any other slow test fails:** debug it. Do not skip, mark xfail or loosen anything.
4. **Tell the user, in plain English and briefly:**
   - what changed (§1)
   - how to switch it on: `training: {do_nothing: punished}` in a model YAML, or
     `tgpt new-model … --do-nothing punished`; the level `do_nothing_punishment` (default 0.05, in % of capital
     per idle day) and `do_nothing_fade: false` for a punishment that stays
   - that nothing else changes: `free` is the default, and existing models and datasets keep working
   - the test results
   - what the practice-data runs showed (§9.5), in two or three sentences: the slight punishment changed little,
     stronger ones made trading worse, and luck between random starts mattered most
   - that the fade ends halfway through learning rather than at the very end, and why (§0.2 item 4)
   - then ask what they would like next

---

## 0. Context

### 0.1 The request (the user's words)
> "I want to add a toggle for the learning. Currently, if I am not mistaken, the model learns only through positive
> profit as reward (and negative profit,ie loss, as punishment). Yet the model might learn to "do nothing". So I want
> to have a toggle for learning with two options: one being no punishment nor reward for "do nothing" (the current,
> default case) and the other being a slight punishment for "do nothing". Yet I am not sure how the punishment level
> for do nothing should be."

**Told to the user before asking:**
- **Their reading is right.** A day of doing nothing scores exactly 0. Losses count a little more than equal gains
  because of the `caution` setting.
- **Their worry is real.** In the last slow-suite training on the planted edge, validation trades per day fell from
  1.25 at iteration 25 to 0.07–0.12 at iterations 100–175, then recovered to about 1 by iteration 300. On pure noise
  the opposite happened: the model kept trading (0.27–0.97 trades per day) and lost a little.
- **A challenge.** A punishment that stays makes the model accept trades expected to lose up to the punishment per
  idle day, and a real account never charges for sitting out. A punishment that fades keeps the model trying early
  and leaves the finished model caring only about real profit.
- **The rules:**
  - The scoreboard stays honest: picking the best model and every report use real profit only.
  - An idle day is a day with at least one chance to trade but no trade opened.
  - Only trades that actually open count.
  - Off changes nothing.
- **The level** is in % of capital per idle day: the most the model may give up on average per day to avoid sitting
  out. The starting suggestion was 0.05%, to be tested on practice data (§9).

**Q&A.** *"Should the punishment for doing nothing fade out during learning, or stay the whole time?"*
- The options were: Fade out (Recommended) / Stay the whole time / Both, as a setting.
- The user chose **"Both, as a setting"**, whose text said: "A setting chooses fade or stay. Fade is the default
  whenever the punishment is switched on."

**Instruction from the user (same answer):** *"Design it such that you dont just say what to do but also how to
implement it exactly, leaving no room for ambiguity since i will lower the effort level of the claude model to save
some tokens. The lower effort might deviate and guess badly in case of a gap in design. Also put this design
principle to claude.md please"*.
- The principle is in the repo-root `CLAUDE.md` and in `trading_gpt_v0/CLAUDE.md` (commit `6d1a331`).
- It is why §A, the patches and the exact code below exist.

### 0.2 Decisions
1. **Three settings under `training:`** in a model YAML. They change how the model learns, not how it trades.

   | key | values | default | meaning |
   |---|---|---|---|
   | `do_nothing` | `free`, `punished` | `free` | the toggle |
   | `do_nothing_punishment` | a number above 0 and at most 1 | 0.05 | % of capital K per idle day; used only when punished |
   | `do_nothing_fade` | `true`, `false` | `true` | true: the punishment fades to 0 by the halfway point of learning; false: it stays |

   `tgpt new-model … --do-nothing punished` writes `training: {do_nothing: punished}`.
2. **An idle day** is a training day on which the model had at least one chance to trade but opened no trade.
   - A chance is an **entry decision**: a bar where it is flat, entries are allowed and long or short is allowed by
     the mask. In firm mode that is a bar with the full shape; in flexible mode any such bar.
   - Only a **filled** trade counts as trading. An order that never fills does not count, otherwise the model could
     dodge the punishment with orders placed too far away ever to fill.
   - A day without any chance is never punished.
3. **Where it acts:** on the PPO rewards only. The punishment is subtracted from the reward of the idle day's last
   decision, so it arrives when the day ends without a trade. Its unit is the reward's unit (% of K): an idle day
   scores −0.05 instead of 0.
4. **The fade:** `punishment_at(it) = do_nothing_punishment × max(0, 1 − it / max(1, (iters − 1)/2))` at PPO
   iteration `it` (0-based). It is full at the first iteration, shrinks in a straight line to 0 at the halfway point,
   and stays 0 for the whole second half of learning.
   - **Why the halfway point and not the end:** the free second half lets the model unlearn trades it took only to
     avoid the punishment. A first version faded to 0 only at the last iteration. On costly noise it left the model
     still trading heavily at the end: −15.4% on the test days, against −2.1% with the halfway fade and −1.2% with
     no punishment (§9).
   - This refines the option the user chose, whose text was "full strength at the start of learning, zero by the
     end". Tell them in plain words (§A.5).
   - With `do_nothing_fade: false` it stays at full strength.
   - `--iters N` and a `-final` model's `max(1, best_iter)` iterations shorten the schedule the same way they shorten
     the learning rate and entropy schedules.
   - Early stopping can end training before the punishment has faded completely. The checkpoint kept is still the
     best on real profit.
5. **The scoreboard stays honest.** These never include the punishment:
   - the validation score that picks the best checkpoint, and early stopping
   - the report, `compare` and `models list` figures
   - `signal` and `replay`
   - the warm start (it imitates the textbook) and pre-training
6. **Visible everywhere it matters:**
   - the training log gets two columns, `train_idle_share` and `punishment`
   - the model card records the three settings
   - the report says how doing nothing was treated
   - `compare` and `models list` get a "doing nothing" column
7. **Off changes nothing.** With `free`, training is bit-for-bit what it was before this addition (§6).
   - Existing models need **no** retraining; checkpoints, features and datasets are unchanged.
   - Cards written before this addition have no do-nothing fields and are shown as `free`, which is how those models
     learned.

### 0.3 Honest notes
- **A punishment that stays makes the model accept losing trades.** If an idle day costs p, any trade expected to
  lose less than p looks better than sitting out. In a real account sitting out costs nothing, so those trades lose
  real money. That is why fade is the default; use `do_nothing_fade: false` only knowingly.
- **Token trades.** The cheapest way to avoid the punishment is one small trade a day.
  - With costs off, a coin-flip trade at the smallest size (0.25% of K at risk) costs only about 0.003 points, which
    is the caution curvature: (u(+0.25%) + u(−0.25%))/2 = (0.2469 − 0.2532)/2.
  - So with costs off, any punishment above about 0.003 makes a token trade worth taking while the punishment lasts.
  - With costs on, a token trade also pays its round trip. On EUR/USD with a 1-pip round trip and a 10-pip stop at
    0.25% risk, that is about 0.025% of K.
  - With fade, token trades stop paying as the punishment shrinks.
- **The experiments use few training runs** (§9): three random starts for `free` and for the default punishment,
  one for each other setting. Training results depend on luck: the same settings with a different random start can
  end quite differently (HANDOFF §10). Read §9 as an illustration, not a measurement.
- **Calibrated on synthetic data only.** On real markets the right level may differ; compare a free and a punished
  model with `tgpt compare`.
- **On the practice data the punishment did not make learning more reliable** (§9).
  - The slight level changed little, and stronger levels made the model trade more but worse.
  - With costs on and no edge, punished models traded more than free ones and mostly lost a little more.
  - The toggle is still worth having for real data, where a model may give up for reasons the practice data does
    not show. It is off by default and costs nothing when off.

### 0.4 Not included (say so if asked)
- A reward (bonus) for trading. A punishment for an idle day does the same job without paying for activity.
- A punishment per skipped chance instead of per day. The number of chances differs hugely between firm mode (a few
  per day) and flexible mode (almost every bar), so one level could not fit both.
- Counting the punishment in the validation score or in any report.
- A quota of trades per week or month.
- Showing "did not beat doing nothing on validation" in the report (a separate idea, HANDOFF §10).
- Any change to the warm start, the entropy bonus, the reward formula or the environment.
- Training several random starts and keeping the best on validation. On the practice data that would probably do
  more against bad luck in learning than the punishment does (§9.5). It is a candidate for a later addition.

---

## 1. In plain words

While the model learns, every replayed day ends with a score: the change in its cautious-growth measure of profit.
Today a day without a trade scores 0, exactly like a real account.

With `do_nothing: punished`, a day on which the model **could** have traded but did not scores a little below 0:
−0.05, as if it had lost 0.05% of its starting capital (5 on a 10,000 account). That nudges it
to keep trying trades early in learning, when it might otherwise give up before it has found what works.

By default the nudge **fades**: full strength at the start of learning, zero by the halfway point, and none in the
second half. The second half lets the model drop trades it only took to avoid the punishment, so the finished model
trades only where it expects real profit. With `do_nothing_fade: false` the nudge **stays**, and the finished model
keeps an urge to trade: it will take trades expected to lose up to the punishment per day rather than sit out.

The punishment exists only while learning. Choosing the best model, every report and every signal use real profit.

**The fade for a 300-iteration run** (`tiny` preset) with `do_nothing_punishment: 0.05`:

| PPO iteration (0-based) | 0 | 50 | 100 | 149 | 150 to 299 |
|---|---|---|---|---|---|
| punishment for an idle day | 0.05 | 0.0333 | 0.0166 | 0.00017 | 0 |

---

## 2. Settings (`constants.py`, `config.py`, `cli.py`) — N1

**`constants.py`** — one new line after `MANAGEMENTS`:

```python
DO_NOTHING = ["free", "punished"]  # learning toggle: is a day without a trade punished? (DESIGN_do_nothing §2)
```

**`config.py`:**
1. Import `DO_NOTHING` (alphabetical place in the `from .constants import (...)` list, after `DEFAULT_WINDOWS`).
2. `TRAIN_COMMON` ends with
   `device="auto", do_nothing="free", do_nothing_punishment=0.05, do_nothing_fade=True)`.
3. `TrainSpec` gets three fields after `device: str = "auto"`:

   ```python
       do_nothing: str = "free"  # "free" or "punished": is a day without a trade punished? (DESIGN_do_nothing §2)
       do_nothing_punishment: float = 0.05  # % of K per idle day, used when do_nothing is "punished"
       do_nothing_fade: bool = True  # True: the punishment shrinks to 0 by the halfway point of PPO; False: it stays
   ```

4. A validator after `_check_costs`:

   ```python
   def _check_do_nothing(d: dict, where: str) -> None:
       """Validate the do-nothing settings of a resolved training dict in place (DESIGN_do_nothing §2)."""
       if d["do_nothing"] not in DO_NOTHING:
           raise TGPTError(f"{where}: do_nothing must be one of {DO_NOTHING}")
       p = d["do_nothing_punishment"]
       if not _number(p) or not 0 < p <= 1:
           raise TGPTError(f"{where}: do_nothing_punishment must be a number above 0 and at most 1 (% of capital per "
                           "idle day); to switch the punishment off, use do_nothing: free")
       d["do_nothing_punishment"] = float(p)
       if not isinstance(d["do_nothing_fade"], bool):
           raise TGPTError(f"{where}: do_nothing_fade must be true or false")
   ```

   - The value is checked even when `do_nothing` is `free`, so one rule applies. The default passes.
   - The upper bound 1 catches unit mistakes: `5` would mean 5% of capital per idle day, more than a normal trade
     risks.
5. `resolve_train` calls it after merging: `d.update(spec.training)`, then
   `_check_do_nothing(d, f"model {spec.name}.training")`, then `return TrainSpec(**d)`.
6. `model_spec_from_dict` calls `resolve_train(spec)` right after the existing `_check_keys(spec.training, …)` line,
   so a bad value fails when the YAML is loaded, as costs already do. Unknown keys under `training:` still fail
   there with "unknown keys".

**`cli.py`** — `new-model` gets a flag, and writes the setting only when it is `punished`, so free models' YAML files
stay as they are today:

```python
    x.add_argument("--do-nothing", dest="do_nothing", default="free", choices=["free", "punished"],
                   help="punish days without a trade while the model learns (DESIGN_do_nothing)")
```

```python
    if a.do_nothing == "punished":
        d["training"] = {"do_nothing": "punished"}
```

The level and the fade are edited in the YAML (`do_nothing_punishment`, `do_nothing_fade`); there are no CLI flags
for them.

---

## 3. The punishment in learning (`ppo.py`) — N1

Four new functions after `decision_rewards`, and two changes to `ppo_update`.

```python
def punishment_at(tspec, it: int, iters: int) -> float:
    """The punishment for an idle day at PPO iteration `it` (0-based) of a run of `iters` iterations, in % of K
    (DESIGN_do_nothing §3). It is 0 when doing nothing is free. With do_nothing_fade it shrinks in a straight line
    from full strength at the first iteration to 0 at the halfway point and stays 0 after it, so the second half of
    learning can unlearn trades taken only to avoid the punishment; without fade it stays at full strength."""
    if tspec.do_nothing != "punished":
        return 0.0
    if not tspec.do_nothing_fade:
        return float(tspec.do_nothing_punishment)
    return float(tspec.do_nothing_punishment) * max(0.0, 1.0 - it / max(1.0, (iters - 1) / 2))


def idle_days(records: list, daily) -> list[int]:
    """Rollout days (indices into picks and daily) on which the model had at least one chance to trade, i.e. an
    entry decision, but opened no trade (DESIGN_do_nothing §3)."""
    chances = sorted({r["day"] for r in records if r["kind"] == 0})
    n_trades = daily["n_trades"].to_numpy()
    return [d for d in chances if n_trades[d] == 0]


def idle_share(records: list, daily) -> float:
    """Share of the days with a chance to trade on which the model opened no trade (0 when there was no chance)."""
    chances = {r["day"] for r in records if r["kind"] == 0}
    return len(idle_days(records, daily)) / len(chances) if chances else 0.0


def punish_idle_days(R: np.ndarray, by_day: dict, records: list, daily, punishment: float) -> np.ndarray:
    """A copy of the decision rewards R with `punishment` subtracted from the last decision of every idle day: the
    punishment arrives when the day ends without a trade (DESIGN_do_nothing §3)."""
    R = R.copy()
    for d in idle_days(records, daily):
        R[by_day[d][-1]] -= punishment
    return R
```

`ppo_update` gains a keyword argument with the default 0.0, so every existing call still works:

```python
def ppo_update(model, opt, res, picks, datasets, style, tspec, ent_coef, device, rng,
               punishment: float = 0.0) -> dict:
```

and, right after `R, by_day = decision_rewards(records, res.rewards)`:

```python
    if punishment > 0:
        R = punish_idle_days(R, by_day, records, res.daily, punishment)
```

**Why this is exact:**
- `records` are the rollout's decision rows (`backtest.run_days(record=True)`); `kind == 0` is an entry decision.
  The env asks for an entry decision only when long or short is allowed (`DayEnv.kind`), and a market entry is then
  always available, so every entry decision is a real chance to trade.
- `r["day"]` is the day's index in the rollout, and `res.daily` has one row per day in the same order, so
  `daily["n_trades"][d]` belongs to that day.
- `n_trades` counts closed trades. Training days are complete days, and every open trade is closed at the day's last
  bar, so it equals the number of trades opened that day.
- `decision_rewards` sorts each day's rows by bar, so `by_day[d][-1]` is the day's last decision. Its reward already
  runs to the end of the day; adding the punishment there puts it at the day's end.
- GAE then spreads it back through the value estimate, like any other reward. The value head sees
  `trades_today` and `entries_allowed` in the position features, so it can learn when a punishment is coming.
- With `free`, `punishment` is always 0, the `if` is skipped and `R` is untouched: nothing else in the update
  changes.

---

## 4. The training loop, log and card (`train.py`) — N1

1. Import `idle_share` and `punishment_at` from `.ppo`.
2. `LOG_FIELDS` gets two columns **at the end**, so a run resumed from an older `train_log.csv` keeps every existing
   column in place: `"train_idle_share"` and `"punishment"`.
3. In the PPO loop:
   - before sampling: `punishment = punishment_at(t, it, iters)` (`it` is still the 0-based iteration here)
   - `ppo_update(..., rng, punishment=punishment)`
   - after `train_util`: `idle = idle_share(res.records, res.daily)`
   - the every-10-iterations log line also prints `idle %.0f%%` and `punishment %.4f`
   - the `train_log.csv` row also gets `train_idle_share=idle` and `punishment=punishment`
4. The card's `training` section gets `"do_nothing"`, `"do_nothing_punishment"` and `"do_nothing_fade"`.

Exact code of the loop after the change:

```python
        ent_coef = t.entropy_start + (t.entropy_end - t.entropy_start) * it / max(1, iters - 1)
        punishment = punishment_at(t, it, iters)
        picks = sampler.sample(t.days_per_iter)
        gen = torch.Generator(device=ctx.dev).manual_seed(t.seed * 100003 + it)
        res = rollout(model, ctx.datasets, picks, ctx.trading, ctx.style, ctx.shape, ctx.costs, ctx.dev, gen)
        stats = ppo_update(model, opt, res, picks, ctx.datasets, ctx.style, t, ent_coef, ctx.dev, rng,
                           punishment=punishment)
        it += 1
        train_util = float(res.daily["utility"].mean())
        idle = idle_share(res.records, res.daily)
        if it % 10 == 0:
            log.info("iter %d/%d train utility %.4f trades/day %.2f idle %.0f%% punishment %.4f entropy %.3f "
                     "kl %.4f", it, iters, train_util, float(res.daily["n_trades"].mean()), 100 * idle, punishment,
                     stats["entropy"], stats["approx_kl"])
        if it % t.eval_every == 0 or it == iters:
            row = dict(iter=it, stage="ppo", lr=lr, train_utility=train_util, train_idle_share=idle,
                       punishment=punishment, elapsed_s=time.time() - t0, **stats)
```

- `train_utility` stays the real (unpunished) mean daily utility of the rollout.
- A row of `train_log.csv` describes the iteration just finished, so its `punishment` is the value used in that
  iteration. In a 2-iteration run with fade the rows read 0.05 and 0.0 (tested in §7).
- `idle_share` uses no random numbers, so it cannot change training.

---

## 5. Report, `compare` and `models list` (`evaluate.py`, `registry.py`) — N1

**`registry.py`** — a label from a model card, used by `compare` and `models list`:

```python
def do_nothing_label(card: dict) -> str:
    """How doing nothing was treated in training, from a model card: "free", or e.g. "punished 0.05%, fades"
    (DESIGN_do_nothing §5). Cards from before this setting existed do not mention it: those models learned free."""
    tr = card.get("training", {})
    if tr.get("do_nothing", "free") != "punished":
        return "free"
    return f"punished {tr['do_nothing_punishment']:g}%, {'fades' if tr['do_nothing_fade'] else 'stays'}"
```

`card_summary_row` (behind `tgpt models list`) gets the column `"do_nothing": do_nothing_label(card)` right after
`"management"`.

**`evaluate.py`:**
1. Import `resolve_train` from `.config` and `do_nothing_label` from `.registry`.
2. The report's header gets a third line, under the costs line:
   `f"Learning: {_learning_text(resolve_train(spec))}\n"`. `spec` is the model spec stored in the checkpoint, so the
   line describes how this model was trained; a checkpoint from before this addition resolves to `free`.
3. The text, after `_costs_text`:

   ```python
   def _learning_text(t) -> str:
       """How doing nothing was treated while the model learned (DESIGN_do_nothing §5)."""
       if t.do_nothing != "punished":
           return "doing nothing was free (no punishment for days without a trade)."
       how = "fading to zero halfway through learning" if t.do_nothing_fade else "for the whole of learning"
       return (f"a day with a chance to trade but no trade was punished by {t.do_nothing_punishment:g}% of capital, "
               f"{how}. The results below are real profit; the punishment is not counted.")
   ```

   So a report reads, for example: *"Learning: a day with a chance to trade but no trade was punished by 0.05%
   of capital, fading to zero halfway through learning. The results below are real profit; the punishment is not
   counted."*
4. `compare_models` gets a **"doing nothing"** column after "shape", filled with `do_nothing_label(card)`, in the
   evaluated rows and in the "not evaluated" rows (which keep their four empty cells). The header becomes
   `| model | management | shape | doing nothing | total % of K | 95% range per day | trades/week | worst drop % | textbook % |`.

---

## 6. Off by default changes nothing — the proof

The claim: with `do_nothing: free` (the default, or written explicitly), training produces exactly the same numbers
as the code before this addition.

**Why:** with `free`, `punishment_at` returns 0, `ppo_update` skips the punishment, and the only other new code
(`idle_share`, the two log columns and the card fields) uses no random numbers and feeds nothing back into training.

**Checked on the prototype** with a tiny run on `syn_small` (6 PPO iterations, 20 pre-training and 20 warm-start
steps), comparing the old code (the commit before N1) with the prototype. The fingerprints are sha256 prefixes of the
starting weights, the best weights and the training log (the columns that existed before, without `elapsed_s`):

| run | code | starting weights | best weights | training log |
|---|---|---|---|---|
| flexible + mixed | before N1 | `2fa61214fd3dc572` | `9b0e6efa87d03071` | `53e8a7b8a7e02f9c` |
| flexible + mixed | N1, default | `2fa61214fd3dc572` | `9b0e6efa87d03071` | `53e8a7b8a7e02f9c` |
| flexible + mixed | N1, `do_nothing: free` written out | `2fa61214fd3dc572` | `9b0e6efa87d03071` | `53e8a7b8a7e02f9c` |
| flexible + mixed | N1, punished 0.2, fades | `2fa61214fd3dc572` | `9b0e6efa87d03071` | `96aaa4a2ab7e7e6f` |
| flexible + mixed | N1, punished 0.2, stays | `2fa61214fd3dc572` | `9b0e6efa87d03071` | `3a42d315e041e023` |
| firm + bracket | before N1 | `2fa61214fd3dc572` | `dd44ac041f1d17d5` | `e20af3e1e9d52e5a` |
| firm + bracket | N1, default | `2fa61214fd3dc572` | `dd44ac041f1d17d5` | `e20af3e1e9d52e5a` |
| firm + bracket | N1, `do_nothing: free` written out | `2fa61214fd3dc572` | `dd44ac041f1d17d5` | `e20af3e1e9d52e5a` |
| firm + bracket | N1, punished 0.2, fades | `2fa61214fd3dc572` | `dd44ac041f1d17d5` | `e20af3e1e9d52e5a` |
| firm + bracket | N1, punished 0.2, stays | `2fa61214fd3dc572` | `dd44ac041f1d17d5` | `2ca485edbb9818df` |

- **Free is identical in every fingerprint.**
- **A punishment changes training as soon as an idle day meets a punishment above 0.**
  - In the punished flexible runs the best weights stayed the same only because the best checkpoint there was the
    warm start (iteration 0), before any punishment.
  - The firm + bracket run with the fading punishment stayed identical because its only idle days came after the
    halfway point of this 6-iteration run, when the punishment was already 0. Kept on (`stays`), the punishment
    changed it.
- The final N1 code was checked; an earlier prototype gave the same free fingerprints.

---

## 7. Tests — N1 (62 existing + 6 new = 68 fast tests)

### 7.1 New file `tests/test_tg_do_nothing.py` (exact contents)

```python
"""Addition 2: the learning toggle that can punish doing nothing (DESIGN_do_nothing §7)."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import write_yaml
from trading_gpt_v0.cli import main
from trading_gpt_v0.config import model_spec_from_dict, resolve_train
from trading_gpt_v0.constants import TGPTError
from trading_gpt_v0.evaluate import _learning_text
from trading_gpt_v0.ppo import decision_rewards, idle_days, idle_share, punish_idle_days, punishment_at
from trading_gpt_v0.registry import do_nothing_label

BASE = {"name": "m", "datasets": [{"name": "syn_small", "weight": 1.0}], "architecture": "tiny"}
PUNISHED = {"name": "pun", "datasets": [{"name": "syn_small", "weight": 1.0}], "architecture": "tiny",
            "shape": "flexible", "management": "bracket",
            "training": {"iters": 2, "pretrain_steps": 5, "bc_steps": 5, "bc_days": 4, "val_days": 2,
                         "days_per_iter": 4, "eval_every": 1, "do_nothing": "punished"}}


def train_spec(**training):
    return resolve_train(model_spec_from_dict(dict(BASE, training=training)))


def test_do_nothing_settings_defaults_and_validation():
    t = train_spec()
    assert (t.do_nothing, t.do_nothing_punishment, t.do_nothing_fade) == ("free", 0.05, True)
    t = train_spec(do_nothing="punished", do_nothing_punishment=1, do_nothing_fade=False)
    assert (t.do_nothing, t.do_nothing_punishment, t.do_nothing_fade) == ("punished", 1.0, False)
    assert isinstance(t.do_nothing_punishment, float)
    for bad, msg in ((dict(do_nothing="sometimes"), "do_nothing must be one of"),
                     (dict(do_nothing_punishment=0), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=-0.1), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=1.5), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment=True), "do_nothing_punishment must be"),
                     (dict(do_nothing_punishment="0.05"), "do_nothing_punishment must be"),
                     (dict(do_nothing_fade="yes"), "do_nothing_fade must be"),
                     (dict(do_nothing_level=0.1), "unknown keys")):
        with pytest.raises(TGPTError, match=msg):
            train_spec(**bad)


def test_punishment_schedule():
    free = train_spec(do_nothing_punishment=0.2)
    stay = train_spec(do_nothing="punished", do_nothing_punishment=0.2, do_nothing_fade=False)
    fade = train_spec(do_nothing="punished", do_nothing_punishment=0.2)
    assert [punishment_at(free, it, 300) for it in (0, 150, 299)] == [0.0, 0.0, 0.0]
    assert [punishment_at(stay, it, 300) for it in (0, 150, 299)] == [0.2, 0.2, 0.2]
    assert punishment_at(fade, 0, 300) == 0.2
    assert punishment_at(fade, 75, 300) == pytest.approx(0.2 * (1 - 75 / 149.5))
    assert [punishment_at(fade, it, 300) for it in (150, 200, 299)] == [0.0, 0.0, 0.0]  # the second half is free
    assert punishment_at(fade, 0, 1) == 0.2  # a one-iteration run (a short final model) gets full strength


def test_idle_days_get_the_punishment_on_their_last_decision():
    # day 0: two entry decisions, no trade -> idle; day 1: traded -> not idle; day 2: no chance -> not idle;
    # day 3: entry decisions listed out of bar order, no trade -> idle, and its last decision is the one at bar 10
    def rec(day, bar, kind):
        return dict(day=day, bar=bar, kind=kind)

    records = [rec(0, 3, 0), rec(0, 7, 0), rec(1, 5, 0), rec(1, 6, 1), rec(1, 8, 1), rec(3, 10, 0), rec(3, 2, 0)]
    daily = pd.DataFrame({"n_trades": [0, 1, 0, 0]})
    rewards = [np.zeros(12), np.array([0, 0, 0, 0, 0, 0, 0, 0.5, 0, -0.25, 0, 0]), np.zeros(12), np.zeros(12)]
    assert idle_days(records, daily) == [0, 3]
    assert idle_share(records, daily) == pytest.approx(2 / 3)
    assert idle_share([rec(1, 6, 1)], daily) == 0.0  # no entry decision at all: no chance, so not idle
    R, by_day = decision_rewards(records, rewards)
    np.testing.assert_allclose(R, [0, 0, 0, 0.5, -0.25, 0, 0])
    out = punish_idle_days(R, by_day, records, daily, 0.05)
    np.testing.assert_allclose(out, [0, -0.05, 0, 0.5, -0.25, -0.05, 0])  # day 0 at bar 7, day 3 at bar 10
    np.testing.assert_allclose(R, [0, 0, 0, 0.5, -0.25, 0, 0])  # the input is left unchanged


def test_report_and_list_labels():
    free, fade = train_spec(), train_spec(do_nothing="punished")
    stay = train_spec(do_nothing="punished", do_nothing_punishment=0.1, do_nothing_fade=False)
    assert _learning_text(free) == "doing nothing was free (no punishment for days without a trade)."
    assert _learning_text(fade) == ("a day with a chance to trade but no trade was punished by 0.05% of capital, "
                                    "fading to zero halfway through learning. The results below are real profit; the "
                                    "punishment is not counted.")
    assert "punished by 0.1% of capital, for the whole of learning." in _learning_text(stay)
    assert do_nothing_label({"training": {}}) == "free"  # a card from before this setting existed
    assert do_nothing_label({"training": {"do_nothing": "punished", "do_nothing_punishment": 0.05,
                                          "do_nothing_fade": True}}) == "punished 0.05%, fades"
    assert do_nothing_label({"training": {"do_nothing": "punished", "do_nothing_punishment": 0.1,
                                          "do_nothing_fade": False}}) == "punished 0.1%, stays"


def test_new_model_flag(workdir):
    main(["new-model", "--name", "pun", "--datasets", "syn_small:1", "--preset", "tiny", "--do-nothing", "punished"])
    assert yaml.safe_load((workdir / "configs/models/pun.yaml").read_text())["training"] == {"do_nothing": "punished"}
    main(["new-model", "--name", "fre", "--datasets", "syn_small:1", "--preset", "tiny"])
    assert "training" not in yaml.safe_load((workdir / "configs/models/fre.yaml").read_text())


def test_training_with_punishment(workdir):
    write_yaml(workdir / "configs/models/pun.yaml", PUNISHED)
    main(["data", "import", "--dataset", "syn_small"])
    main(["data", "build", "--dataset", "syn_small"])
    main(["train", "--model", "pun"])
    card = json.loads((workdir / "models/pun/model_card.json").read_text())
    tr = card["training"]
    assert (tr["do_nothing"], tr["do_nothing_punishment"], tr["do_nothing_fade"]) == ("punished", 0.05, True)
    ppo = pd.read_csv(workdir / "models/pun/train_log.csv").query("stage == 'ppo'")
    assert ppo["punishment"].tolist() == [0.05, 0.0]  # full strength in the first iteration, 0 in the last
    assert ppo["train_idle_share"].between(0, 1).all()
```

What each test pins down:
- `test_do_nothing_settings_defaults_and_validation`: the defaults, the conversion of an integer level to float, and
  every rejected value, each with its message.
- `test_punishment_schedule`: free is 0, stay is constant, fade is full at the first iteration, a straight line down
  to 0 at the halfway point and 0 for the whole second half, and a one-iteration run gets full strength.
- `test_idle_days_get_the_punishment_on_their_last_decision`: idle detection (a day with a trade, a day without any
  chance and rows out of bar order), the idle share, and the exact rewards after the punishment; the input array is
  not changed.
- `test_report_and_list_labels`: the exact report sentences and the `compare`/`models list` labels, including a card
  from before this addition.
- `test_new_model_flag`: `--do-nothing punished` writes `training: {do_nothing: punished}`, and the default writes
  no `training` key.
- `test_training_with_punishment`: a real 2-iteration training with the punishment: the card records the settings,
  and the log's `punishment` column reads 0.05 then 0.0.

### 7.2 Slow test and smoke config
- `configs/models/syn_flex_bracket.yaml` (a 5-iteration smoke model) gets `do_nothing: punished` in its `training`
  dict, so the slow suite runs train → evaluate → replay → signal → compare once with the punishment on:
  `training: {iters: 5, pretrain_steps: 5, bc_steps: 5, bc_days: 10, val_days: 20, do_nothing: punished}`.
- `tests/test_tg_end_to_end.py::test_smoke_all_styles` gets, after its `compare` call:

  ```python
      if model == "syn_flex_bracket":  # this smoke model learned with doing nothing punished
          assert "no trade was punished by 0.05% of capital, fading" in (out / "report.md").read_text()
          assert "| punished 0.05%, fades |" in (built / "runs/compare_test.md").read_text()
  ```

- The planted-edge and no-edge slow tests are unchanged and train `free`, so their numbers are unchanged (§6, §10).

---

## 8. Docs — N2 (exact text in `do_nothing_N2.patch`)

- **`trading_gpt_v0/README.md`:** "The two switches you choose per model" becomes "The three switches…", with a third
  block, **Doing nothing while learning**. It explains `free`/`punished`, the level and the fade in plain words,
  with the YAML line and the `new-model` flag. "Reading the report" and "Your own markets and models" mention it.
- **`trading_gpt_v0/docs/DESIGN.md`:**
  - §0 Status gets an "Addition 2" bullet pointing here.
  - §5.4 lists the three new training defaults.
  - §12.4 gets a reward step for the punishment and the two new log columns.
  - §12.5 lists the new card fields.
  - §13.4 lists the "Learning:" sentence.
  - §15.1 adds the `new-model` flag and the new `compare`/`models list` column.
- **`trading_gpt_v0/docs/HANDOFF.md`:**
  - the reading order and §1 (Addition 2 implemented; both requested additions done; 68 fast tests; the slow run)
  - §3 (session 3 in the history), §5 (the slow-suite timing), §6 (a training bullet), §7 (the code map), §8 (a
    pointer to §9 here)
  - §9 (the invariant below), §10 (a limitation: tried on synthetic data only)
  - §11 (the next step is to ask the user what is next) and §12 (the test count and the YAML line)
- **`trading_gpt_v0/CLAUDE.md`:** one rule. The do-nothing punishment is a learning signal only; never let it into
  the validation score, reports or signals.
- **Repo-root `CLAUDE.md`:** the "Current focus" line says both additions are implemented.
- **This document:** the status line becomes "implemented as milestones N1–N2".

---

## 9. What the punishment did on practice data

**In one paragraph:** on the practice data, luck mattered far more than the punishment. The slight punishment
(0.05, fading) changed little: it neither made learning reliably better nor reliably worse, and it did not stop the
model from nearly giving up in some runs. Stronger punishments (0.2 and 0.5) made the planted-edge model trade more
but worse. With costs on and no real edge, every punished version traded more than the free model and mostly lost
a little more. That is why `free` stays the default, why the default level is the slight 0.05, and why the fade ends
halfway. The toggle is there to try when a model on real data visibly gives up; `tgpt compare` then shows whether it
helped.

### 9.1 How the runs were made
- The prototype code of N1. Every run trains a `tiny`, `firm`, `bracket` model, like the slow suite's
  `syn_firm_bracket`, and is graded with `tgpt evaluate --split test` (348 test series-days).
  - On `synthetic_fx` (a planted edge): 300 PPO iterations.
  - On `synthetic_noedge` (pure noise): 150 PPO iterations, like `syn_noedge_bracket`.
- The level is `do_nothing_punishment` in % of K per idle day. "Fades" is the final schedule (zero from the halfway
  point). "Stays" is `do_nothing_fade: false`.
- Costs, where on: `costs: {spread_pips: 0.5, commission_per_lot: 2.5}`, about a 1-pip round trip.
- The random start is `training: {seed: s}`, one run per setting and seed.
- **Each run used one CPU thread**, so that four could run at once.
  - The number of threads changes the order of PyTorch's arithmetic, and with it every training result.
  - So the free seed-0 run here (+27.5%) is not the slow suite's 4-thread run (+103.9%), although the settings are
    the same. Compare runs only within this section.
- The columns:
  - **idle days while learning:** the average of `train_idle_share` over the run, logged every 10 iterations.
  - **lowest validation trades/day:** the low point of `val_trades_per_day` during training. Near 0 means the model
    nearly gave up on trading at that point.
  - **best iteration** 0 means PPO never beat the warm start on validation, so the kept model is the warm start.
    Runs with the same seed share their warm start, which is why some rows are identical.

### 9.2 Planted edge, costs off (`synthetic_fx`)

The textbook rules made +33.9% on these days.

| setting | seed | test result (% of K) | 95% range per day | trades per week | best iteration | idle days while learning | lowest validation trades/day |
|---|---|---|---|---|---|---|---|
| free | 0 | +27.5 | +0.001 to +0.151 | 3.6 | 50 | 7% | 0.71 |
| free | 1 | +71.9 | +0.058 to +0.323 | 14.4 | 250 | 15% | 0.03 |
| free | 2 | +42.7 | +0.003 to +0.226 | 3.4 | 0 | 20% | 0.53 |
| punished 0.05, fades | 0 | +32.0 | −0.014 to +0.194 | 3.7 | 50 | 14% | 0.06 |
| punished 0.05, fades | 1 | +51.0 | +0.058 to +0.227 | 7.6 | 75 | 20% | 0.61 |
| punished 0.05, fades | 2 | +42.7 | +0.003 to +0.226 | 3.4 | 0 | 27% | 0.00 |
| punished 0.2, fades | 0 | +15.5 | −0.089 to +0.178 | 4.8 | 0 | 7% | 1.64 |
| punished 0.5, fades | 0 | −19.4 | −0.179 to +0.033 | 4.2 | 25 | 18% | 0.69 |
| punished 0.05, stays | 0 | +15.5 | −0.089 to +0.178 | 4.8 | 0 | 10% | 0.94 |

- **Luck is the biggest factor.** Free ranged from +27.5% to +71.9% across three random starts, and the slow suite's
  run with the same settings made +103.9%.
- **The slight punishment changed little.** It made +32.0%, +51.0% and +42.7%, against +27.5%, +71.9% and +42.7%
  free.
  - It did not reduce the idle days while learning (14–27% against 7–20%).
  - It did not prevent near give-ups: the lowest validation trades per day fell to 0.06 and 0.00 in two of its three
    runs. Free seed 1 fell to 0.03 and recovered by itself.
- **Stronger punishments hurt.**
  - At 0.2, the model traded 1.6–2.9 times a day on validation during the punished phase, and lost there. PPO never
    beat the warm start.
  - At 0.5 the kept model lost 19.4%. Validation kept iteration 25, trained under heavy punishment, because its
    validation score happened to be a hair above the warm start's (0.032 against 0.027).
- **The punishment that stays** never beat the warm start either.

### 9.3 Costs on

**Pure noise (`synthetic_noedge`):** no strategy can win here, so the right answer is to stand aside. The textbook
rules lost 56.1%.

| setting | seed | test result (% of K) | 95% range per day | trades per week | best iteration | idle days while learning | lowest validation trades/day |
|---|---|---|---|---|---|---|---|
| free | 0 | −1.2 | −0.009 to +0.001 | 0.1 | 75 | 76% | 0.00 |
| punished 0.05, fades | 0 | −2.1 | −0.038 to +0.028 | 4.9 | 125 | 31% | 0.59 |
| punished 0.5, fades | 0 | +13.6 | −0.010 to +0.101 | 2.6 | 75 | 28% | 0.56 |
| punished 0.05, stays | 0 | −4.7 | −0.027 to −0.000 | 1.5 | 125 | 64% | 0.00 |
| punished 0.05, fades to 0 only at the end (first version) | 0 | −15.4 | −0.073 to −0.004 | 5.7 | 150 | 19% | 1.19 |

- **Free did the right thing.** It learned to stand aside: 0.1 trades a week, −1.2%.
- **Every punished version traded more**, and three of the four lost more than free.
- **The 0.5 run's +13.6% on pure noise is luck.** Its 95% range includes zero.

**Planted edge (`synthetic_fx`):** the textbook rules made +13.9%.

| setting | seed | test result (% of K) | 95% range per day | trades per week | best iteration | idle days while learning | lowest validation trades/day |
|---|---|---|---|---|---|---|---|
| free | 0 | +7.4 | −0.010 to +0.053 | 5.4 | 125 | 15% | 0.01 |
| punished 0.05, fades | 0 | +1.6 | −0.007 to +0.012 | 0.4 | 125 | 75% | 0.00 |

- With costs on, both runs nearly gave up during learning: the lowest validation trades per day were 0.01 and 0.00.
  - The free run recovered.
  - The punished run traded less and less as the punishment faded, and stopped completely once it was gone. It was
    idle on every training day from iteration 200 on.

### 9.4 Why the fade ends halfway
The first version faded to 0 only at the last iteration. Its runs are in the noise table above and below.

| first version (fades to 0 at the end), planted edge, costs off | seed | test result (% of K) | 95% range per day | trades per week | best iteration |
|---|---|---|---|---|---|
| punished 0.05 | 0 | +43.6 | −0.047 to +0.257 | 15.0 | 275 |
| punished 0.2 | 0 | +67.9 | +0.101 to +0.270 | 17.5 | 275 |

- **Where trading pays (the planted edge),** a nudge that lasts to the end did well in these two runs. The
  difference from the halfway fade is within the luck seen in §9.2.
- **Where trading does not pay (costly noise),** it left the model trading heavily at the end: −15.4%, against −2.1%
  for the halfway fade and −1.2% free. That follows from the mechanism: trades taken only to avoid the punishment
  need unpunished training time to be unlearned.
- Whether a real market has an edge after costs is unknown in advance, and often there is none. So the design
  takes the cautious choice, which matches the user's cautious-growth goal: the fade ends halfway.

### 9.5 What this means for the user
- **The default level, 0.05% per idle day:**
  - It is slight, as asked.
  - The stronger levels did worse.
  - On this data no level made learning more reliable, so the level is a starting point, not a tuned value.
- **When to use `punished`:**
  - Keep `free` unless a model on real data visibly gives up: `train_idle_share` near 1 early in the training log,
    with validation near 0.
  - Then train a punished copy and compare the two with `tgpt compare`.
  - Use `do_nothing_fade: false` only knowingly.
- **What would probably help more against bad luck in learning** (not part of this addition): train the same model
  from several random starts and keep the one with the best validation score. The three free runs here already
  ranged from +27.5% to +71.9%.

---

## 10. Milestones and verification

**Milestones** (details in §A.3):
1. **N1:** code, tests and the smoke config. 62 → 68 fast tests.
2. **N2:** docs. Still 68 fast tests; then the slow suite.

**Verification done on the prototype before this document was committed:**
- N1 alone: `68 passed, 5 deselected`.
- The bit-for-bit check in §6.
- The practice-data runs in §9.
- The full slow suite on the N1 prototype: 5 passed in 1901 s (32 minutes).
  - Planted edge (`syn_firm_bracket`, `free`): best iteration 300, best validation utility 0.3704721571725101
    (textbook 0.0071). On the test days +103.9% of K, 95% range per day +0.151% to +0.426%, 358 trades. Identical to
    the run before this addition.
  - No edge (`syn_noedge_bracket`, `free`): best iteration 150, best validation utility −0.0496 ("did not beat doing
    nothing on validation"). On the test days −11.5% of K, 95% range per day −0.063% to −0.011%, 172 trades.
    Identical to the run before this addition.
  - Smoke: `syn_flex_bracket` trained with the punishment; its report and the `compare` table carry the new text.
- N1 → N2 applied in order with `git apply --check` / `git apply` on a copy of the repository as committed with
  this document; `68 passed, 5 deselected` afterwards.
