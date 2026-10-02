"""Static PNG charts (design §13.5). Palette and helpers adapted from marketgpt/plots.py (reference data-viz
palette, light mode; categorical slots in fixed order: blue, orange, aqua)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # model, textbook, random: fixed order, never cycled
NEG = "#e34948"   # diverging pole for losses (blue <-> red)
NEUTRAL = "#f0efec"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _fig(width=11, height=5.5, ncols=1):
    fig, ax = plt.subplots(1, ncols, figsize=(width, height), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _end_label(ax, x, y, text, color):
    if len(x):
        ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=9)
        ax.plot([x[-1]], [y[-1]], marker="o", markersize=8, color=color, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=5)


def plot_training_curves(rows: list[dict], textbook_util, path: Path) -> None:
    fig, ax = _fig(10, 5)
    ppo = [r for r in rows if r.get("stage") == "ppo"]
    for key, label, color in (("train_utility", "training days (exploring)", SERIES[0]),
                              ("val_utility", "validation days", SERIES[1])):
        pts = [(float(r["iter"]), float(r[key])) for r in ppo if r.get(key) not in ("", None)]
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, color=color, linewidth=2, label=label)
            _end_label(ax, x, y, label, color)
    ax.axhline(0, color=TEXT_2, linewidth=1, label="doing nothing")
    if textbook_util is not None:
        ax.axhline(textbook_util, color=TEXT_2, linewidth=1.2, linestyle="--", label="textbook Rule-Set A")
    _style(ax, "Learning curve: average daily reward (higher is better)", "PPO iteration",
           "cautious-growth reward per day (% of K)")
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    _save(fig, path)


def plot_equity(curves: dict, path: Path, title: str) -> None:
    """curves: label -> (dates, cumulative %K). Order of keys follows SERIES."""
    fig, ax = _fig()
    for (label, (x, y)), color in zip(curves.items(), SERIES):
        ax.plot(x, y, color=color, linewidth=2, label=label)
        _end_label(ax, list(x), list(y), label, color)
    ax.axhline(0, color=TEXT_2, linewidth=1, label="doing nothing")
    _style(ax, title, "", "cumulative profit (% of starting capital K)")
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    fig.autofmt_xdate()
    _save(fig, path)


def plot_r_hist(R: np.ndarray, path: Path) -> None:
    fig, ax = _fig(10, 5)
    if len(R):
        bins = np.linspace(min(-2.0, R.min()), max(3.0, R.max()), 31)
        ax.hist(R, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    _style(ax, "Result of each trade, in multiples of the risk taken (R)", "R (−1 = lost the planned risk)",
           "number of trades")
    _save(fig, path)


def plot_monthly(daily: pd.DataFrame, path: Path) -> None:
    fig, ax = _fig()
    if len(daily):
        m = daily.assign(month=pd.to_datetime(daily["date"]).dt.to_period("M")).groupby("month")["pnl_pct"].sum()
        x = np.arange(len(m))
        ax.bar(x, m.to_numpy(), color=[SERIES[0] if v >= 0 else NEG for v in m.to_numpy()], width=0.8,
               edgecolor=SURFACE, linewidth=2)
        step = max(1, len(m) // 12)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([str(p) for p in m.index[::step]], rotation=45, ha="right")
    ax.axhline(0, color=TEXT_2, linewidth=1)
    _style(ax, "Profit per month (blue = gain, red = loss)", "", "% of K")
    _save(fig, path)


def plot_realization(groups: dict, path: Path) -> None:
    """groups: title -> {item: share}. Small multiples of horizontal bars, one hue."""
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        groups = {"no trades": {"-": 0.0}}
    fig, axes = _fig(4 * len(groups), 4.5, ncols=len(groups))
    axes = np.atleast_1d(axes)
    for ax, (title, shares) in zip(axes, groups.items()):
        items = sorted(shares.items(), key=lambda kv: kv[1])
        y = np.arange(len(items))
        vals = [100 * v for _, v in items]
        ax.barh(y, vals, color=SERIES[0], height=0.7, edgecolor=SURFACE, linewidth=2)
        ax.set_yticks(y)
        ax.set_yticklabels([k for k, _ in items])
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:.0f}%", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        color=TEXT, fontsize=8)
        _style(ax, title, "% of trades", "")
    _save(fig, path)


def plot_pieces(trade_share: dict, all_share: dict, path: Path) -> None:
    names = list(trade_share)
    fig, ax = _fig(9, 4.5)
    y = np.arange(len(names))
    ax.barh(y + 0.2, [100 * trade_share[n] for n in names], height=0.38, color=SERIES[0], label="in its trades",
            edgecolor=SURFACE, linewidth=2)
    ax.barh(y - 0.2, [100 * all_share[n] for n in names], height=0.38, color=SERIES[1],
            label="across all moments it could trade", edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    _style(ax, "Which pieces of the shape the model kept", "% present", "")
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    _save(fig, path)


def plot_trade(day: dict, trade: dict, path: Path) -> None:
    """Candles of the trade's day with the swept extreme, FVG, MSS level, entry, stops/targets and exits."""
    O, H, L, C = day["O"], day["H"], day["L"], day["C"]
    n = len(C)
    lo_i = max(0, trade["decision_bar"] - 48)
    hi_i = min(n, trade["exit_bar"] + 12)
    fig, ax = _fig(12, 6)
    for t in range(lo_i, hi_i):
        up = C[t] >= O[t]
        ax.plot([t, t], [L[t], H[t]], color=TEXT_2, linewidth=0.8)
        ax.add_patch(plt.Rectangle((t - 0.35, min(O[t], C[t])), 0.7, max(abs(C[t] - O[t]), 1e-12),
                                   facecolor=SURFACE if up else TEXT_2, edgecolor=TEXT_2, linewidth=0.8))
    lv = day["levels"][trade["decision_bar"]]
    side = trade["side"]
    p = "up" if side == 1 else "dn"
    from .features import LI

    if np.isfinite(lv[LI[f"{p}_fvg_near"]]):
        a, b = lv[LI[f"{p}_fvg_near"]], lv[LI[f"{p}_fvg_far"]]
        ax.add_patch(plt.Rectangle((trade["decision_bar"] - 6, min(a, b)), 12, abs(a - b), facecolor="#86b6ef",
                                   alpha=0.4, edgecolor="none", label="fair value gap", zorder=0))
    if np.isfinite(lv[LI[f"{p}_sweep_ext"]]):
        ax.axhline(lv[LI[f"{p}_sweep_ext"]], color=TEXT_2, linewidth=1, linestyle=":", label="swept extreme")
    if np.isfinite(lv[LI[f"{p}_mss_lvl"]]):
        ax.axhline(lv[LI[f"{p}_mss_lvl"]], color=TEXT_2, linewidth=1, linestyle="--", label="structure-shift level")
    ax.plot([trade["fill_bar"], trade["exit_bar"]], [trade["fill"], trade["fill"]], color=SERIES[0], linewidth=2,
            label="entry")
    stop0 = trade["fill"] - side * trade["d0"]
    ax.plot([trade["fill_bar"], trade["exit_bar"]], [stop0, stop0], color=NEG, linewidth=2, label="initial stop")
    for e in trade["exits"]:
        ax.plot([e["bar"]], [e["price"]], marker="o", markersize=9, color=SERIES[1], markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=5)
        ax.annotate(f"{e['reason']} {100 * e['frac']:.0f}%", (e["bar"], e["price"]), xytext=(6, 6),
                    textcoords="offset points", color=TEXT, fontsize=8)
    ax.axvline(trade["decision_bar"], color=GRID, linewidth=1)
    title = (f"{trade['symbol']} {trade['date']}: {'LONG' if side == 1 else 'SHORT'} via {trade['entry_item']}, "
             f"result {trade['R']:+.2f} R")
    _style(ax, title, "5-minute bar of the day", "price")
    ax.legend(frameon=False, labelcolor=TEXT, loc="best", fontsize=8)
    _save(fig, path)
