"""Static PNG charts (§12.6, §13). Colors follow the reference data-viz palette (light mode)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # blue, orange, aqua: fixed order
BAND = "#2a78d6"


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


def _fig(width=12, height=6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_training_curves(rows: list[dict], unigram_ce: float | None, path: Path) -> None:
    fig, ax = _fig(10, 5)
    if rows:
        steps = [r["step"] for r in rows]
        ax.plot(steps, [r["train_ce_ret"] for r in rows], color=SERIES[0], linewidth=2,
                label="training (return part)")
        ax.plot(steps, [r["val_ce_ret"] for r in rows], color=SERIES[1], linewidth=2,
                label="validation (return part)")
    if unigram_ce is not None:
        ax.axhline(unigram_ce, color=TEXT_2, linewidth=1.2, linestyle="--",
                   label="baseline: no-context guess")
    _style(ax, "Learning curve: lower is better", "training step", "cross-entropy (nats per bar)")
    ax.legend(frameon=False, labelcolor=TEXT)
    _save(fig, path)


def plot_fan(history: np.ndarray, paths: np.ndarray, path: Path, title: str,
             realized: np.ndarray | None = None, x_labels: list[str] | None = None) -> None:
    """history: last closes; paths: [N, H] simulated prices."""
    fig, ax = _fig()
    nh, H = len(history), paths.shape[1]
    xh = np.arange(-nh + 1, 1)
    xf = np.arange(0, H + 1)
    last = history[-1]
    full = np.concatenate([np.full((paths.shape[0], 1), last), paths], axis=1)
    q = np.quantile(full, [0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95], axis=0)
    ax.fill_between(xf, q[0], q[6], color=BAND, alpha=0.12, linewidth=0, label="90% range")
    ax.fill_between(xf, q[1], q[5], color=BAND, alpha=0.20, linewidth=0, label="80% range")
    ax.fill_between(xf, q[2], q[4], color=BAND, alpha=0.32, linewidth=0, label="50% range")
    ax.plot(xf, q[3], color=SERIES[0], linewidth=2, label="median forecast")
    ax.plot(xh, history, color=TEXT, linewidth=1.5, label="history")
    if realized is not None:
        ax.plot(xf, np.concatenate([[last], realized]), color=SERIES[1], linewidth=2,
                label="what actually happened")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    _style(ax, title, "bars from now", "price")
    if x_labels:
        ticks = [0, H // 2, H]
        ax.set_xticks(ticks, [x_labels[t] if t < len(x_labels) else str(t) for t in ticks])
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    _save(fig, path)


def plot_calibration(levels: list[float], coverage: dict[str, list[float]], path: Path,
                     title: str) -> None:
    fig, ax = _fig(7, 6)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle="--", label="perfect calibration")
    for i, (name, cov) in enumerate(coverage.items()):
        ax.plot(levels, cov, color=SERIES[i % 3], linewidth=2, marker="o", markersize=8, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, title, "promised range (e.g. 0.8 = 80% range)", "how often reality fell inside")
    ax.legend(frameon=False, labelcolor=TEXT)
    _save(fig, path)


def plot_pit(hists: dict[str, np.ndarray], path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, len(hists), figsize=(4 * len(hists), 4), dpi=100, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axes = np.atleast_1d(axes)
    for i, (ax, (name, h)) in enumerate(zip(axes, hists.items())):
        frac = h / max(1, h.sum())
        ax.bar(np.arange(len(h)) / len(h), frac, width=1 / len(h) - 0.01, align="edge",
               color=SERIES[i % 3])
        ax.axhline(1 / len(h), color=TEXT_2, linewidth=1, linestyle="--")
        _style(ax, name, "PIT value", "share of cases" if i == 0 else "")
    fig.suptitle(title + " (flat = well calibrated)", color=TEXT)
    _save(fig, path)
