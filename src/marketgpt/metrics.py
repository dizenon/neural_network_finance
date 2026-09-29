"""Forecast metrics on samples, vectorized over origins (§12.4). samples: [M, N], y: [M]."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS = mean|X - y| - (1/N^2) * sum_i (2i - N - 1) X_(i), X sorted ascending."""
    x = np.sort(np.asarray(samples, dtype=np.float64), axis=1)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[1]
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    w = 2 * np.arange(1, n + 1) - n - 1
    term2 = (x * w[None, :]).sum(axis=1) / n**2
    return term1 - term2


def interval_bounds(samples: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    lo = np.quantile(samples, (1 - level) / 2, axis=1)
    hi = np.quantile(samples, (1 + level) / 2, axis=1)
    return lo, hi


def coverage(samples: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    lo, hi = interval_bounds(samples, level)
    return (lo <= y) & (y <= hi)


def interval_width(samples: np.ndarray, level: float) -> np.ndarray:
    lo, hi = interval_bounds(samples, level)
    return hi - lo


def pit_values(samples: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    below = (samples < y[:, None]).sum(axis=1)
    equal = (samples == y[:, None]).sum(axis=1)
    return (below + rng.random(len(y)) * equal) / samples.shape[1]


def direction_hits(samples: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    med = np.median(samples, axis=1)
    ok = (med != 0) & (y != 0)
    k = int((np.sign(med[ok]) == np.sign(y[ok])).sum())
    return k, int(ok.sum())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def vol_rank_corr(samples: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 3:
        return float("nan")
    rho = stats.spearmanr(np.std(samples, axis=1), np.abs(y)).statistic
    return float(rho)
