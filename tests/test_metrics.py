import numpy as np
import pytest
from scipy import stats

from marketgpt.metrics import coverage, crps_samples, pit_values, wilson


def test_crps_matches_gaussian_closed_form():
    x = np.random.default_rng(0).standard_normal((1, 20000))
    y = 0.3
    closed = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
    assert crps_samples(x, np.array([y]))[0] == pytest.approx(closed, rel=0.01)


def test_crps_degenerate():
    x = np.full((1, 50), 2.0)
    assert crps_samples(x, np.array([0.5]))[0] == pytest.approx(1.5)


def test_coverage_on_grid():
    x = np.arange(100, dtype=float)[None, :].repeat(2, axis=0)
    cov = coverage(x, np.array([50.0, 95.0]), 0.8)
    assert cov.tolist() == [True, False]


def test_pit_extremes():
    x = np.arange(10, dtype=float)[None, :].repeat(2, axis=0)
    pit = pit_values(x, np.array([-1.0, 100.0]), np.random.default_rng(0))
    assert pit.tolist() == [0.0, 1.0]


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3) and hi == pytest.approx(0.596, abs=1e-3)
