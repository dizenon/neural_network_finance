import numpy as np
import pytest
import torch
from scipy import stats

from marketgpt.baselines import gaussian_random_walk, unigram_rollout
from marketgpt.config import PRESETS, ModelArch
from marketgpt.generate import sample_paths
from marketgpt.model import MarketGPT
from marketgpt.sources.synthetic import generate_series
from marketgpt.tokenizer import Tokenizer

TOK = Tokenizer()
ARCH = ModelArch(**PRESETS["tiny"])
H = 30


def make_context(has_volume=True, n_bars=400):
    df = generate_series(3, n_bars, 0, "2015-01-01")
    close, volume = df["close"].to_numpy(), df["volume"].to_numpy()
    enc = TOK.encode_series(None, close, volume, has_volume)
    t0 = ARCH.context_len - H
    ctx = {"ret": enc.ret_tok[-t0:].astype(np.int64), "vol": enc.vol_tok[-t0:].astype(np.int64),
           "interval_id": 4, "asset_id": 7, "price": enc.close[-1], "sigma": enc.sigma[-1],
           "m": enc.m[-1], "vol_active": bool(has_volume and np.isfinite(enc.m[-1]))}
    return ctx, close, volume


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MarketGPT(ARCH).eval()


def test_shapes_positive_and_seeded(model):
    ctx, _, _ = make_context()
    a = sample_paths(model, TOK, [ctx, ctx], H, 8, seed=1)
    b = sample_paths(model, TOK, [ctx, ctx], H, 8, seed=1)
    c = sample_paths(model, TOK, [ctx, ctx], H, 8, seed=2)
    assert a.prices.shape == (2, 8, H) and a.ret_tok.shape == (2, 8, H)
    assert np.all(a.prices > 0)
    np.testing.assert_array_equal(a.prices, b.prices)
    assert not np.array_equal(a.prices, c.prices)


def test_roundtrip_reencoding(model):
    ctx, close, volume = make_context()
    paths = sample_paths(model, TOK, [ctx], H, 8, seed=5)
    n = len(close)
    for p in range(8):
        full_c = np.concatenate([close, paths.prices[0, p]])
        full_v = np.concatenate([volume, paths.volumes[0, p]])
        enc = TOK.encode_series(None, full_c, full_v, True)
        tail = enc.bar_index >= n
        assert tail.sum() == H
        np.testing.assert_array_equal(enc.ret_tok[tail], paths.ret_tok[0, p])
        np.testing.assert_array_equal(enc.vol_tok[tail], paths.vol_tok[0, p])


def test_roundtrip_states(model):
    ctx, close, volume = make_context()
    paths = sample_paths(model, TOK, [ctx], H, 1, seed=9)
    enc = TOK.encode_series(None, np.concatenate([close, paths.prices[0, 0]]),
                            np.concatenate([volume, paths.volumes[0, 0]]), True)
    # replay the generation-side states from the context state
    price, sigma, m = ctx["price"], ctx["sigma"], ctx["m"]
    tail = enc.bar_index >= len(close)
    z = enc.z[tail]
    u = enc.u[tail]
    for k in range(H):
        if paths.ret_tok[0, 0, k] != TOK.spec.K:
            sigma = max(sigma * np.sqrt(0.94 + 0.06 * z[k] ** 2), 1e-6)
        m = m + 0.05 * u[k]
        assert enc.sigma[tail][k] == pytest.approx(sigma, rel=1e-9)
        assert enc.m[tail][k] == pytest.approx(m, rel=1e-9)


def test_no_volume(model):
    ctx, _, _ = make_context(has_volume=False)
    paths = sample_paths(model, TOK, [ctx], H, 4, seed=0)
    assert np.all(paths.vol_tok == TOK.spec.Q)
    assert np.all(np.isnan(paths.volumes))


def test_unigram_rollout_matches_unigram():
    ctx, _, _ = make_context()
    rng = np.random.default_rng(0)
    ret_p = rng.dirichlet(np.ones(129))
    vol_p = rng.dirichlet(np.ones(16))
    paths = unigram_rollout(TOK, [ctx], {"ret": ret_p, "vol": vol_p}, 20, 1000, seed=3)
    counts = np.bincount(paths.ret_tok.ravel(), minlength=129)
    expected = ret_p * counts.sum()
    keep = expected > 5
    chi = ((counts[keep] - expected[keep]) ** 2 / expected[keep]).sum()
    assert stats.chi2.sf(chi, keep.sum() - 1) > 0.001


def test_gaussian_walk_shape():
    ctx, _, _ = make_context()
    out = gaussian_random_walk([ctx], 5, 100, seed=0)
    assert out.shape == (1, 100, 5) and np.all(out > 0)


def test_rejects_too_long_horizon(model):
    ctx, _, _ = make_context()
    from marketgpt.constants import MarketGPTError

    with pytest.raises(MarketGPTError):
        sample_paths(model, TOK, [ctx], H + 5, 2)
