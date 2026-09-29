import dataclasses

import numpy as np
import pytest

from marketgpt.sources.synthetic import generate_series
from marketgpt.tokenizer import Tokenizer, TokenizerSpec

TOK = Tokenizer()
S = TOK.spec


def test_edges_and_mirror():
    a = TOK.ret_edges
    assert len(a) == S.K - 1
    assert np.all(np.diff(a) > 0) and a[0] > 0 and a[-1] < S.z_clip
    z = np.random.default_rng(1).standard_normal(1000) * 2
    z = z[np.abs(z) >= S.zero_z]
    assert np.all(TOK.ret_token(z) + TOK.ret_token(-z) == 2 * S.K)
    assert np.all(np.diff(TOK.vol_edges) > 0)


def test_equal_probability_bins():
    rng = np.random.default_rng(0)
    z = rng.standard_t(5, size=1_000_000) * np.sqrt(3 / 5)
    tok = TOK.ret_token(np.clip(z, -S.z_clip, S.z_clip))
    counts = np.bincount(tok, minlength=S.n_ret)
    nonzero = np.delete(counts, S.K) / len(z)
    expected = 1 / (2 * S.K)
    assert np.all(np.abs(nonzero - expected) < 0.1 * expected)


def test_decode_roundtrip_every_token():
    rng = np.random.default_rng(2)
    for t in range(S.n_ret):
        uu = rng.random(1000)
        z = TOK.decode_ret(np.full(1000, t), uu)
        if t == S.K:
            assert np.all(z == 0.0)
        else:
            assert np.all(TOK.ret_token(z) == t)
            assert np.all(np.abs(z) >= S.zero_z) and np.all(np.abs(z) < S.z_clip)
    for t in range(S.Q):
        u = TOK.decode_vol(np.full(1000, t), rng.random(1000))
        assert np.all(TOK.vol_token(u) == t)
        assert np.all(np.abs(u) < S.u_clip)


def test_hand_computed_example():
    spec = dataclasses.replace(S, warmup=2, min_nonzero_warmup=1, vol_lambda=0.5)
    tok = Tokenizer(spec)
    prices = np.array([100, 101, 99, 99, 102, 100], dtype=float)
    vols = np.array([10, 20, 20, np.nan, 40, 10], dtype=float)
    enc = tok.encode_series(np.arange(6), prices, vols, has_volume=True)
    lm = spec.volume_lambda
    # warm-up: bars 1, 2 (bar 2 completes it and is not emitted)
    r1, r2 = np.log(101 / 100), np.log(99 / 101)
    m = np.log(10)
    m = m + (1 - lm) * (np.log(20) - m)
    m = m + (1 - lm) * (np.log(20) - m)
    sigma = np.sqrt((r1**2 + r2**2) / 2)
    assert enc.bar_index.tolist() == [3, 4, 5]
    # bar 3: zero return -> ZERO, sigma unchanged; NaN volume -> NA, m unchanged
    assert enc.ret_tok[0] == spec.K and enc.vol_tok[0] == spec.Q
    assert enc.sigma[0] == pytest.approx(sigma, rel=1e-12)
    assert enc.m[0] == pytest.approx(m, rel=1e-12)
    # bar 4
    z4 = np.log(102 / 99) / sigma
    u4 = np.log(40) - m
    sigma = sigma * np.sqrt(0.5 + 0.5 * z4**2)
    m = m + (1 - lm) * u4
    assert enc.z[1] == pytest.approx(z4, rel=1e-12)
    assert enc.ret_tok[1] == tok.ret_token(z4)[0]
    assert enc.vol_tok[1] == tok.vol_token(u4)[0]
    assert enc.sigma[1] == pytest.approx(sigma, rel=1e-12)
    # bar 5
    z5 = np.log(100 / 102) / sigma
    u5 = np.log(10) - m
    sigma = sigma * np.sqrt(0.5 + 0.5 * z5**2)
    m = m + (1 - lm) * u5
    assert enc.z[2] == pytest.approx(z5, rel=1e-12)
    assert enc.u[2] == pytest.approx(u5, rel=1e-12)
    assert enc.sigma[2] == pytest.approx(sigma, rel=1e-12)
    assert enc.m[2] == pytest.approx(m, rel=1e-12)


def test_causality_prefix():
    df = generate_series(0, 500, 0, "2015-01-01")
    full = TOK.encode_series(None, df["close"], df["volume"])
    part = TOK.encode_series(None, df["close"][:300], df["volume"][:300])
    n = len(part)
    assert n > 0
    for f in ("bar_index", "ret_tok", "vol_tok", "sigma", "m", "z"):
        np.testing.assert_array_equal(getattr(full, f)[:n], getattr(part, f))


def test_clipping_huge_move():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, 200)
    r[150] = 50 * 0.01 * 10  # far beyond 8 sigma
    prices = 100 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    enc = TOK.encode_series(None, prices, None)
    k = int(np.where(enc.bar_index == 151)[0][0])
    assert enc.z[k] == S.z_clip
    assert enc.ret_tok[k] == 2 * S.K
    expected = enc.sigma[k - 1] * np.sqrt(S.vol_lambda + (1 - S.vol_lambda) * S.z_clip**2)
    assert enc.sigma[k] == pytest.approx(expected, rel=1e-12)


def test_flat_start_delays_tokens():
    rng = np.random.default_rng(4)
    r = np.concatenate([np.zeros(100), rng.normal(0, 0.01, 100)])
    prices = 100 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    enc = TOK.encode_series(None, prices, None)
    # bars 1..100 have zero returns; the 10th nonzero return is at bar 110, emission starts at 111
    assert enc.bar_index[0] == 111


def test_no_volume_all_na():
    df = generate_series(0, 300, 0, "2015-01-01")
    enc = TOK.encode_series(None, df["close"], df["volume"], has_volume=False)
    assert np.all(enc.vol_tok == S.Q) and np.all(np.isnan(enc.m))
