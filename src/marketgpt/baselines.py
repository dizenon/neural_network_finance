"""Baselines producing the same path format as the model (§12.3)."""

from __future__ import annotations

import numpy as np

from .generate import Paths, _finish, _stack_states
from .tokenizer import Tokenizer


def unigram_rollout(tok: Tokenizer, contexts: list[dict], unigram: dict, horizon: int, n_paths: int,
                    seed: int) -> Paths:
    """A 'context-free LLM': tokens drawn i.i.d. from the training unigram, decoded exactly."""
    B0, N, H = len(contexts), n_paths, horizon
    rows = B0 * N
    nrng = np.random.default_rng(seed)
    ret_p = np.asarray(unigram["ret"], dtype=np.float64)
    vol_p = np.asarray(unigram["vol"], dtype=np.float64)
    ret_p, vol_p = ret_p / ret_p.sum(), vol_p / vol_p.sum()
    price, sigma, m, vol_active = _stack_states(contexts, N)
    out_p, out_v, out_r, out_vt = [], [], [], []
    for _ in range(H):
        rt = nrng.choice(len(ret_p), rows, p=ret_p)
        vt = nrng.choice(len(vol_p), rows, p=vol_p)
        uu_r = nrng.random(rows)
        uu_v = nrng.random(rows)
        vt = np.where(vol_active, vt, tok.spec.Q)
        price, sigma, m, volume, vt, _, _ = tok.advance(price, sigma, m, vol_active, rt, vt, uu_r, uu_v)
        out_p.append(price)
        out_v.append(volume)
        out_r.append(rt)
        out_vt.append(vt)
    return _finish(B0, N, H, (out_p, out_v, out_r, out_vt))


def gaussian_random_walk(contexts: list[dict], horizon: int, n_paths: int, seed: int) -> np.ndarray:
    """Prices [B0, N, H] from a driftless Gaussian walk with the origin's EWMA volatility."""
    nrng = np.random.default_rng(seed)
    out = np.empty((len(contexts), n_paths, horizon))
    for b, c in enumerate(contexts):
        steps = nrng.normal(0.0, c["sigma"], size=(n_paths, horizon))
        out[b] = c["price"] * np.exp(np.cumsum(steps, axis=1))
    return out
