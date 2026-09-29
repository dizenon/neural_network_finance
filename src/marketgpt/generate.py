"""Autoregressive sampling of future price paths with a KV cache (§11)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import MarketGPTError
from .model import MarketGPT
from .tokenizer import Tokenizer


@dataclass
class Paths:
    prices: np.ndarray  # [B0, N, H]
    volumes: np.ndarray  # [B0, N, H], NaN where no volume
    ret_tok: np.ndarray  # [B0, N, H]
    vol_tok: np.ndarray  # [B0, N, H]


def _stack_states(contexts: list[dict], N: int):
    rep = lambda key, dt: np.repeat(np.array([c[key] for c in contexts], dtype=dt), N)  # noqa: E731
    return (rep("price", np.float64), rep("sigma", np.float64), rep("m", np.float64),
            rep("vol_active", bool))


def _finish(B0, N, H, rows) -> Paths:
    prices, volumes, rts, vts = (np.stack(x, axis=1).reshape(B0, N, H) for x in rows)
    return Paths(prices, volumes, rts, vts)


@torch.no_grad()
def sample_paths(model: MarketGPT, tok: Tokenizer, contexts: list[dict], horizon: int, n_paths: int,
                 temperature: float = 1.0, seed: int = 0, device: str = "cpu") -> Paths:
    """contexts: dicts with keys ret, vol, interval_id, asset_id, price, sigma, m, vol_active.

    All contexts must have the same length T0, and T0 + horizon <= context_len.
    """
    if temperature <= 0:
        raise MarketGPTError("temperature must be > 0")
    T0 = len(contexts[0]["ret"])
    if any(len(c["ret"]) != T0 for c in contexts):
        raise MarketGPTError("contexts in one batch must have equal length")
    if T0 + horizon > model.arch.context_len:
        raise MarketGPTError(f"context ({T0}) + horizon ({horizon}) exceeds context_len "
                             f"{model.arch.context_len}")
    model.eval()
    B0, N, H = len(contexts), n_paths, horizon
    NA = tok.spec.Q
    gen = torch.Generator("cpu").manual_seed(seed)
    nrng = np.random.default_rng(seed)

    ret = torch.tensor(np.stack([c["ret"] for c in contexts]), dtype=torch.long, device=device)
    vol = torch.tensor(np.stack([c["vol"] for c in contexts]), dtype=torch.long, device=device)
    iv = torch.tensor([c["interval_id"] for c in contexts], dtype=torch.long, device=device)
    ac = torch.tensor([c["asset_id"] for c in contexts], dtype=torch.long, device=device)
    logits, h, past = model(ret, vol, iv, ac, use_cache=True, pos_offset=0)
    past = [(k.repeat_interleave(N, 0), v.repeat_interleave(N, 0)) for k, v in past]
    last_logits = logits[:, -1:].repeat_interleave(N, 0)
    h_last = h[:, -1:].repeat_interleave(N, 0)
    iv, ac = iv.repeat_interleave(N), ac.repeat_interleave(N)
    price, sigma, m, vol_active = _stack_states(contexts, N)
    active_t = torch.from_numpy(vol_active)
    rows_n = B0 * N

    out_p, out_v, out_r, out_vt = [], [], [], []
    for step in range(H):
        p = torch.softmax(last_logits[:, 0].float().cpu() / temperature, dim=-1)
        rt = torch.multinomial(p, 1, generator=gen)  # [rows, 1] on cpu
        vl = model.volume_logits(h_last, rt.to(device))
        pv = torch.softmax(vl[:, 0].float().cpu() / temperature, dim=-1)
        vt = torch.multinomial(pv, 1, generator=gen)
        vt[~active_t] = NA
        uu_r = nrng.random(rows_n)
        uu_v = nrng.random(rows_n)
        price, sigma, m, volume, vt_np, _, _ = tok.advance(
            price, sigma, m, vol_active, rt[:, 0].numpy(), vt[:, 0].numpy(), uu_r, uu_v)
        out_p.append(price)
        out_v.append(volume)
        out_r.append(rt[:, 0].numpy().copy())
        out_vt.append(vt_np)
        if step < H - 1:
            last_logits, h_last, past = model(rt.to(device), vt.to(device), iv, ac, past=past,
                                              use_cache=True, pos_offset=T0 + step)
    return _finish(B0, N, H, (out_p, out_v, out_r, out_vt))
