"""MarketGPT: decoder-only transformer with RoPE, metadata embeddings and a KV cache (§9)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelArch
from .constants import ASSET_CLASSES, IGNORE, INTERVALS
from .tokenizer import TokenizerSpec


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]; cos/sin: [T, hd/2]. Rotates interleaved pairs."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, arch: ModelArch):
        super().__init__()
        self.n_head = arch.n_head
        self.d = arch.d_model
        self.hd = arch.d_model // arch.n_head
        self.dropout = arch.dropout
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
        self.proj = nn.Linear(self.d, self.d, bias=False)

    def forward(self, x, cos, sin, past=None, use_cache=False):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if past is not None:
            assert T == 1, "cached decoding feeds one token at a time"
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
            causal = False  # never is_causal=True when q_len != k_len
        else:
            causal = True
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=causal)
        y = y.transpose(1, 2).contiguous().view(B, T, self.d)
        return self.proj(y), ((k, v) if use_cache else None)


class Block(nn.Module):
    def __init__(self, arch: ModelArch):
        super().__init__()
        self.ln1 = nn.LayerNorm(arch.d_model)
        self.attn = Attention(arch)
        self.ln2 = nn.LayerNorm(arch.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(arch.d_model, arch.d_ff, bias=False),
            nn.GELU(),
            nn.Linear(arch.d_ff, arch.d_model, bias=False),
        )
        self.drop = nn.Dropout(arch.dropout)

    def forward(self, x, cos, sin, past=None, use_cache=False):
        a, kv = self.attn(self.ln1(x), cos, sin, past, use_cache)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, kv


class MarketGPT(nn.Module):
    def __init__(self, arch: ModelArch, tok: TokenizerSpec | None = None):
        super().__init__()
        tok = tok or TokenizerSpec()
        self.arch = arch
        self.tok = tok
        d = arch.d_model
        self.n_ret, self.n_vol_out = tok.n_ret, tok.Q
        self.E_r = nn.Embedding(tok.n_ret, d)
        self.E_v = nn.Embedding(tok.n_vol_in, d)
        self.E_iv = nn.Embedding(len(INTERVALS), d)
        self.E_ac = nn.Embedding(len(ASSET_CLASSES), d)
        self.E_c = nn.Embedding(tok.n_ret, d)
        self.drop = nn.Dropout(arch.dropout)
        self.blocks = nn.ModuleList([Block(arch) for _ in range(arch.n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.ret_head = nn.Linear(d, tok.n_ret, bias=True)
        self.vh1 = nn.Linear(2 * d, d, bias=True)
        self.vh2 = nn.Linear(d, tok.Q, bias=True)

        hd = d // arch.n_head
        inv_freq = 1.0 / (arch.rope_base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        freqs = torch.outer(torch.arange(arch.context_len, dtype=torch.float32), inv_freq)
        self.register_buffer("rope_cos", freqs.cos(), persistent=False)
        self.register_buffer("rope_sin", freqs.sin(), persistent=False)
        self._init_weights()

    def _init_weights(self):
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, 0.0, 0.02)
                if isinstance(mod, nn.Linear) and mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)
        std = 0.02 / math.sqrt(2 * self.arch.n_layer)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, 0.0, std)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, ret_in, vol_in, interval_id, asset_id, past=None, use_cache=False, pos_offset=0):
        B, T = ret_in.shape
        assert pos_offset + T <= self.arch.context_len, "sequence longer than context_len"
        x = (self.E_r(ret_in) + self.E_v(vol_in)
             + self.E_iv(interval_id)[:, None, :] + self.E_ac(asset_id)[:, None, :])
        x = self.drop(x)
        cos = self.rope_cos[pos_offset:pos_offset + T]
        sin = self.rope_sin[pos_offset:pos_offset + T]
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, past[i] if past is not None else None, use_cache)
            new_past.append(kv)
        h = self.ln_f(x)
        return self.ret_head(h), h, (new_past if use_cache else None)

    def volume_logits(self, h, ret_next):
        return self.vh2(F.gelu(self.vh1(torch.cat([h, self.E_c(ret_next)], dim=-1))))


def expected_param_count(arch: ModelArch, R: int = 129, Q: int = 16) -> int:
    d, dff, n = arch.d_model, arch.d_ff, arch.n_layer
    return (2 * R * d + 17 * d + 16 * d + n * (4 * d * d + 2 * d * dff + 4 * d) + 2 * d
            + (d * R + R) + (2 * d * d + d + 16 * d + 16))


def compute_loss(model: MarketGPT, batch: dict, reduction: str = "mean"):
    """Next-bar NLL. With reduction='none' returns per-position NLLs (0 where ignored) and masks."""
    logits_r, h, _ = model(batch["ret_in"], batch["vol_in"], batch["interval_id"], batch["asset_id"])
    ret_tgt, vol_tgt = batch["ret_tgt"], batch["vol_tgt"]
    logits_v = model.volume_logits(h, ret_tgt.clamp(min=0))
    if reduction == "none":
        nll_r = F.cross_entropy(logits_r.float().transpose(1, 2), ret_tgt, ignore_index=IGNORE,
                                reduction="none")
        nll_v = F.cross_entropy(logits_v.float().transpose(1, 2), vol_tgt, ignore_index=IGNORE,
                                reduction="none")
        return nll_r, nll_v, ret_tgt != IGNORE, vol_tgt != IGNORE
    ce_r = F.cross_entropy(logits_r.float().reshape(-1, logits_r.shape[-1]), ret_tgt.reshape(-1),
                           ignore_index=IGNORE)
    valid = vol_tgt != IGNORE
    if valid.any():
        ce_v = F.cross_entropy(logits_v.float()[valid], vol_tgt[valid])
    else:
        ce_v = logits_v.sum() * 0.0
    return ce_r + ce_v, ce_r, ce_v
