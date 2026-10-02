"""Policy network: causal transformer encoder over the bars + factorised, masked action heads (design §10).

apply_rope, Attention and Block are adapted from marketgpt/model.py (without the KV cache).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ArchSpec
from .constants import A, ACTION_FIELDS, ASSET_CLASSES, N_FEATURES, N_LV, N_POS

MASK_KEYS = ["type", "entry", "size", "mode", "sl", "slfrac", "tp", "tpfrac", "mtype", "msl", "mslfrac", "mtp",
             "mtpfrac"]
NEG = -1e9


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]; cos/sin: [T, hd/2]. Rotates interleaved pairs."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, arch: ArchSpec):
        super().__init__()
        self.n_head, self.d = arch.n_head, arch.d_model
        self.hd = arch.d_model // arch.n_head
        self.dropout = arch.dropout
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
        self.proj = nn.Linear(self.d, self.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0,
                                           is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, self.d))


class Block(nn.Module):
    def __init__(self, arch: ArchSpec):
        super().__init__()
        self.ln1 = nn.LayerNorm(arch.d_model)
        self.attn = Attention(arch)
        self.ln2 = nn.LayerNorm(arch.d_model)
        self.mlp = nn.Sequential(nn.Linear(arch.d_model, arch.d_ff, bias=False), nn.GELU(),
                                 nn.Linear(arch.d_ff, arch.d_model, bias=False))
        self.drop = nn.Dropout(arch.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.ln1(x), cos, sin))
        return x + self.drop(self.mlp(self.ln2(x)))


class ZeroLinear(nn.Module):
    """y = x @ weight.T with the weight created as zeros: building it draws no random numbers, unlike nn.Linear,
    whose constructor always draws an initialisation (DESIGN_lot_commission §4)."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_out, n_in))

    def forward(self, x):
        return F.linear(x, self.weight)


class TradingPolicy(nn.Module):
    def __init__(self, arch: ArchSpec, n_sizes: int):
        super().__init__()
        self.arch, self.n_sizes = arch, n_sizes
        d, dh = arch.d_model, arch.d_head
        self.inp = nn.Linear(N_FEATURES, d)
        self.E_ac = nn.Embedding(len(ASSET_CLASSES), d)
        self.drop = nn.Dropout(arch.dropout)
        self.blocks = nn.ModuleList([Block(arch) for _ in range(arch.n_layer)])
        self.ln_f = nn.LayerNorm(d)
        # The trunk sees the position features except the last one, the cost input; that enters through its own
        # zero-start layer (cost_in, created last), so with costs off the model is exactly the pre-cost model, from
        # its initial weights on (DESIGN_lot_commission §4).
        self.trunk = nn.Sequential(nn.Linear(d + N_POS - 1 + N_LV, dh), nn.GELU(), nn.Linear(dh, dh), nn.GELU())
        self.type_head = nn.Linear(dh, 3)
        self.value_head = nn.Linear(dh, 1)
        self.entry = nn.ModuleList([nn.Linear(dh, 8) for _ in range(2)])
        self.size = nn.ModuleList([nn.Linear(dh, n_sizes) for _ in range(2)])
        self.mode = nn.ModuleList([nn.Linear(dh, 2) for _ in range(2)])
        self.sl = nn.ModuleList([nn.Linear(dh + 8, 9) for _ in range(2)])
        self.slfrac = nn.ModuleList([nn.Linear(dh, 2) for _ in range(2)])
        self.tp = nn.ModuleList([nn.Linear(dh + 8 + 9, 9) for _ in range(2)])
        self.tpfrac = nn.ModuleList([nn.Linear(dh, 3) for _ in range(2)])
        self.mtype = nn.Linear(dh, 6)
        self.msl = nn.Linear(dh, 8)
        self.mslfrac = nn.Linear(dh, 2)
        self.mtp = nn.Linear(dh + 8, 8)
        self.mtpfrac = nn.Linear(dh, 3)
        self.aux_head = nn.Linear(d, 3)
        self.cost_in = ZeroLinear(1, dh)
        hd = d // arch.n_head
        inv = 1.0 / (arch.rope_base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        freqs = torch.outer(torch.arange(arch.context_len, dtype=torch.float32), inv)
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

    # ------------------------------------------------------------------ encoder

    def encode(self, x: torch.Tensor, asset_id: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        assert T <= self.arch.context_len, "window longer than context_len"
        h = self.drop(self.inp(x) + self.E_ac(asset_id)[:, None, :])
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return self.ln_f(h)

    def aux(self, h: torch.Tensor) -> torch.Tensor:
        return self.aux_head(h)

    # ------------------------------------------------------------------ heads

    def run_heads(self, h, pos, lv, masks: dict, kinds, style: str, actions=None, greedy=False, gen=None):
        """Walk the heads in sampling order. With `actions` given, evaluate them (teacher forcing).

        Returns (actions [n,13] long, logp [n], entropy [n], value [n]).
        """
        n = h.shape[0]
        dev = h.device
        x = torch.cat([h, pos[:, :-1], lv], dim=-1)
        z = self.trunk[1:](self.trunk[0](x) + self.cost_in(pos[:, -1:]))
        value = self.value_head(z).squeeze(-1)
        out = torch.full((n, len(ACTION_FIELDS)), -1, dtype=torch.long, device=dev)
        logp = torch.zeros(n, device=dev)
        ent = torch.zeros(n, device=dev)
        rows = torch.arange(n, device=dev)

        def choose(field, logits, mask, active):
            nonlocal logp, ent
            mask = mask & active[:, None]
            safe = torch.where(active[:, None], logits.float().masked_fill(~mask, NEG), torch.zeros_like(logits))
            lps = F.log_softmax(safe, dim=-1)
            if actions is not None:
                a = actions[:, A[field]].clamp(min=0)
            elif greedy:
                a = lps.argmax(dim=-1)
            else:
                a = torch.multinomial(lps.exp(), 1, generator=gen).squeeze(-1)
            p = lps.exp()
            e = -(p * torch.where(mask, lps, torch.zeros_like(lps))).sum(-1)
            act_f = active.float()
            logp = logp + lps.gather(1, a[:, None]).squeeze(1) * act_f
            ent = ent + e * act_f
            out[:, A[field]] = torch.where(active, a, torch.full_like(a, -1))
            return a

        is_entry = kinds == 0
        is_mgmt = kinds == 1
        t = choose("type", self.type_head(z), masks["type"], is_entry)
        has_side = is_entry & (t > 0)
        side = (t - 1).clamp(min=0)

        def by_side(mods, inp):
            both = torch.stack([m(inp) for m in mods], dim=1)  # [n, 2, k]
            return both[rows, side]

        def side_mask(key):
            return masks[key][rows, side]

        e = choose("entry", by_side(self.entry, z), side_mask("entry"), has_side)
        choose("size", by_side(self.size, z), side_mask("size"), has_side)
        if style == "mixed":
            mode = choose("mode", by_side(self.mode, z), side_mask("mode"), has_side)
            need = has_side & (mode == 1)
        elif style == "bracket":
            need = has_side
        else:
            need = torch.zeros_like(has_side)
        e_oh = F.one_hot(e.clamp(0, 7), 8).float()
        sl_mask = masks["sl"][rows, side][rows, e.clamp(0, 7)]
        s = choose("sl", by_side(self.sl, torch.cat([z, e_oh], -1)), sl_mask, need)
        choose("slfrac", by_side(self.slfrac, z), side_mask("slfrac"), need)
        s_oh = F.one_hot(s.clamp(0, 8), 9).float()
        tp_mask = masks["tp"][rows, side][rows, e.clamp(0, 7)]
        choose("tp", by_side(self.tp, torch.cat([z, e_oh, s_oh], -1)), tp_mask, need)
        choose("tpfrac", by_side(self.tpfrac, z), side_mask("tpfrac"), need)

        mt = choose("mtype", self.mtype(z), masks["mtype"], is_mgmt)
        setl = is_mgmt & (mt == 4)
        ms = choose("msl", self.msl(z), masks["msl"], setl)
        choose("mslfrac", self.mslfrac(z), masks["mslfrac"], setl)
        ms_oh = F.one_hot(ms.clamp(0, 7), 8).float()
        choose("mtp", self.mtp(torch.cat([z, ms_oh], -1)), masks["mtp"], setl)
        choose("mtpfrac", self.mtpfrac(z), masks["mtpfrac"], setl)
        return out, logp, ent, value


def stack_masks(mask_list: list[dict]) -> dict:
    return {k: np.stack([m[k] for m in mask_list]) for k in MASK_KEYS}


def masks_to_torch(masks: dict, device) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in masks.items()}
