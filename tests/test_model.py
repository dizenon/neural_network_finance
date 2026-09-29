import dataclasses

import pytest
import torch

from marketgpt.config import PRESETS, ModelArch
from marketgpt.constants import IGNORE
from marketgpt.model import MarketGPT, compute_loss, expected_param_count

TINY = ModelArch(**PRESETS["tiny"])
EXACT = {"tiny": 135_249, "small": 877_585, "base": 14_631_697, "large": 86_488_465}


def rand_inputs(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 129, (B, T), generator=g), torch.randint(0, 17, (B, T), generator=g),
            torch.randint(0, 8, (B,), generator=g), torch.randint(0, 8, (B,), generator=g))


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return MarketGPT(TINY).eval()


def test_shapes():
    m = tiny_model()
    r, v, iv, ac = rand_inputs(3, 20)
    logits, h, past = m(r, v, iv, ac)
    assert logits.shape == (3, 20, 129) and h.shape == (3, 20, 64) and past is None
    assert m.volume_logits(h, r).shape == (3, 20, 16)


@pytest.mark.parametrize("name", list(PRESETS))
def test_param_counts(name):
    arch = ModelArch(**PRESETS[name])
    assert expected_param_count(arch) == EXACT[name]
    if name in ("tiny", "small"):
        assert MarketGPT(arch).n_params() == EXACT[name]


def test_causality():
    m = tiny_model()
    r, v, iv, ac = rand_inputs(2, 30)
    base, _, _ = m(r, v, iv, ac)
    r2 = r.clone()
    r2[:, 17] = (r2[:, 17] + 5) % 129
    out, _, _ = m(r2, v, iv, ac)
    assert torch.allclose(base[:, :17], out[:, :17], atol=1e-6)
    assert not torch.allclose(base[:, 17:], out[:, 17:], atol=1e-6)


def test_kv_cache_matches_full_forward():
    m = tiny_model()
    r, v, iv, ac = rand_inputs(2, 40)
    with torch.no_grad():
        full, _, _ = m(r, v, iv, ac)
        logits, _, past = m(r[:, :30], v[:, :30], iv, ac, use_cache=True)
        steps = [logits]
        for t in range(30, 40):
            lg, _, past = m(r[:, t:t + 1], v[:, t:t + 1], iv, ac, past=past, use_cache=True, pos_offset=t)
            steps.append(lg)
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-4)


def test_right_padding_invariance():
    m = tiny_model()
    r, v, iv, ac = rand_inputs(1, 40)
    short, _, _ = m(r[:, :30], v[:, :30], iv, ac)
    padded, _, _ = m(r, v, iv, ac)
    assert torch.allclose(short, padded[:, :30], atol=1e-5)


def test_all_na_volume_loss_is_zero():
    m = tiny_model()
    r, v, iv, ac = rand_inputs(2, 16)
    batch = {"ret_in": r, "vol_in": v, "interval_id": iv, "asset_id": ac,
             "ret_tgt": r, "vol_tgt": torch.full_like(r, IGNORE)}
    loss, ce_r, ce_v = compute_loss(m, batch)
    assert ce_v.item() == 0.0 and torch.isfinite(loss)


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = MarketGPT(dataclasses.replace(TINY, dropout=0.0)).train()
    r, v, iv, ac = rand_inputs(4, 65, seed=1)
    batch = {"ret_in": r[:, :64], "vol_in": v[:, :64], "interval_id": iv, "asset_id": ac,
             "ret_tgt": r[:, 1:], "vol_tgt": v[:, 1:].clamp(max=15)}
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss, _, _ = compute_loss(m, batch)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first
