import numpy as np
import torch

from trading_gpt_v0.config import PRESETS, ArchSpec
from trading_gpt_v0.constants import A, N_POS
from trading_gpt_v0.policy import MASK_KEYS, TradingPolicy, masks_to_torch

SHAPES = dict(type=(3,), entry=(2, 8), size=(2, 4), mode=(2, 2), sl=(2, 8, 9), slfrac=(2, 2), tp=(2, 8, 9),
              tpfrac=(2, 3), mtype=(6,), msl=(8,), mslfrac=(2,), mtp=(8,), mtpfrac=(3,))


def tiny():
    torch.manual_seed(0)
    return TradingPolicy(ArchSpec(**PRESETS["tiny"]), 4).eval()


def random_masks(n, rng):
    m = {}
    for k in MASK_KEYS:
        v = rng.random((n, *SHAPES[k])) < 0.6
        flat = v.reshape(n, -1, SHAPES[k][-1])
        flat[..., 0] |= ~flat.any(-1)  # at least one option per row
        m[k] = flat.reshape(n, *SHAPES[k])
    return m


def test_sampled_actions_respect_masks():
    pol = tiny()
    rng = np.random.default_rng(0)
    n = 2000
    m = random_masks(n, rng)
    kinds = torch.from_numpy(rng.integers(0, 2, n))
    h = torch.randn(n, 64)
    pos, lv = torch.randn(n, N_POS), torch.randn(n, 36)
    for style in ("bar", "bracket", "mixed"):
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            acts, logp, ent, val = pol.run_heads(h, pos, lv, masks_to_torch(m, "cpu"), kinds, style, gen=g)
        a = acts.numpy()
        for r in range(n):
            if kinds[r] == 0:
                assert m["type"][r, a[r, A["type"]]]
                if a[r, A["type"]] > 0:
                    s, e = a[r, A["type"]] - 1, a[r, A["entry"]]
                    assert m["entry"][r, s, e] and m["size"][r, s, a[r, A["size"]]]
                    if a[r, A["sl"]] >= 0:
                        assert m["sl"][r, s, e, a[r, A["sl"]]] and m["tp"][r, s, e, a[r, A["tp"]]]
                    assert (a[r, A["sl"]] >= 0) == (style == "bracket" or (style == "mixed" and a[r, A["mode"]] == 1))
                assert a[r, A["mtype"]] == -1
            else:
                assert m["mtype"][r, a[r, A["mtype"]]] and a[r, A["type"]] == -1
                if a[r, A["mtype"]] == 4:
                    assert m["msl"][r, a[r, A["msl"]]] and m["mtp"][r, a[r, A["mtp"]]]
        # re-evaluating the same actions gives the same log-probs
        with torch.no_grad():
            _, logp2, _, _ = pol.run_heads(h, pos, lv, masks_to_torch(m, "cpu"), kinds, style, actions=acts)
        torch.testing.assert_close(logp, logp2)
        assert torch.isfinite(ent).all() and (ent >= -1e-6).all()


def test_greedy_deterministic():
    pol = tiny()
    rng = np.random.default_rng(1)
    m = masks_to_torch(random_masks(50, rng), "cpu")
    args = (torch.randn(50, 64), torch.randn(50, N_POS), torch.randn(50, 36), m, torch.zeros(50, dtype=torch.long),
            "bracket")
    a1 = pol.run_heads(*args, greedy=True)[0]
    a2 = pol.run_heads(*args, greedy=True)[0]
    assert torch.equal(a1, a2)


def test_cost_input_starts_switched_off():
    pol = tiny()
    rng = np.random.default_rng(2)
    m = masks_to_torch(random_masks(50, rng), "cpu")
    h, pos, lv = torch.randn(50, 64), torch.randn(50, N_POS), torch.randn(50, 36)
    kinds = torch.zeros(50, dtype=torch.long)
    pos2 = pos.clone()
    pos2[:, -1] += 3.0
    with torch.no_grad():
        a = pol.run_heads(h, pos, lv, m, kinds, "bracket", greedy=True)
        b = pol.run_heads(h, pos2, lv, m, kinds, "bracket", greedy=True)
        assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])  # zero-initialised: no effect until it learns
        pol.cost_in.weight.fill_(0.5)
        c = pol.run_heads(h, pos2, lv, m, kinds, "bracket", greedy=True)
    assert not torch.allclose(a[3], c[3])  # once its weights move, the cost input changes the decision


def test_encoder_causal_and_padding_invariant():
    pol = tiny()
    x = torch.randn(1, 40, 145)
    aid = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        h = pol.encode(x, aid)
        x2 = x.clone()
        x2[0, 25] += 5.0
        h2 = pol.encode(x2, aid)
        torch.testing.assert_close(h[0, :25], h2[0, :25], atol=1e-6, rtol=0)
        assert not torch.allclose(h[0, 25:], h2[0, 25:])
        xp = torch.cat([x[:, :30], torch.zeros(1, 10, 145)], dim=1)
        torch.testing.assert_close(pol.encode(x[:, :30], aid)[0], pol.encode(xp, aid)[0, :30], atol=1e-5, rtol=0)
