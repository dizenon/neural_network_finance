# Adapted from marketgpt/registry.py
"""Model registry: one folder per named model under models/ (design §12.5, §15.2)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import ArchSpec, TradingSpec
from .constants import MODELS_DIR, N_POS, TGPTError
from .policy import TradingPolicy


def model_dir(name: str) -> Path:
    return Path(MODELS_DIR) / name


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise TGPTError(f"checkpoint not found: {path}")
    # Local, trusted files only: they contain numpy RNG state and plain dicts.
    return torch.load(path, map_location="cpu", weights_only=False)


def check_n_pos(ckpt: dict, what: str) -> None:
    """Checkpoints written before the cost input have 20 position inputs; they cannot be loaded."""
    n = ckpt.get("n_pos", 20)
    if n != N_POS:
        raise TGPTError(f"{what} was trained by an older version of trading_gpt_v0 ({n} position inputs, now "
                        f"{N_POS} with the cost input): train it again with --overwrite")


def load_policy(name: str, device: str = "cpu"):
    ckpt = load_checkpoint(model_dir(name) / "best.pt")
    check_n_pos(ckpt, f"model {name}")
    arch = ArchSpec(**ckpt["arch"])
    trading = TradingSpec(**ckpt["trading"])
    model = TradingPolicy(arch, len(trading.size_menu))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def read_card(name: str) -> dict:
    path = model_dir(name) / "model_card.json"
    if not path.exists():
        raise TGPTError(f"model {name} has no model_card.json (has it been trained?)")
    with open(path) as fh:
        return json.load(fh)


def write_card(name: str, card: dict) -> None:
    path = model_dir(name) / "model_card.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(card, fh, indent=2, default=float)


def list_models() -> list[dict]:
    root = Path(MODELS_DIR)
    out = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        p = d / "model_card.json"
        if p.exists():
            with open(p) as fh:
                out.append(json.load(fh))
    return out


def do_nothing_label(card: dict) -> str:
    """How doing nothing was treated in training, from a model card: "free", or e.g. "punished 0.05%, fades"
    (DESIGN_do_nothing §5). Cards from before this setting existed do not mention it: those models learned free."""
    tr = card.get("training", {})
    if tr.get("do_nothing", "free") != "punished":
        return "free"
    return f"punished {tr['do_nothing_punishment']:g}%, {'fades' if tr['do_nothing_fade'] else 'stays'}"


def card_summary_row(card: dict) -> dict:
    tr = card.get("training", {})
    row = {
        "name": card.get("name"), "final": card.get("final", False), "shape": card.get("shape"),
        "management": card.get("management"), "do_nothing": do_nothing_label(card),
        "datasets": ",".join(f"{d['name']}:{d['weight']:.2g}" for d in card.get("datasets", [])),
        "preset": card.get("preset"), "params": card.get("n_params"), "best_iter": tr.get("best_iter"),
        "val_utility": tr.get("best_val_utility"), "test_%K": None, "test_ci": None, "trades/wk": None,
        "created": card.get("created_utc"),
    }
    test = card.get("eval", {}).get("test")
    if test and card.get("datasets"):
        first = card["datasets"][0]["name"]
        seen = (test.get(first) or {}).get("seen")
        if seen:
            row["test_%K"] = seen.get("total_pnl_pct")
            row["test_ci"] = f"[{seen.get('ci_lo', float('nan')):+.3f}, {seen.get('ci_hi', float('nan')):+.3f}]"
            row["trades/wk"] = seen.get("trades_per_week")
    return row
