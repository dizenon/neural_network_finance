"""Model registry: one folder per named model under models/ (§10.4, §10.6, §14)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import ModelArch
from .constants import MODELS_DIR, MarketGPTError
from .model import MarketGPT
from .tokenizer import Tokenizer, TokenizerSpec


def model_dir(name: str) -> Path:
    return Path(MODELS_DIR) / name


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        raise MarketGPTError(f"checkpoint not found: {path}")
    # Local, trusted files only: they contain numpy RNG state and plain dicts.
    return torch.load(path, map_location="cpu", weights_only=False)


def load_model(name: str, device: str = "cpu"):
    ckpt = load_checkpoint(model_dir(name) / "best.pt")
    tok = Tokenizer(TokenizerSpec.from_dict(ckpt["tokenizer"]))
    model = MarketGPT(ModelArch(**ckpt["arch"]), tok.spec)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, tok, ckpt


def read_card(name: str) -> dict:
    path = model_dir(name) / "model_card.json"
    if not path.exists():
        raise MarketGPTError(f"model {name} has no model_card.json (has it been trained?)")
    with open(path) as fh:
        return json.load(fh)


def write_card(name: str, card: dict) -> None:
    path = model_dir(name) / "model_card.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(card, fh, indent=2)


def list_models() -> list[dict]:
    root = Path(MODELS_DIR)
    out = []
    if not root.exists():
        return out
    for d in sorted(root.iterdir()):
        card_path = d / "model_card.json"
        if card_path.exists():
            with open(card_path) as fh:
                out.append(json.load(fh))
    return out


def card_summary_row(card: dict) -> dict:
    tr = card.get("training", {})
    row = {
        "name": card.get("name"),
        "final": card.get("final", False),
        "datasets": ",".join(f"{d['name']}:{d['weight']:.2g}" for d in card.get("datasets", [])),
        "preset": card.get("preset"),
        "params": card.get("n_params"),
        "best_step": tr.get("best_step"),
        "val_ce_ret": tr.get("best_val_ce_ret"),
        "edge_nats": tr.get("edge_nats"),
        "test_skill": None,
        "created": card.get("created_utc"),
    }
    test = card.get("eval", {}).get("test")
    if test and card.get("datasets"):
        first = card["datasets"][0]["name"]
        seen = test.get(first, {}).get("seen") or {}
        hz = seen.get("report_horizons") or []
        if hz:
            mid = str(hz[len(hz) // 2])
            row["test_skill"] = seen.get("horizons", {}).get(mid, {}).get("skill_vs_gaussian")
    return row
