"""Shared fixtures. All trading_gpt_v0 paths are relative, so tests chdir into a temp dir."""

from pathlib import Path

import pytest
import yaml


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(data, fh)


SYN_SMALL = {
    "name": "syn_small",
    "source": "synthetic",
    "synthetic": {"n_series": 2, "n_days": 15, "start": "2021-01-04", "seed": 0},
    "split": {"train_end": "2021-01-15", "val_end": "2021-01-19"},
}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_yaml(tmp_path / "configs" / "datasets" / "syn_small.yaml", SYN_SMALL)
    return tmp_path
