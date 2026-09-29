"""Shared fixtures. All MarketGPT paths are relative, so tests chdir into a temp dir."""

from pathlib import Path

import pytest
import yaml


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(data, fh)


SMALL_SYNTH = {
    "name": "synth_small",
    "source": "synthetic",
    "interval": "1h",
    "start": "2015-01-01",
    "synthetic": {"n_series": 6, "n_bars": 1500, "seed": 0},
    "split": {"train_end": "2015-02-10", "val_end": "2015-02-20", "holdout_mod": 3},
}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_yaml(tmp_path / "configs" / "datasets" / "synth_small.yaml", SMALL_SYNTH)
    return tmp_path
