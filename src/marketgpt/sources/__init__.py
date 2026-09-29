"""Data sources. Each module exposes download(spec, force) -> DownloadReport."""

from importlib import import_module

from ..constants import SOURCES, MarketGPTError

_MODULES = {"yahoo": "yahoo", "binance": "binance", "csv": "csv_import", "synthetic": "synthetic"}


def get_source(name: str):
    if name not in SOURCES:
        raise MarketGPTError(f"unknown source {name!r}; choose from {SOURCES}")
    return import_module(f"{__name__}.{_MODULES[name]}")
