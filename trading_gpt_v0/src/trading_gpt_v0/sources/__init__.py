"""Data sources: each module exposes import_data(spec, force) -> ImportReport (design §6.3)."""

from __future__ import annotations

from ..constants import SOURCES, TGPTError


def get_source(name: str):
    if name not in SOURCES:
        raise TGPTError(f"unknown source {name!r}; choose one of {SOURCES}")
    if name == "csv":
        from . import csv_import as mod
    elif name == "binance":
        from . import binance as mod
    else:
        from . import synthetic as mod
    return mod
