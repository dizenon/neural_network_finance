"""Global constants shared by every module (design §5.1)."""

INTERVALS = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1wk"]  # interval_id = list index
INTERVAL_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
    "1wk": 604800,
}
ASSET_CLASSES = ["equity", "etf", "index", "fx", "crypto", "commodity", "rate", "other"]
SOURCES = ["yahoo", "binance", "csv", "synthetic"]
CALENDARS = ["weekdays", "24x7"]

DATA_DIR = "data"
MODELS_DIR = "models"
FORECASTS_DIR = "forecasts"
CONFIG_DIR = "configs"

IGNORE = -100  # ignore_index for losses


class MarketGPTError(Exception):
    """User-facing error: the CLI prints the message and exits with code 1."""
