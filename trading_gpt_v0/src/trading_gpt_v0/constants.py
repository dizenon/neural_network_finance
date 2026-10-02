"""Global constants shared by every module (design §5.1)."""

INTERVAL_MINUTES = {"5m": 5, "15m": 15}  # decision bar sizes
RAW_INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15}  # what files may contain (resampled up at build)
ASSET_CLASSES = ["fx", "index", "commodity", "crypto", "equity", "rate", "other"]  # embedding id = index
SOURCES = ["csv", "binance", "synthetic"]
CSV_FORMATS = ["generic", "histdata", "metatrader", "dukascopy"]
SHAPES = ["firm", "flexible"]
MANAGEMENTS = ["bar", "bracket", "mixed"]
DO_NOTHING = ["free", "punished"]  # learning toggle: is a day without a trade punished? (DESIGN_do_nothing §2)
WINDOW_NAMES = ["asia_kz", "london_kz", "ny_am_kz", "ny_sb_am", "london_close", "ny_sb_pm"]
DEFAULT_WINDOWS = {"asia_kz": ["20:00", "24:00"], "london_kz": ["02:00", "05:00"],
                   "ny_am_kz": ["07:00", "10:00"], "ny_sb_am": ["10:00", "11:00"],
                   "london_close": ["10:00", "12:00"], "ny_sb_pm": ["14:00", "15:00"]}
POOL_SESSION_NAMES = ["asia", "london", "ny_am"]
DEFAULT_POOL_SESSIONS = {"asia": ["20:00", "24:00"], "london": ["02:00", "05:00"], "ny_am": ["07:00", "10:00"]}
POOL_KINDS = ["asia", "london", "ny_am", "prev_day", "ltf_swing", "htf_swing"]  # multi-hot order
BIAS_RULES = ["pd_1h", "pd_4h", "pd_day", "trend_1h"]
ENTRY_ITEMS = ["market", "fvg_near", "fvg_mid", "fvg_far", "mss_retest", "pull_0.25", "pull_0.5", "pull_1"]
SL_ITEMS = ["sweep", "fvg_c1", "swing", "atr_0.5", "atr_1", "atr_1.5", "atr_2", "atr_3", "atr_4"]
TP_ITEMS = ["r1", "r1.5", "r2", "r3", "r4", "r6", "pool_1", "pool_2", "none"]
SL_FRACS = [0.5, 1.0]
TP_FRACS = [0.25, 0.5, 1.0]
MODES = ["bar", "bracket"]
MGMT_TYPES = ["hold", "close_25", "close_50", "close_100", "set_levels", "remove_levels"]
MSL_ITEMS = ["keep", "breakeven", "swing", "trail_0.5", "trail_1", "trail_2", "trail_3", "initial"]
MTP_ITEMS = ["keep", "r1", "r2", "r3", "r4", "pool_1", "pool_2", "none"]
ACTION_FIELDS = ["type", "entry", "size", "mode", "sl", "slfrac", "tp", "tpfrac",
                 "mtype", "msl", "mslfrac", "mtp", "mtpfrac"]  # action vector layout, -1 = inactive
A = {name: i for i, name in enumerate(ACTION_FIELDS)}
FEATURE_VERSION = "f1"
DETECTOR = dict(atr_period=14, swing_orders=(1, 2, 3), pool_swing_order=2, ltf_pool_lookback=96,
                htf_minutes=(60, 240), htf_swing_order=2, htf_pool_days=5, sweep_closeback_max=3,
                chain_window=24, fvg_lookback=24, fvg_keep=10, aux_horizon=12)
DATA_DIR, MODELS_DIR, RUNS_DIR, SIGNALS_DIR, CONFIG_DIR = "data", "models", "runs", "signals", "configs"

N_FEATURES = 145
N_LEVELS = 18
N_POS = 21  # position features (§9.11) + the cost input (DESIGN_lot_commission §4)
N_LV = 36
# Currency codes recognised inside forex symbols, to convert a per-lot commission (DESIGN_lot_commission §3).
CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK", "SGD", "HKD", "CNH",
              "CNY", "MXN", "ZAR", "TRY", "PLN", "HUF", "CZK", "ILS", "RUB", "INR", "KRW", "BRL", "THB", "XAU",
              "XAG", "XPT", "XPD")


class TGPTError(Exception):
    """User-facing error: the CLI prints the message and exits with code 1."""


def scaled_detector(interval: str) -> dict:
    """DETECTOR with lookbacks scaled from a 5m grid to `interval` (§5.1)."""
    f = INTERVAL_MINUTES[interval] / 5
    d = dict(DETECTOR)
    for k in ("chain_window", "fvg_lookback", "ltf_pool_lookback", "aux_horizon"):
        d[k] = int(-(-DETECTOR[k] // f))
    return d
