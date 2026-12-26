from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "necc_egg_prices.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

HORIZONS = (1, 3, 7, 14)  # days ahead
LEAD_MARKET = "Namakkal"  # used as an input only, never as a target
MIN_HISTORY_DAYS = 730    # below this the pipeline refuses to train
SEED = 42

# Model choice happens on VALIDATION. TEST is scored once, with that choice fixed.
VALIDATION = ("2021-01-01", "2022-12-31")
TEST = ("2023-01-01", "2026-03-31")
