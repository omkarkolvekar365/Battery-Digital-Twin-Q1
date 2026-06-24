# ============================================================
# config.py
# Physics-Informed Battery Digital Twin
# NASA Battery Dataset Configuration
# ============================================================

from pathlib import Path

# ------------------------------------------------------------
# DATASET PATHS
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATHS = {
    "B0005": r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0005.mat",
    "B0006": r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0006.mat",
    "B0007": r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0007.mat",
    "B0018": r"C:\Users\Administrator\OneDrive\Documents\Battery_Digital_Twin_Project last\Battery-Data-Set-main\B0018.mat",
}

# ------------------------------------------------------------
# BATTERY SETTINGS
# ------------------------------------------------------------

BATTERIES = [
    "B0005",
    "B0006",
    "B0007",
    "B0018"
]

NOMINAL_CAPACITY_AH = 2.0

EOL_THRESHOLD = 0.70

# ------------------------------------------------------------
# FEATURE SETTINGS
# ------------------------------------------------------------

WINDOW_SIZE = 20

FORECAST_HORIZON = 50

FEATURE_COLUMNS = [
    "voltage",
    "current",
    "temperature",
    "power",
    "dv_dt",
    "di_dt",
    "rolling_voltage_mean",
    "rolling_current_mean",
    "rolling_voltage_std",
    "rolling_current_std",
]

# ------------------------------------------------------------
# TRAINING SETTINGS
# ------------------------------------------------------------

RANDOM_SEED = 42

BATCH_SIZE = 64

EPOCHS = 150

LEARNING_RATE = 1e-3

VALIDATION_SPLIT = 0.1

# ------------------------------------------------------------
# MODEL SETTINGS
# ------------------------------------------------------------

CNN_FILTERS_1 = 64
CNN_FILTERS_2 = 128

LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64

DENSE_UNITS = 128

DROPOUT = 0.3

ATTENTION_HEADS = 4

# ------------------------------------------------------------
# OPTUNA SETTINGS
# ------------------------------------------------------------

OPTUNA_TRIALS = 30

OPTUNA_TIMEOUT = None

# ------------------------------------------------------------
# OUTPUT DIRECTORIES
# ------------------------------------------------------------

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# ANOMALY DETECTION
# ------------------------------------------------------------

ISOLATION_FOREST_CONTAMINATION = 0.03

# ------------------------------------------------------------
# DASHBOARD SETTINGS
# ------------------------------------------------------------

REFRESH_RATE_SECONDS = 1