"""Central configuration, fixed seeds, and project paths for GrinchProof."""

from pathlib import Path

SEED: int = 42

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
SPLITS_DIR: Path = DATA_DIR / "splits"
OWN_SCAM_PATH: Path = DATA_DIR / "own_scam_texts.csv"

TRAIN_PATH: Path = SPLITS_DIR / "train.csv"
VAL_PATH: Path = SPLITS_DIR / "val.csv"
TEST_PATH: Path = SPLITS_DIR / "test.csv"

MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"

BASELINE_MODEL_PATH: Path = MODELS_DIR / "baseline.joblib"
CHAR_NGRAM_MODEL_PATH: Path = MODELS_DIR / "char_ngram.joblib"
HARDENED_MODEL_PATH: Path = MODELS_DIR / "hardened.joblib"
HARDENED_HOLDOUT_MODEL_PATH: Path = MODELS_DIR / "hardened_holdout.joblib"

METRICS_CSV_PATH: Path = RESULTS_DIR / "metrics_clean_vs_attacked.csv"
METRICS_MD_PATH: Path = RESULTS_DIR / "metrics_clean_vs_attacked.md"
ROBUSTNESS_CURVE_PATH: Path = RESULTS_DIR / "robustness_curve.png"
GRINCH_LOG_PATH: Path = RESULTS_DIR / "grinch_log.csv"

# 80 / 10 / 10 stratified split
VAL_TEST_FRACTION: float = 0.20
TEST_OF_VAL_TEST_FRACTION: float = 0.50

# Adaptive attacker defaults
DEFAULT_MAX_ATTACK_ROUNDS: int = 20
HOLDOUT_TRICK: str = "reword"
