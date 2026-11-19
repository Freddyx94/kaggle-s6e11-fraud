"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"          # one sub-folder per experiment (OOF, test preds, params)
REPORTS_DIR = ROOT / "reports"    # EDA output

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUB_CSV = DATA_DIR / "sample_submission.csv"
ORIGINAL_CSV = DATA_DIR / "credit_card_fraud_2026.csv"  # Kaggle "Credit Card Fraud Detection 2026" (20k rows)
FOLDS_CSV = DATA_DIR / "folds.csv"            # fixed fold assignment shared by every experiment
EXPERIMENTS_CSV = ROOT / "experiments.csv"
SUBMISSION_CSV = ROOT / "submission.csv"      # best-CV run's submission (each run also keeps its own copy)

ID = "id"
TARGET = "is_fraud"
N_FOLDS = 5
SEED = 42
