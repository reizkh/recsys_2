"""Общие пути, зёрна случайности и параметры экспериментов домашней работы 2."""

from pathlib import Path

HW2_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = HW2_DIR / "zen_dataset"
CACHE_DIR = HW2_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

SEED = 42

USER_MODULUS = 5
TEXT_TRUNC = 1200

HISTORY_SHARE = 0.6
TRAIN_SHARE = 0.2
VALID_SHARE = 1.0 - HISTORY_SHARE - TRAIN_SHARE

K_PER_SOURCE = 50
SOURCES = ("als", "sasrec", "lexical", "lsa")

ALS_FACTORS = 64
ALS_REGULARIZATION = 0.05
ALS_ITERATIONS = 15

LSA_DIM = 128
SASREC_DIM = 64
SASREC_LAYERS = 2
SASREC_MAX_HISTORY = 100
SASREC_EPOCHS = 30
SASREC_BATCH = 256

RELATED_QUANTILE = 0.85
TARGET_PRECISION = 0.90

M_LIMIT = 100
TOP_K = 10
