"""Central configuration for the content-based recommender project.

Every script imports its paths and hyper-parameters from here so that the
report, the evaluation and the GUI all use exactly the same settings.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"              # downloaded files, untouched
PROCESSED_DIR = ROOT / "data" / "processed"  # cleaned sample used by the model
RESULTS_DIR = ROOT / "results"               # metrics, tables, figures

# --------------------------------------------------------------------------
# Dataset: Amazon Reviews'23 (McAuley Lab), Electronics category
# --------------------------------------------------------------------------
# HuggingFace repository of the dataset authors, linked from
# https://amazon-reviews-2023.github.io/ (uncompressed files; the McAuley Lab
# server hosts .gz versions but is much slower to download from).
BASE_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
            "/resolve/main")
RATINGS_URL = f"{BASE_URL}/benchmark/5core/rating_only/Electronics.csv"
META_URL = f"{BASE_URL}/raw/meta_categories/meta_Electronics.jsonl"
RATINGS_FILE = RAW_DIR / "Electronics_5core.csv"         # ~0.9 GB
META_FILE = RAW_DIR / "meta_Electronics.jsonl"           # ~5.2 GB

# --------------------------------------------------------------------------
# Sampling and splitting
# --------------------------------------------------------------------------
SEED = 42
N_USERS_DRAWN = 200_000     # users drawn at random from the 5-core data
# A random user sample is no longer 5-core: most products are left with one
# or two ratings. The k-core filter is therefore re-applied to the sample
# until every product has ITEM_CORE ratings and every user MIN_USER_RATINGS.
ITEM_CORE = 20
MIN_USER_RATINGS = 5
POSITIVE_THRESHOLD = 4.0    # rating >= 4 counts as "liked" / relevant
TEST_FRACTION = 0.20        # 80 % train / 20 % test, per user, by time

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
TOP_K = 5                   # number of recommendations
# Weight of the i-th most recent liked product in the user profile is
# RECENCY_DECAY ** i (1.0 = plain mean of all liked products, 0.0 = only the
# most recent one). Chosen on a validation split: see validate_profile.py.
RECENCY_DECAY = 0.25
TFIDF_PARAMS = dict(
    ngram_range=(1, 2),     # unigrams + bigrams ("noise cancelling")
    min_df=2,               # drop terms that occur in a single product
    max_df=0.5,             # drop terms that occur in over half the products
    max_features=100_000,
    sublinear_tf=True,      # 1 + log(tf): damps very long descriptions
)
