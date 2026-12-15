"""Step 2 - Clean the raw files and build the sample used by the model.

Pipeline
  1. Load the 5-core ratings, drop missing values and duplicated
     (user, product) pairs.
  2. Stream the product metadata and keep the content fields of the
     products that appear in the ratings.
  3. Drop products without a usable title and draw N_USERS_DRAWN users at
     random.
  4. Re-apply the k-core filter to the sample: repeatedly drop products with
     fewer than ITEM_CORE ratings and users with fewer than MIN_USER_RATINGS,
     until nothing changes.
  5. Split every user's ratings by time: oldest 80 % train, newest 20 % test.
  6. Clean the text of the remaining products.

Outputs (data/processed/):
  items.parquet, train.parquet, test.parquet, dataset_stats.json

Run:  python src/prepare_data.py
"""
import html
import json
import re

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config

META_CACHE = config.PROCESSED_DIR / "meta_5core.parquet"
TEXT_FIELDS = ["title", "categories", "brand", "features", "description"]


# --------------------------------------------------------------------------
# 1. Ratings
# --------------------------------------------------------------------------
def load_ratings(stats):
    """Read the ratings and remove missing values and duplicated pairs."""
    df = pd.read_csv(config.RATINGS_FILE)
    stats["five_core"] = {
        "users": int(df["user_id"].nunique()),
        "items": int(df["parent_asin"].nunique()),
        "ratings": int(len(df)),
        "rows_with_missing_values": int(df.isna().any(axis=1).sum()),
    }
    df = df.dropna()
    # A user may review the same product more than once: keep the latest.
    n_before = len(df)
    df = (df.sort_values("timestamp", kind="stable")
            .drop_duplicates(["user_id", "parent_asin"], keep="last"))
    stats["five_core"]["duplicate_pairs_removed"] = int(n_before - len(df))
    return df


# --------------------------------------------------------------------------
# 2. Metadata
# --------------------------------------------------------------------------
def join_text(value, sep=" "):
    """Metadata fields are strings, lists of strings or missing."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return sep.join(str(v) for v in value if v)
    return str(value)


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def extract_metadata(wanted):
    """Stream the metadata file and keep the products in `wanted`."""
    if META_CACHE.exists():
        return pd.read_parquet(META_CACHE)

    rows = []
    with open(config.META_FILE, "r", encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            asin = record.get("parent_asin")
            if asin not in wanted:
                continue
            details = record.get("details") or {}
            if isinstance(details, str):        # some dumps store it as text
                try:
                    details = json.loads(details)
                except ValueError:
                    details = {}
            store = join_text(record.get("store"))
            rows.append({
                "parent_asin": asin,
                "title": join_text(record.get("title")),
                "main_category": join_text(record.get("main_category")),
                "categories": join_text(record.get("categories"), sep=" > "),
                "store": store,
                # No dedicated brand field exists: use details, then the store.
                "brand": join_text(details.get("Brand")) or store,
                "features": join_text(record.get("features")),
                "description": join_text(record.get("description")),
                "price": to_float(record.get("price")),
                "average_rating": to_float(record.get("average_rating")),
                "rating_number": to_float(record.get("rating_number")),
            })
    meta = pd.DataFrame(rows).drop_duplicates("parent_asin")
    META_CACHE.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(META_CACHE, index=False)
    return meta


def missing_share(meta):
    """Percentage of products whose field is empty or missing."""
    share = {}
    for col in ["title", "main_category", "categories", "store", "brand",
                "features", "description"]:
        share[col] = round(100 * float((meta[col].str.strip() == "").mean()), 2)
    for col in ["price", "average_rating", "rating_number"]:
        share[col] = round(100 * float(meta[col].isna().mean()), 2)
    return share


# --------------------------------------------------------------------------
# 4. k-core filter
# --------------------------------------------------------------------------
def k_core(df, item_core, user_core):
    """Keep products with >= item_core ratings and users with >= user_core.

    Removing products lowers user counts and vice versa, so the two filters
    are repeated until the data stops changing.
    """
    while True:
        n_before = len(df)
        item_counts = df["parent_asin"].value_counts()
        df = df[df["parent_asin"].isin(item_counts.index[item_counts >= item_core])]
        user_counts = df["user_id"].value_counts()
        df = df[df["user_id"].isin(user_counts.index[user_counts >= user_core])]
        if len(df) == n_before:
            return df


# --------------------------------------------------------------------------
# 5. Per-user temporal split
# --------------------------------------------------------------------------
def temporal_split(df):
    """Newest TEST_FRACTION of each user's ratings -> test, the rest -> train."""
    df = df.sort_values(["user_id", "timestamp"], kind="stable")
    per_user = df.groupby("user_id")["timestamp"]
    position = per_user.cumcount()                    # 0 = oldest rating
    n = per_user.transform("size")
    n_test = np.maximum(1, np.floor(config.TEST_FRACTION * n + 0.5))
    is_test = position >= n - n_test
    return df[~is_test], df[is_test]


# --------------------------------------------------------------------------
# 6. Text cleaning
# --------------------------------------------------------------------------
_stemmer = SnowballStemmer("english")
_stem_cache = {}
_TAG = re.compile(r"<[^>]+>")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def clean_text(text):
    """Lowercase, strip HTML and punctuation, tokenise, drop stopwords, stem."""
    text = _TAG.sub(" ", html.unescape(text)).lower()
    tokens = []
    for token in _NON_ALNUM.sub(" ", text).split():        # tokenisation
        if len(token) < 2 or token in ENGLISH_STOP_WORDS:
            continue
        stem = _stem_cache.get(token)
        if stem is None:
            stem = _stem_cache[token] = _stemmer.stem(token)
        tokens.append(stem)
    return " ".join(tokens)


# --------------------------------------------------------------------------
def main():
    stats = {}
    rng = np.random.default_rng(config.SEED)

    print("1/6 loading ratings ...")
    ratings = load_ratings(stats)

    print("2/6 extracting metadata ...")
    meta = extract_metadata(set(ratings["parent_asin"].unique()))
    stats["metadata"] = {
        "items_in_ratings": stats["five_core"]["items"],
        "items_with_metadata": int(len(meta)),
        "missing_percent": missing_share(meta),
    }

    print("3/6 sampling users ...")
    usable = meta.loc[meta["title"].str.strip() != "", "parent_asin"]
    ratings = ratings[ratings["parent_asin"].isin(usable)]
    all_users = np.sort(ratings["user_id"].unique())
    drawn = rng.choice(all_users, size=min(config.N_USERS_DRAWN, len(all_users)),
                       replace=False)
    ratings = ratings[ratings["user_id"].isin(drawn)]
    stats["drawn"] = {"users": int(len(drawn)),
                      "items": int(ratings["parent_asin"].nunique()),
                      "ratings": int(len(ratings))}

    print("4/6 k-core filtering ...")
    ratings = k_core(ratings, config.ITEM_CORE, config.MIN_USER_RATINGS)

    print("5/6 splitting 80/20 per user by time ...")
    train, test = temporal_split(ratings)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    print("6/6 cleaning product text ...")
    sample_items = pd.concat([train["parent_asin"], test["parent_asin"]]).unique()
    items = (meta[meta["parent_asin"].isin(sample_items)]
             .sort_values("parent_asin").reset_index(drop=True))
    for field in TEXT_FIELDS:
        items[f"{field}_clean"] = items[field].map(clean_text)
    # features/description are only needed in cleaned form from here on
    items = items.drop(columns=["features", "description"])

    both = pd.concat([train, test])
    n_users, n_items = both["user_id"].nunique(), len(items)
    liked_train = train.loc[train["rating"] >= config.POSITIVE_THRESHOLD, "user_id"]
    liked_test = test.loc[test["rating"] >= config.POSITIVE_THRESHOLD, "user_id"]
    stats["sample"] = {
        "users": int(n_users),
        # users with a liked product on both sides of the split
        "evaluable_users": int(len(np.intersect1d(liked_train.unique(),
                                                  liked_test.unique()))),
        "items": int(n_items),
        "ratings": int(len(both)),
        "train_ratings": int(len(train)),
        "test_ratings": int(len(test)),
        "items_only_in_test": int(len(set(test["parent_asin"])
                                      - set(train["parent_asin"]))),
        "density_percent": round(100 * len(both) / (n_users * n_items), 4),
        "positive_share_percent": round(
            100 * float((both["rating"] >= config.POSITIVE_THRESHOLD).mean()), 2),
        "mean_ratings_per_user": round(len(both) / n_users, 2),
        "median_ratings_per_user": float(both["user_id"].value_counts().median()),
        "rating_distribution": {
            str(k): int(v)
            for k, v in both["rating"].value_counts().sort_index().items()},
    }

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    items.to_parquet(config.PROCESSED_DIR / "items.parquet", index=False)
    train.to_parquet(config.PROCESSED_DIR / "train.parquet", index=False)
    test.to_parquet(config.PROCESSED_DIR / "test.parquet", index=False)
    with open(config.PROCESSED_DIR / "dataset_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
