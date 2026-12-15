"""Content-based recommender: TF-IDF product vectors + cosine similarity.

How a recommendation is produced
  1. Every product becomes one text document built from its cleaned content
     fields (title, categories, brand, features, description).
  2. The documents are vectorised with TF-IDF and each vector is scaled to
     unit length, so the dot product of two vectors is their cosine
     similarity.
  3. A user profile is the weighted mean vector of the products the user
     liked (rating >= POSITIVE_THRESHOLD) in the training data, again scaled
     to unit length. The newest liked product has weight 1, the one before
     RECENCY_DECAY, then RECENCY_DECAY^2, ...: recent products describe the
     user's current interest better than old ones.
  4. Every product is scored by its cosine similarity to the profile,
     products the user already rated are removed, and the TOP_K best are
     returned.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

import config

ALL_FIELDS = ("title", "categories", "brand", "features", "description")


def load_processed():
    """Return (items, train, test) written by prepare_data.py."""
    d = config.PROCESSED_DIR
    return (pd.read_parquet(d / "items.parquet"),
            pd.read_parquet(d / "train.parquet"),
            pd.read_parquet(d / "test.parquet"))


def top_k(scores, k):
    """Indices and values of the k largest entries of each row, best first."""
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    top_scores = np.take_along_axis(scores, top, axis=1)
    order = np.argsort(-top_scores, axis=1, kind="stable")
    return (np.take_along_axis(top, order, axis=1),
            np.take_along_axis(top_scores, order, axis=1))


class ContentBasedRecommender:
    def __init__(self, fields=ALL_FIELDS, vectorizer="tfidf", k=config.TOP_K,
                 positive_threshold=config.POSITIVE_THRESHOLD,
                 recency_decay=config.RECENCY_DECAY):
        self.fields = tuple(fields)
        self.vectorizer_name = vectorizer
        self.k = k
        self.positive_threshold = positive_threshold
        self.recency_decay = recency_decay

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, items, train):
        """Vectorise the catalogue and build one profile per training user."""
        self.items = items.reset_index(drop=True)
        self.item_ids = self.items["parent_asin"].to_numpy()
        self.item_index = {a: i for i, a in enumerate(self.item_ids)}

        # 1. one document per product
        docs = self.items[[f"{f}_clean" for f in self.fields]].agg(" ".join, axis=1)

        # 2. product vectors, unit length
        if self.vectorizer_name == "tfidf":
            self.vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
        else:   # raw term counts, same vocabulary settings, for comparison
            params = {k: v for k, v in config.TFIDF_PARAMS.items()
                      if k != "sublinear_tf"}
            self.vectorizer = CountVectorizer(**params)
        self.item_matrix = normalize(
            self.vectorizer.fit_transform(docs).astype(np.float32)).tocsr()
        self._item_matrix_T = self.item_matrix.T.tocsr()

        # 3. user profiles
        train = train.sort_values(["user_id", "timestamp"], kind="stable")
        self.user_ids = np.asarray(train["user_id"].unique())      # sorted
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        rows = train["user_id"].map(self.user_index).to_numpy()
        cols = train["parent_asin"].map(self.item_index).to_numpy()
        shape = (len(self.user_ids), len(self.item_ids))
        ones = np.ones(len(train), dtype=np.float32)
        # every rated product: never recommended again
        self.seen = sparse.csr_matrix((ones, (rows, cols)), shape=shape)
        # liked products
        liked = (train["rating"] >= self.positive_threshold).to_numpy()
        self.liked = sparse.csr_matrix(
            (ones[liked], (rows[liked], cols[liked])), shape=shape)
        # Profile weights: recent liked products describe the user's current
        # taste best. recency 0 = the newest liked product, 1 = the one
        # before, ...; its weight is recency_decay ** recency.
        recency = (train[liked].groupby("user_id").cumcount(ascending=False)
                   .to_numpy())
        weights = np.power(float(self.recency_decay), recency).astype(np.float32)
        self.profile_weights = sparse.csr_matrix(
            (weights, (rows[liked], cols[liked])), shape=shape)
        self.profile_weights.eliminate_zeros()
        self.profiles = normalize(self.profile_weights @ self.item_matrix).tocsr()
        return self

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score(self, user_rows):
        """Cosine similarity of each user profile to every product.

        Returns a dense (len(user_rows), n_products) array in which the
        products a user has already rated are set to -inf.
        """
        scores = (self.profiles[user_rows] @ self._item_matrix_T).toarray()
        scores[self.seen[user_rows].nonzero()] = -np.inf
        return scores

    def recommend_batch(self, user_rows, k=None, batch_size=512):
        """Top-k product indices and cosine scores for many users at once."""
        k = k or self.k
        user_rows = np.asarray(user_rows)
        rec = np.empty((len(user_rows), k), dtype=np.int64)
        sim = np.empty((len(user_rows), k), dtype=np.float32)
        for start in range(0, len(user_rows), batch_size):
            rows = user_rows[start:start + batch_size]
            rec[start:start + len(rows)], sim[start:start + len(rows)] = \
                top_k(self.score(rows), k)
        return rec, sim

    # ------------------------------------------------------------------
    # Public API used by the GUI
    # ------------------------------------------------------------------
    def recommend(self, user_id, k=None):
        """Top-k new products for `user_id` as a table with a `similarity` column.

        Raises KeyError for an unknown user and ValueError for a user with
        no liked products (no taste profile can be built).
        """
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user ID: {user_id}")
        row = self.user_index[user_id]
        if self.liked[row].nnz == 0:
            raise ValueError(f"User {user_id} has no positively rated products")
        rec, sim = self.recommend_batch([row], k)
        return self._as_table(rec[0], sim[0])

    def profile_products(self, user_id):
        """The liked products behind the user's profile, heaviest first.

        The `weight` column is each product's share of the profile.
        """
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user ID: {user_id}")
        row = self.profile_weights[self.user_index[user_id]]
        order = np.argsort(-row.data, kind="stable")
        table = self.items.iloc[row.indices[order]].copy()
        table["weight"] = row.data[order] / row.data.sum()
        return table.reset_index(drop=True)

    def similar_items(self, parent_asin, k=None):
        """Top-k products most similar to one product (item-to-item)."""
        if parent_asin not in self.item_index:
            raise KeyError(f"Unknown product ID: {parent_asin}")
        i = self.item_index[parent_asin]
        scores = (self.item_matrix[i] @ self._item_matrix_T).toarray()
        scores[0, i] = -np.inf                       # exclude the product itself
        rec, sim = top_k(scores, k or self.k)
        return self._as_table(rec[0], sim[0])

    def _as_table(self, item_rows, similarities):
        table = self.items.iloc[item_rows][
            ["parent_asin", "title", "main_category", "categories", "brand",
             "price", "average_rating", "rating_number"]].copy()
        table.insert(0, "rank", np.arange(1, len(item_rows) + 1))
        table["similarity"] = similarities
        return table.reset_index(drop=True)
