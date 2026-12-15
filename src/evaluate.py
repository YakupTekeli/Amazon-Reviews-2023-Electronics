"""Step 4 - Evaluate the recommender on the held-out 20 % test ratings.

For every test user the model is asked for TOP_K (=5) new products. A
recommended product is *relevant* when the user rated it >= POSITIVE_THRESHOLD
in the test set. Three metrics are averaged over the test users:

  Precision@5 = relevant products among the 5 recommendations / 5
  Recall@5    = relevant products among the 5 recommendations
                / all relevant test products of the user
  MAP@5       = mean over users of
                AP@5 = sum_{i=1..5} Precision@i * rel_i / min(#relevant, 5)

Two evaluation protocols are reported:

  Full ranking          the 5 recommendations are chosen among ALL products
                        the user has not rated (the task the GUI solves).
  99 sampled negatives  the 5 recommendations are chosen among the user's
                        relevant test products plus 99 randomly drawn
                        products the user never rated. This widely used
                        protocol is much easier, so its values are higher;
                        it measures how well the model ranks a relevant
                        product above random ones.

The content-based model is compared with two non-personalised/naive
baselines (random, most popular) and with variants that use fewer content
fields, raw term counts instead of TF-IDF, or a plain mean of the liked
products instead of the recency-weighted profile.

Run:  python src/evaluate.py      -> results/metrics.csv
"""
import numpy as np
import pandas as pd
from scipy import sparse

import config
from recommender import ALL_FIELDS, ContentBasedRecommender, load_processed, top_k

N_NEGATIVES = 99


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def ranking_metrics(recommended, relevant):
    """Mean Precision@k, Recall@k and MAP@k.

    recommended : (n_users, k) array of product indices, best first
    relevant    : (n_users, n_items) sparse 0/1 matrix of relevant test products
    """
    n_users, k = recommended.shape
    user_rows = np.repeat(np.arange(n_users), k)
    hits = np.asarray(relevant[user_rows, recommended.ravel()]).reshape(n_users, k)
    n_relevant = np.asarray(relevant.sum(axis=1)).ravel()

    precision = hits.sum(axis=1) / k
    recall = hits.sum(axis=1) / n_relevant
    precision_at_i = np.cumsum(hits, axis=1) / np.arange(1, k + 1)
    average_precision = (precision_at_i * hits).sum(axis=1) / np.minimum(n_relevant, k)
    return {
        f"Precision@{k}": precision.mean(),
        f"Recall@{k}": recall.mean(),
        f"MAP@{k}": average_precision.mean(),
        f"HitRate@{k}": (hits.sum(axis=1) > 0).mean(),
    }


# --------------------------------------------------------------------------
# Test users and their relevant products
# --------------------------------------------------------------------------
def relevant_products(model, ratings):
    """Users that can be evaluated and their relevant products in `ratings`.

    Returns (user_rows, relevant): the model's row numbers of the users that
    have a taste profile and at least one relevant product, and the sparse
    0/1 matrix (len(user_rows), n_items) of those relevant products.
    """
    liked = ratings[(ratings["rating"] >= config.POSITIVE_THRESHOLD)
                    & ratings["user_id"].isin(model.user_index)]
    relevant = sparse.csr_matrix(
        (np.ones(len(liked), dtype=np.int8),
         (liked["user_id"].map(model.user_index).to_numpy(),
          liked["parent_asin"].map(model.item_index).to_numpy())),
        shape=(len(model.user_ids), len(model.item_ids)))
    has_profile = np.diff(model.liked.indptr) > 0
    has_relevant = np.diff(relevant.indptr) > 0
    user_rows = np.flatnonzero(has_profile & has_relevant)
    return user_rows, relevant[user_rows]


def sample_candidates(model, user_rows, relevant, rng, n_negatives=N_NEGATIVES):
    """Candidate set per user: relevant test products + random negatives.

    A negative is a product the user rated neither in train nor as a
    relevant test product. Returns a sparse boolean (n_users, n_items) matrix.
    """
    n_items = len(model.item_ids)
    rows, cols = [], []
    for out, row in enumerate(user_rows):
        positives = relevant[out].indices
        excluded = np.concatenate([model.seen[row].indices, positives])
        # draw enough distinct products that n_negatives survive the exclusion
        pool = rng.choice(n_items, size=n_negatives + len(excluded), replace=False)
        negatives = pool[~np.isin(pool, excluded)][:n_negatives]
        cols.append(positives)
        cols.append(negatives)
        rows.append(np.full(len(positives) + len(negatives), out))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                             shape=(len(user_rows), n_items))


# --------------------------------------------------------------------------
# Recommendation from any scoring function
# --------------------------------------------------------------------------
def recommend(score_fn, model, user_rows, k, candidates=None, batch_size=512):
    """Top-k unseen products per user according to `score_fn`.

    score_fn(rows) returns a dense (len(rows), n_items) score array. When
    `candidates` is given, only those products can be recommended.
    """
    rec = np.empty((len(user_rows), k), dtype=np.int64)
    for start in range(0, len(user_rows), batch_size):
        rows = user_rows[start:start + batch_size]
        scores = score_fn(rows)
        scores[model.seen[rows].nonzero()] = -np.inf      # exclude rated products
        if candidates is not None:
            scores[~candidates[start:start + batch_size].toarray()] = -np.inf
        rec[start:start + len(rows)], _ = top_k(scores, k)
    return rec


# --------------------------------------------------------------------------
def main():
    items, train, test = load_processed()
    k = config.TOP_K
    rng = np.random.default_rng(config.SEED)

    variants = [
        ("CB TF-IDF: title", dict(fields=("title",))),
        ("CB TF-IDF: title+categories+brand",
         dict(fields=("title", "categories", "brand"))),
        ("CB Count: all fields", dict(fields=ALL_FIELDS, vectorizer="count")),
        ("CB TF-IDF: all fields, no recency weighting",
         dict(fields=ALL_FIELDS, recency_decay=1.0)),
        ("CB TF-IDF: all fields (final)", dict(fields=ALL_FIELDS)),
    ]

    results = []
    protocols = None

    def evaluate(name, score_fn, model):
        for protocol, candidates in protocols.items():
            rec = recommend(score_fn, model, user_rows, k, candidates)
            results.append({"Protocol": protocol, "Model": name,
                            **ranking_metrics(rec, relevant)})
        print(f"  done: {name}")

    for name, params in variants:
        model = ContentBasedRecommender(**params).fit(items, train)

        if protocols is None:
            # The users, their relevant products and the sampled candidates
            # depend only on the data, so they are built once and shared by
            # every model.
            user_rows, relevant = relevant_products(model, test)
            protocols = {
                "Full ranking": None,
                f"{N_NEGATIVES} sampled negatives":
                    sample_candidates(model, user_rows, relevant, rng),
            }
            n_items = len(model.item_ids)
            print(f"Evaluating {len(user_rows):,} users, {n_items:,} products, "
                  f"{relevant.sum() / len(user_rows):.2f} relevant per user\n")

            # Baseline 1: random scores
            evaluate("Random", lambda rows: rng.random((len(rows), n_items),
                                                       dtype=np.float32), model)
            # Baseline 2: number of training users who liked the product
            popularity = np.asarray(model.liked.sum(axis=0), dtype=np.float32)
            evaluate("Most popular",
                     lambda rows: np.repeat(popularity, len(rows), axis=0), model)

        evaluate(name, model.score, model)

    table = pd.DataFrame(results).sort_values("Protocol", kind="stable",
                                              ascending=False)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format",
                           "{:.4f}".format):
        for protocol, part in table.groupby("Protocol", sort=False):
            print(f"\n{protocol}\n" + part.drop(columns="Protocol").to_string(index=False))


if __name__ == "__main__":
    main()
