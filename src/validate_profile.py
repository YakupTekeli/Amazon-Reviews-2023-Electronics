"""Step 3 - Model selection: choose RECENCY_DECAY without touching the test set.

The training ratings are split once more, per user by time (80 % / 20 %).
The model is fitted on the older part and scored on the newer part (the
validation set) for several values of the recency decay d. In the user
profile the i-th most recent liked product has weight d ** i, so

  d = 1.0  -> plain mean of all liked products
  d = 0.0  -> only the most recent liked product

The d with the best validation scores is the one stored in config.py.

Run:  python src/validate_profile.py   -> results/validation_profile.csv
"""
import pandas as pd

import config
from evaluate import ranking_metrics, relevant_products
from prepare_data import temporal_split
from recommender import ContentBasedRecommender, load_processed

CANDIDATES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]


def main():
    items, train, _ = load_processed()       # the test set is not used
    fit_part, validation = temporal_split(train)

    results = []
    for decay in CANDIDATES:
        model = ContentBasedRecommender(recency_decay=decay).fit(items, fit_part)
        user_rows, relevant = relevant_products(model, validation)
        rec, _ = model.recommend_batch(user_rows, config.TOP_K)
        results.append({"Recency decay": decay, "Users": len(user_rows),
                        **ranking_metrics(rec, relevant)})
        print(f"  done: decay = {decay}")

    table = pd.DataFrame(results)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "validation_profile.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format):
        print("\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
