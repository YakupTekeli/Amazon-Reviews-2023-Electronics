# Content-Based Recommender for Amazon Electronics

Data Mining course project. Given a user ID, the system recommends 5 new
products from the Amazon Reviews'23 Electronics dataset using TF-IDF product
vectors, cosine similarity and a recency-weighted user profile.

## Deliverables

| Deliverable | Location |
|---|---|
| Project report (IEEE conference format, PDF) | [`report/main.pdf`](report/main.pdf) |
| Code files (`.py`) | [`src/`](src/) |
| Graphical user interface code | [`src/app.py`](src/app.py) |

Everything else in the repository supports these three: the prepared data
sample that lets the GUI run without a download, the result tables, and the
LaTeX source and figures of the report.

## Quick start: run the GUI

No data download is needed. The prepared sample (51,489 users, 7,140 products,
12 MB) is included in `data/processed/`.

Requires Python 3.10 or newer (tested with 3.13).

Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/app.py
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

The browser opens at `http://localhost:8501`. Press **Example user ID** to fill
in a valid ID, then **Recommend**. The model is built in a few seconds on the
first start.

## Reproduce the results

With the included sample, steps 3 to 5 run directly. Steps 1 and 2 rebuild the
sample from the original dataset and are only needed for a full reproduction.

| Step | Command | What it does | Needs download |
|---|---|---|---|
| 1 | `python src/download_data.py` | Downloads the 5-core ratings (0.9 GB) and the product metadata (5.2 GB) into `data/raw/` | yes, 6.1 GB |
| 2 | `python src/prepare_data.py` | Cleans the data, draws the sample, applies the k-core filter, splits 80/20 per user by time, cleans the product text | uses step 1 |
| 3 | `python src/validate_profile.py` | Selects the recency decay on a validation split of the training set | no |
| 4 | `python src/evaluate.py` | Precision@5, Recall@5 and MAP@5 on the test set for all models, written to `results/metrics.csv` | no |
| 5 | `python src/make_figures.py` | Draws the figures of the report into `report/figures/` | no |
| 6 | `streamlit run src/app.py` | Starts the graphical user interface | no |

## Project layout

```
src/
  config.py            all paths and parameters
  download_data.py     step 1
  prepare_data.py      step 2
  recommender.py       the model: TF-IDF vectors, user profiles, top-5 recommendation
  validate_profile.py  step 3
  evaluate.py          step 4
  make_figures.py      step 5
  app.py               step 6, Streamlit GUI
data/processed/        prepared sample: items, train and test sets
results/               metric tables produced by steps 3 and 4
report/                IEEE conference paper (LaTeX source, figures, PDF)
```

## Data source

Y. Hou, J. Li, Z. He, A. Yan, X. Chen and J. McAuley, "Bridging language and
items for retrieval and recommendation," arXiv:2403.03952, 2024.
Dataset page: https://amazon-reviews-2023.github.io/
