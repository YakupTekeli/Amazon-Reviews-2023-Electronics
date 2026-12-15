"""Step 5 - Draw the figures of the report from the saved results.

Reads data/processed/ and results/ and writes PDF (for LaTeX) and PNG
versions into report/figures/:

  fig_pipeline     system architecture / recommendation pipeline
  fig_dataset      rating distribution and ratings per user of the sample
  fig_performance  Precision@5, Recall@5 and MAP@5 of every model

Run:  python src/make_figures.py   (after prepare_data.py and evaluate.py)
"""
import matplotlib

matplotlib.use("Agg")                         # no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

FIG_DIR = config.ROOT / "report" / "figures"

# One accent hue for the data, neutral inks for everything else
BLUE = "#257de0"
GRAY = "#b0b0b0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,                       # embed fonts as TrueType
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.02,
                dpi=300)
    plt.close(fig)
    print("wrote", name)


# --------------------------------------------------------------------------
# Figure 1: pipeline
# --------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(0, 40)
    ax.axis("off")

    w, h, gap = 17.5, 10.0, 3.1
    xs = [i * (w + gap) for i in range(5)]        # left edge of each column
    top, bottom = 27.5, 2.5                       # lower edge of each row
    bus = (top + bottom + h) / 2                  # height of the link line

    def box(col, y, text, accent=False):
        x = xs[col]
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0",
            linewidth=0.8, edgecolor=BLUE if accent else INK_2,
            facecolor="#eaf3fd" if accent else "white"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=6.3, linespacing=1.25)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
            color=INK_2, shrinkA=0, shrinkB=0))

    def label(x, y, text, ha):
        ax.text(x, y, text, fontsize=5.8, color=INK_2, ha=ha, va="center")

    # Top row: offline data preparation and product modelling
    for col, text in enumerate([
            "Amazon Reviews'23\nElectronics:\nratings + metadata",
            "Cleaning,\nk-core sampling,\n80/20 temporal split",
            "Text preprocessing\n(lowercase, stop-\nwords, stemming)",
            "TF-IDF product\nvectors\n(L2-normalised)"]):
        box(col, top, text)
    for col in range(3):
        arrow((xs[col] + w, top + h / 2), (xs[col + 1], top + h / 2))
    box(4, top, "Evaluation against\nheld-out test ratings:\nPrecision@5,\nRecall@5, MAP@5")

    # Bottom row: online recommendation for one user
    for col, text in enumerate([
            "User ID\n(GUI input)",
            "User profile:\nrecency-weighted\nmean of liked\nproduct vectors",
            "Cosine similarity\nbetween the profile\nand every product",
            "Exclude rated\nproducts, rank\nby similarity",
            "Top-5\nrecommendations\n(GUI output)"]):
        box(col, bottom, text, accent=col in (0, 4))
    for col in range(4):
        arrow((xs[col] + w, bottom + h / 2), (xs[col + 1], bottom + h / 2))

    # Links between the rows
    x_train = xs[1] + w * 0.25                    # split -> profile
    arrow((x_train, top), (x_train, bottom + h))
    label(x_train - 1.0, bus, "train\nratings", "right")
    x_out = xs[3] + w * 0.5                       # TF-IDF vectors -> bus
    x_profile, x_cosine = xs[1] + w * 0.75, xs[2] + w * 0.5
    ax.plot([x_out, x_out, x_profile], [top, bus, bus], color=INK_2,
            linewidth=0.8, solid_capstyle="round")
    arrow((x_profile, bus), (x_profile, bottom + h))
    arrow((x_cosine, bus), (x_cosine, bottom + h))
    label(x_out + 1.0, bus + 2.2, "product vectors", "left")
    x_eval = xs[4] + w * 0.5                      # recommendations -> evaluation
    arrow((x_eval, bottom + h), (x_eval, top))
    save(fig, "fig_pipeline")


# --------------------------------------------------------------------------
# Figure 2: dataset
# --------------------------------------------------------------------------
def fig_dataset():
    d = config.PROCESSED_DIR
    ratings = pd.concat([pd.read_parquet(d / "train.parquet"),
                         pd.read_parquet(d / "test.parquet")])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.75))

    # (a) share of each star rating
    share = ratings["rating"].value_counts(normalize=True).sort_index() * 100
    ax1.bar(share.index.astype(int), share.values, width=0.62, color=BLUE)
    for star, value in zip(share.index, share.values):
        ax1.text(star, value + 1.5, f"{value:.0f}", ha="center", va="bottom",
                 fontsize=6.5)
    ax1.set_xticks([1, 2, 3, 4, 5])
    ax1.set_xlabel("Star rating")
    ax1.set_ylabel("Ratings (%)")
    ax1.set_ylim(0, 80)
    ax1.set_title("(a)", fontsize=8, loc="left", color=INK_2)

    # (b) users by number of ratings (20 = 20 or more)
    per_user = ratings["user_id"].value_counts().clip(upper=20)
    counts = per_user.value_counts(normalize=True).sort_index() * 100
    ax2.bar(counts.index, counts.values, width=0.72, color=BLUE)
    ax2.set_xlabel("Ratings per user")
    ax2.set_ylabel("Users (%)")
    ax2.set_xticks([5, 10, 15, 20])
    ax2.set_xticklabels(["5", "10", "15", "20+"])
    ax2.set_title("(b)", fontsize=8, loc="left", color=INK_2)

    for ax in (ax1, ax2):
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_dataset")


# --------------------------------------------------------------------------
# Figure 3: performance
# --------------------------------------------------------------------------
SHORT_NAMES = {
    "Random": "Random",
    "Most popular": "Most popular",
    "CB TF-IDF: title": "CB: title",
    "CB TF-IDF: title+categories+brand": "CB: title+cat.+brand",
    "CB Count: all fields": "CB: all fields, counts",
    "CB TF-IDF: all fields, no recency weighting": "CB: all fields, no recency",
    "CB TF-IDF: all fields (final)": "CB: all fields (final)",
}


def fig_performance():
    table = pd.read_csv(config.RESULTS_DIR / "metrics.csv")
    table = table[table["Protocol"] == "Full ranking"].iloc[::-1]   # first row on top
    names = table["Model"].map(SHORT_NAMES)
    colors = [BLUE if "(final)" in m else GRAY for m in table["Model"]]
    metrics = ["Precision@5", "Recall@5", "MAP@5"]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.9), sharey=True)
    y = np.arange(len(table))
    for ax, metric in zip(axes, metrics):
        ax.barh(y, table[metric], height=0.58, color=colors)
        ax.set_title(metric, fontsize=8, loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.ticklabel_format(axis="x", style="plain")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, color=INK)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_performance")


if __name__ == "__main__":
    fig_pipeline()
    fig_dataset()
    fig_performance()
