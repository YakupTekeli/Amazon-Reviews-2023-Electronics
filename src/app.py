"""Step 6 - Graphical user interface for the recommender (Streamlit).

The page takes a user ID, and on a button click shows the 5 products the
content-based model recommends, with their main content features. The ID
can be chosen from a searchable drop-down list of all users, typed in by
hand, or drawn at random with a button. It uses exactly the model evaluated
in evaluate.py: ContentBasedRecommender with its default settings, fitted
on the training split.

Run:  streamlit run src/app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

import config
from recommender import ContentBasedRecommender, load_processed

st.set_page_config(page_title="Electronics Recommender", layout="wide")


@st.cache_resource(show_spinner="Building the TF-IDF model (first start only) ...")
def load_model():
    """Fit the model once; Streamlit keeps it in memory between clicks."""
    items, train, _ = load_processed()
    return ContentBasedRecommender().fit(items, train)


def display_table(products, with_similarity):
    """Show products with their main content features."""
    table = pd.DataFrame({
        "Product ID": products["parent_asin"],
        "Title": products["title"],
        "Category": products["categories"].where(
            products["categories"] != "", products["main_category"]),
        "Brand": products["brand"],
        "Price ($)": products["price"],
        "Avg. rating": products["average_rating"],
    })
    column_config = {
        "Title": st.column_config.TextColumn(width="large"),
        "Price ($)": st.column_config.NumberColumn(format="%.2f"),
        "Avg. rating": st.column_config.NumberColumn(format="%.1f"),
    }
    if with_similarity:
        table.insert(0, "Rank", products["rank"])
        table["Cosine similarity"] = products["similarity"]
        column_config["Cosine similarity"] = st.column_config.ProgressColumn(
            format="%.3f", min_value=0.0, max_value=1.0)
    else:
        table["Weight in profile"] = products["weight"]
        column_config["Weight in profile"] = st.column_config.ProgressColumn(
            format="%.2f", min_value=0.0, max_value=1.0)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config=column_config)


def pick_random_user():
    """Callback of the random button: select a random known ID in the list."""
    rng = np.random.default_rng()
    st.session_state["user_id"] = str(rng.choice(model.user_ids))


model = load_model()

st.title("Content-Based Product Recommender")
st.caption("Amazon Reviews'23 - Electronics | TF-IDF product vectors + cosine "
           f"similarity | {len(model.user_ids):,} users, "
           f"{len(model.item_ids):,} products")

# Drop-down list of every user. It is searchable, and accept_new_options
# lets the user also type an ID that is not in the list, so that an unknown
# ID can be entered and is answered with an error message below.
user_id = st.selectbox(
    "User ID", options=list(model.user_ids), index=None, key="user_id",
    accept_new_options=True,
    placeholder="Select a user ID from the list, or type one",
    help="Open the list and click a user, or type to search the list and "
         "click a match. A complete ID can also be typed and confirmed "
         "with Enter.")
left, right, _ = st.columns([1, 1.4, 4])
clicked = left.button("Recommend", type="primary", width="stretch")
right.button("Random user ID", on_click=pick_random_user, width="stretch")

if clicked:
    user_id = (user_id or "").strip()
    if not user_id:
        st.warning("Please select or enter a user ID.")
    else:
        try:
            recommendations = model.recommend(user_id, k=config.TOP_K)
        except KeyError:
            # Not a known ID. If it is part of known IDs (the user typed a
            # search text and pressed Enter), suggest them.
            matches = [u for u in model.user_ids if user_id.upper() in u][:3]
            hint = ("Did you mean: " + ", ".join(matches) + "?" if matches else
                    "Select an ID from the list, or press 'Random user ID'.")
            st.error(f"Unknown user ID: '{user_id}'. {hint}")
        except ValueError:
            st.warning("This user has no product rated "
                       f"{config.POSITIVE_THRESHOLD:g} stars or higher, so no "
                       "taste profile can be built.")
        else:
            st.subheader(f"Top {config.TOP_K} recommendations")
            display_table(recommendations, with_similarity=True)
            liked = model.profile_products(user_id)
            with st.expander(f"Products this user liked ({len(liked)}), most "
                             "recent first - the basis of the recommendations",
                             expanded=True):
                display_table(liked, with_similarity=False)
