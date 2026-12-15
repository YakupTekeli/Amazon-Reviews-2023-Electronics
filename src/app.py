"""Step 6 - Graphical user interface for the recommender (Streamlit).

The page takes a user ID, and on a button click shows the 5 products the
content-based model recommends, with their main content features. It uses
exactly the model evaluated in evaluate.py: ContentBasedRecommender with
its default settings, fitted on the training split.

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


def pick_example_user():
    """Callback of the example button: put a random known ID in the input."""
    rng = np.random.default_rng()
    st.session_state["user_id"] = str(rng.choice(model.user_ids))


model = load_model()

st.title("Content-Based Product Recommender")
st.caption("Amazon Reviews'23 - Electronics | TF-IDF product vectors + cosine "
           f"similarity | {len(model.user_ids):,} users, "
           f"{len(model.item_ids):,} products")

user_id = st.text_input("User ID", key="user_id",
                        placeholder="e.g. " + str(model.user_ids[0]))
left, right, _ = st.columns([1, 1.4, 4])
clicked = left.button("Recommend", type="primary", width="stretch")
right.button("Example user ID", on_click=pick_example_user, width="stretch")

if clicked:
    user_id = user_id.strip()
    if not user_id:
        st.warning("Please enter a user ID.")
    else:
        try:
            recommendations = model.recommend(user_id, k=config.TOP_K)
        except KeyError:
            st.error(f"Unknown user ID: '{user_id}'. Enter an ID from the "
                     "dataset, or press 'Example user ID'.")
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
