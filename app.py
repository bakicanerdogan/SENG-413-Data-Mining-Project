# Video Game Recommender GUI (Streamlit)
# First run recommender_project.ipynb. It creates item_matrix_norm.npz and recommender_data.pkl.
# Then start the GUI in the same folder with:  streamlit run app.py

import pickle
import numpy as np
import scipy.sparse as sp
import streamlit as st
from sklearn.preprocessing import normalize

st.set_page_config(page_title="Video Game Recommender", layout="wide")


# load the files saved at the end of the notebook (only once)
@st.cache_resource
def load_data():
    matrix = sp.load_npz("item_matrix_norm.npz")
    with open("recommender_data.pkl", "rb") as f:
        data = pickle.load(f)
    return matrix, data


matrix, data = load_data()
item_ids = data["item_ids"]
item_info = data["item_info"]
all_likes = data["all_likes"]
all_seen = data["all_seen"]
item_index = {asin: i for i, asin in enumerate(item_ids)}
# products with the same title and categories are treated as identical
titles = item_info["title"].fillna("").astype(str).str.lower().str.split().str.join(" ")
item_key = [t + " | " + c if t else a for t, c, a in zip(titles, item_info["categories"], item_ids)]


def recommend(user_id, k=5):
    # user profile = average TF-IDF vector of the products the user liked (rating >= 4)
    rows = [item_index[a] for a in all_likes[user_id]]
    profile = normalize(np.asarray(matrix[rows].mean(axis=0)))

    # cosine similarity between the profile and all products
    scores = np.asarray(matrix @ profile.T).ravel()

    # do not recommend products the user already reviewed
    for a in all_seen[user_id]:
        scores[item_index[a]] = -1

    # walk down the ranked list and skip identical products
    used = {item_key[item_index[a]] for a in all_seen[user_id]}
    top = []
    for i in np.argsort(-scores):
        if item_key[i] not in used:
            top.append(i)
            used.add(item_key[i])
        if len(top) == k:
            break
    result = item_info.iloc[top][["title", "main_category", "categories"]].copy()
    result.columns = ["Title", "Main category", "Categories"]
    result["Similarity"] = scores[top].round(3)
    result.index = range(1, k + 1)
    return result


st.title("Video Game Recommender")
st.write("Enter a user ID to get 5 video game recommendations.")
st.caption("Example user ID: " + list(all_likes.keys())[0])

user_id = st.text_input("User ID").strip()

if st.button("Recommend"):
    if user_id == "":
        st.warning("Please enter a user ID.")
    elif user_id not in all_likes:
        st.error("User ID not found, or this user has no products rated 4 or higher.")
    else:
        st.success("Top 5 recommendations for user " + user_id)
        st.dataframe(recommend(user_id), width="stretch")