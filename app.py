import streamlit as st
import pandas as pd
from src.data_loader import load_data, build_user_item_matrix
from src.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.svd_model import SVDRecommender

st.title("Movie Recommendation System")

@st.cache_data
def load_and_train():
    ratings, movies = load_data()
    matrix = build_user_item_matrix(ratings)

    ub = UserBasedCF()
    ub.fit(matrix)

    ib = ItemBasedCF()
    ib.fit(matrix)

    svd = SVDRecommender()
    svd.fit(ratings)

    return ratings, movies, matrix, ub, ib, svd

ratings, movies, matrix, ub_model, ib_model, svd_model = load_and_train()

# Sidebar
user_id = st.sidebar.number_input("Enter User ID", min_value=1, max_value=943, value=1)
method  = st.sidebar.selectbox("Method", ["SVD", "User-Based CF", "Item-Based CF"])
n       = st.sidebar.slider("Number of recommendations", 5, 20, 10)

# Show what user has already watched
st.subheader(f"User {user_id} — movies already rated")
user_rated = ratings[ratings['user_id'] == user_id].merge(movies, on='movie_id')
st.dataframe(user_rated[['title','rating']].sort_values('rating', ascending=False).head(10))

# Get recommendations
st.subheader("Recommendations")
rated_ids  = user_rated['movie_id'].tolist()
all_ids    = ratings['movie_id'].unique().tolist()

if method == "SVD":
    recs = svd_model.recommend(user_id, all_ids, rated_ids, n=n)
elif method == "User-Based CF":
    recs = ub_model.recommend(user_id, n_recommendations=n)
else:
    recs = ib_model.recommend(user_id, n_recommendations=n)

rec_df = pd.DataFrame(recs, columns=['movie_id','predicted_rating'])
rec_df = rec_df.merge(movies, on='movie_id')
rec_df['predicted_rating'] = rec_df['predicted_rating'].round(2)
st.dataframe(rec_df[['title','predicted_rating']])