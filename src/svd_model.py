from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
import pandas as pd

class SVDRecommender:
    def __init__(self):
        # SVD finds hidden patterns (like genre taste) in the rating matrix
        self.model = SVD(n_factors=100, n_epochs=20)
        self.testset = None

    def fit(self, ratings_df):
        # Tell Surprise ratings are between 1 and 5
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            ratings_df[['user_id', 'movie_id', 'rating']], reader
        )
        # 80% train, 20% test
        trainset, self.testset = train_test_split(data, test_size=0.2, random_state=42)
        print("Training SVD...")
        self.model.fit(trainset)
        print("Done!")

    def recommend(self, user_id, all_movie_ids, rated_movie_ids, n=10):
        # Predict ratings for every movie the user hasn't seen
        unseen = [m for m in all_movie_ids if m not in rated_movie_ids]
        predictions = [
            (movie_id, self.model.predict(user_id, movie_id).est)
            for movie_id in unseen
        ]
        # Return top-N highest predicted ratings
        return sorted(predictions, key=lambda x: x[1], reverse=True)[:n]