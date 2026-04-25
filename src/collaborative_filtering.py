import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class UserBasedCF:
    def __init__(self, n_similar_users=20):
        self.n_similar_users = n_similar_users
        self.matrix = None
        self.similarity_matrix = None

    def fit(self, user_item_matrix):
        self.matrix = user_item_matrix
        filled = user_item_matrix.fillna(0)
        sim = cosine_similarity(filled)
        self.similarity_matrix = pd.DataFrame(
            sim,
            index=user_item_matrix.index,
            columns=user_item_matrix.index
        )

    def recommend(self, user_id, n_recommendations=10):
        if user_id not in self.matrix.index:
            return []
        sim_scores = self.similarity_matrix[user_id].drop(user_id)
        top_users = sim_scores.nlargest(self.n_similar_users).index
        rated_by_user = self.matrix.loc[user_id].dropna().index
        recommendations = {}
        for similar_user in top_users:
            weight = self.similarity_matrix.loc[user_id, similar_user]
            similar_user_ratings = self.matrix.loc[similar_user].dropna()
            unseen = similar_user_ratings.drop(index=rated_by_user, errors='ignore')
            for movie_id, rating in unseen.items():
                if movie_id not in recommendations:
                    recommendations[movie_id] = {'score': 0, 'weight_sum': 0}
                recommendations[movie_id]['score'] += weight * rating
                recommendations[movie_id]['weight_sum'] += weight
        scored = {
            movie: data['score'] / data['weight_sum']
            for movie, data in recommendations.items()
            if data['weight_sum'] > 0
        }
        return sorted(scored.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]


class ItemBasedCF:
    def __init__(self):
        self.matrix = None
        self.item_similarity = None

    def fit(self, user_item_matrix):
        self.matrix = user_item_matrix
        filled = user_item_matrix.fillna(0).T
        sim = cosine_similarity(filled)
        self.item_similarity = pd.DataFrame(
            sim,
            index=user_item_matrix.columns,
            columns=user_item_matrix.columns
        )

    def recommend(self, user_id, n_recommendations=10):
        if user_id not in self.matrix.index:
            return []
        user_ratings = self.matrix.loc[user_id].dropna()
        scores = {}
        for rated_movie, user_rating in user_ratings.items():
            similar_movies = self.item_similarity[rated_movie].drop(rated_movie)
            for movie_id, sim_score in similar_movies.items():
                if movie_id in user_ratings.index:
                    continue
                if movie_id not in scores:
                    scores[movie_id] = {'score': 0, 'sim_sum': 0}
                scores[movie_id]['score'] += sim_score * user_rating
                scores[movie_id]['sim_sum'] += abs(sim_score)
        result = {
            m: d['score'] / d['sim_sum']
            for m, d in scores.items()
            if d['sim_sum'] > 0
        }
        return sorted(result.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]