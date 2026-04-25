import pandas as pd

def load_data():
    ratings = pd.read_csv(
        'data/ml-100k/u.data',
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    )
    movies = pd.read_csv(
        'data/ml-100k/u.item',
        sep='|',
        encoding='latin-1',
        usecols=[0, 1],
        names=['movie_id', 'title']
    )
    return ratings, movies

def build_user_item_matrix(ratings):
    matrix = ratings.pivot_table(
        index='user_id',
        columns='movie_id',
        values='rating'
    )
    return matrix

if __name__ == '__main__':
    ratings, movies = load_data()
    matrix = build_user_item_matrix(ratings)
    print(f"Ratings: {ratings.shape}")
    print(f"Matrix:  {matrix.shape}")
    print(ratings.head())