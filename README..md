# Movie Recommendation System

A end-to-end machine learning project that recommends movies to users using three different approaches — User-Based Collaborative Filtering, Item-Based Collaborative Filtering, and SVD Matrix Factorization — with a live Streamlit UI.

---

## Demo

> Select any User ID (1–943), choose a recommendation method, and get personalised movie recommendations instantly.

---

## Project Structure

```
movie-recommender/
│
├── data/
│   └── ml-100k/           ← MovieLens 100K dataset
├── src/
│   ├── data_loader.py     ← Load ratings + build user-item matrix
│   ├── collaborative_filtering.py  ← User-based & Item-based CF
│   ├── svd_model.py       ← SVD matrix factorization model
│   └── evaluation.py      ← RMSE, MAE metrics
├── app.py                 ← Streamlit web app
├── requirements.txt
└── README.md
```

---

## Dataset

**MovieLens 100K** — provided by GroupLens Research

| Property | Value |
|----------|-------|
| Ratings  | 100,000 |
| Users    | 943 |
| Movies   | 1,682 |
| Rating scale | 1 to 5 |
| Sparsity | ~93% (most users haven't rated most movies) |

Download: https://files.grouplens.org/datasets/movielens/ml-100k.zip

---

## Models Implemented

### 1. User-Based Collaborative Filtering
- Finds users similar to the target user using **cosine similarity**
- Recommends movies that similar users liked but the target user hasn't seen
- Logic: *"Users who rated movies like you also liked these..."*

### 2. Item-Based Collaborative Filtering
- Finds movies similar to what the user already rated highly
- Uses **item-item cosine similarity** on the transposed matrix
- Logic: *"Because you liked Titanic, you might like..."*

### 3. SVD — Matrix Factorization
- Decomposes the full user-item rating matrix into latent factors
- Learns hidden patterns like genre preferences and movie popularity
- Most accurate of the three methods
- Logic: *"Based on hidden patterns in all 100,000 ratings..."*

---

## Evaluation

| Metric | Value |
|--------|-------|
| RMSE   | ~0.93 |
| MAE    | ~0.74 |

- **RMSE** (Root Mean Squared Error) — average prediction error in rating units
- **MAE** (Mean Absolute Error) — average absolute difference between predicted and actual rating

Lower is better. SVD achieves RMSE ~0.93, meaning predictions are off by less than 1 star on average.

---

## Setup & Run

### 1. Create environment
```bash
conda create -n recommender python=3.11
conda activate recommender
conda install -c conda-forge scikit-surprise
pip install pandas numpy scikit-learn streamlit matplotlib seaborn
```

### 2. Download dataset
```bash
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip -d data/
```

### 3. Run the app
```bash
streamlit run app.py
```

---

## Key ML Concepts Covered

- Collaborative Filtering (User-based & Item-based)
- Cosine Similarity for user/item similarity measurement
- SVD Matrix Factorization (latent factor model)
- Sparse matrix handling
- Train-test split and model evaluation (RMSE, MAE)
- Streamlit for ML model deployment

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| Pandas | Data loading and matrix operations |
| Scikit-learn | Cosine similarity computation |
| Scikit-surprise | SVD model training and evaluation |
| Streamlit | Web UI for live recommendations |

---

## What I Learned

- How recommendation systems work at a fundamental level
- The difference between memory-based (CF) and model-based (SVD) approaches
- Why sparsity is the core challenge in recommendation systems
- How matrix factorization discovers hidden user preferences
- End-to-end ML project structure from data loading to deployment

---

## Author

Built as a portfolio project to demonstrate end-to-end ML skills in recommendation systems.
