"""
recommender.py
==============
Core ML engine for the Movie Recommendation System.

Techniques used:
  1. Content-Based Filtering  — TF-IDF on tags + cosine similarity
  2. Genre Boost              — same-genre movies get a bonus score
  3. Rating Normalization     — IMDb ratings scaled to 0-1 influence final score
  4. User Profile Aggregation — if multiple movies liked, combine their vectors

Author : BCA Final Year Project
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────
# 1. Load & preprocess dataset
# ─────────────────────────────────────────

def load_data(path="movies.csv"):
    """Load movie dataset and preprocess for ML pipeline."""
    df = pd.read_csv(path)

    # Combine tags + genre + director into a single feature string
    # This is called "feature soup" — a common trick in content-based filtering
    df["features"] = (
        df["tags"] + " " +
        df["genre"].str.lower() + " " +
        df["director"].str.lower().str.replace(" ", "") + " " +
        df["genre"].str.lower() + " " +   # genre repeated twice = higher weight
        df["tags"]                          # tags repeated twice = higher weight
    )

    return df


# ─────────────────────────────────────────
# 2. Build TF-IDF similarity matrix
# ─────────────────────────────────────────

def build_similarity_matrix(df):
    """
    Convert movie features into TF-IDF vectors and compute cosine similarity.

    TF-IDF: words that are rare across all movies but common in a specific movie
            get higher weight — makes features like 'mind-bending' more meaningful
            than generic words.

    Cosine Similarity: measures the angle between two vectors.
            Score of 1.0 = identical, 0.0 = completely different.
    """
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),    # include bigrams e.g. "mind bending"
        min_df=1,
        max_features=500
    )

    tfidf_matrix = tfidf.fit_transform(df["features"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return similarity_matrix, tfidf_matrix, tfidf


# ─────────────────────────────────────────
# 3. Core recommendation function
# ─────────────────────────────────────────

def get_recommendations(liked_titles, df, similarity_matrix, top_n=8):
    """
    Given a list of liked movie titles, return the top N recommendations.

    Algorithm:
      Step 1 - Find the TF-IDF row index for each liked movie
      Step 2 - Average their similarity scores (user profile vector)
      Step 3 - Add genre boost: +0.1 if a candidate shares any genre with liked movies
      Step 4 - Add rating factor: normalize IMDb ratings and blend in (10% weight)
      Step 5 - Sort candidates, exclude already-liked movies, return top N
    """

    # ── Step 1: Get indices for liked movies ──────────────────
    liked_indices = []
    not_found = []

    for title in liked_titles:
        matches = df[df["title"].str.lower() == title.lower()]
        if not matches.empty:
            liked_indices.append(matches.index[0])
        else:
            not_found.append(title)

    if not liked_indices:
        return pd.DataFrame(), not_found

    # ── Step 2: Average similarity scores (user profile) ─────
    score_matrix = similarity_matrix[liked_indices]      # shape: (n_liked, n_movies)
    avg_scores = np.mean(score_matrix, axis=0)           # shape: (n_movies,)

    # ── Step 3: Genre boost ───────────────────────────────────
    liked_genres = set(df.loc[liked_indices, "genre"].str.lower().tolist())
    genre_boost = df["genre"].str.lower().apply(
        lambda g: 0.08 if g in liked_genres else 0.0
    ).values

    # ── Step 4: Rating normalization ─────────────────────────
    scaler = MinMaxScaler()
    ratings_norm = scaler.fit_transform(df[["rating"]]).flatten()
    rating_boost = ratings_norm * 0.05    # 5% weight

    # ── Step 5: Final score = base similarity + genre + rating ─
    final_scores = avg_scores + genre_boost + rating_boost

    # Build result dataframe
    results = df.copy()
    results["similarity_score"] = avg_scores
    results["final_score"] = final_scores
    results["match_percent"] = (avg_scores * 100).round(1)

    # Exclude liked movies
    results = results[~results.index.isin(liked_indices)]

    # Sort and return top N
    results = results.sort_values("final_score", ascending=False).head(top_n)

    return results, not_found


# ─────────────────────────────────────────
# 4. Search / autocomplete helper
# ─────────────────────────────────────────

def search_movies(query, df, limit=8):
    """Fuzzy search by title, genre, director, or cast."""
    query_lower = query.lower()
    mask = (
        df["title"].str.lower().str.contains(query_lower, na=False) |
        df["genre"].str.lower().str.contains(query_lower, na=False) |
        df["director"].str.lower().str.contains(query_lower, na=False) |
        df["cast"].str.lower().str.contains(query_lower, na=False) |
        df["tags"].str.lower().str.contains(query_lower, na=False)
    )
    return df[mask].head(limit)


# ─────────────────────────────────────────
# 5. Statistics helper (for dashboard)
# ─────────────────────────────────────────

def get_stats(df):
    """Return summary statistics about the dataset."""
    return {
        "total_movies": len(df),
        "genres": df["genre"].nunique(),
        "avg_rating": round(df["rating"].mean(), 2),
        "top_rated": df.loc[df["rating"].idxmax(), "title"],
        "genre_counts": df["genre"].value_counts().to_dict(),
        "year_range": f"{df['year'].min()} – {df['year'].max()}"
    }


# ─────────────────────────────────────────
# 6. Quick test (run: python recommender.py)
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data...")
    df = load_data()
    sim_matrix, _, _ = build_similarity_matrix(df)

    test_likes = ["Inception", "The Prestige"]
    recs, _ = get_recommendations(test_likes, df, sim_matrix, top_n=5)

    print(f"\nBecause you liked: {test_likes}")
    print("─" * 50)
    for _, row in recs.iterrows():
        print(f"  {row['title']} ({row['year']}) — {row['match_percent']}% match")

    print("\nStats:", get_stats(df))
