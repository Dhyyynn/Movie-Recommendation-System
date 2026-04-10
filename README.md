# 🎬 CineMatch — Movie Recommendation System

> **BCA Final Year Project | Machine Learning | Content-Based Filtering**

---

## 📌 Project Overview

CineMatch is a movie recommendation system built using **Content-Based Filtering** and **TF-IDF Cosine Similarity**. Users select movies they like, and the system recommends similar movies based on genres, tags, director style, and ratings.

This project demonstrates the application of Machine Learning in building real-world recommendation engines similar to those used by Netflix, Amazon Prime, and Hotstar.

---

## 🎯 Objectives

- Implement a content-based movie recommendation algorithm from scratch
- Apply TF-IDF vectorization and cosine similarity to measure movie likeness
- Build an interactive web application using Streamlit
- Visualize data analytics (genre distribution, rating heatmaps, similarity matrix)
- Understand the mathematical foundation of recommendation systems

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Language | Python 3.10+ | Core development |
| ML | scikit-learn | TF-IDF, cosine similarity, normalization |
| Data | pandas, numpy | Data loading and processing |
| UI | Streamlit | Interactive web interface |
| Charts | matplotlib | Data visualizations |
| Dataset | movies.csv | 25 curated movies with metadata |

---

## 📂 Project Structure

```
movie-recommender/
│
├── app.py              # Main Streamlit web application (3 pages)
├── recommender.py      # Core ML engine
├── movies.csv          # Movie dataset (25 movies, 11 columns)
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚙️ Algorithm — Step by Step

### Step 1: Feature Engineering
Each movie's text attributes (tags, genre, director) are combined into a single **"feature soup"** string. Genre and tags are repeated to increase their weight in the model.

### Step 2: TF-IDF Vectorization
`TfidfVectorizer` from scikit-learn converts the feature strings into numerical vectors. Words that are rare across all movies but common in a specific movie receive higher scores.

```python
tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
tfidf_matrix = tfidf.fit_transform(df['features'])
# Output: sparse matrix of shape (25, 500)
```

### Step 3: Cosine Similarity
The angle between every pair of movie vectors is computed. A score of 1.0 means identical; 0.0 means completely different.

```
similarity(A, B) = (A · B) / (||A|| × ||B||)
```

### Step 4: Genre & Rating Boost
```
final_score = cosine_sim + genre_boost(0.08) + rating_norm × 0.05
```

### Step 5: Multi-Movie Aggregation
When a user likes multiple movies, their similarity rows are averaged to create a user taste profile.

---

## 🚀 How to Run

### 1. Navigate to the project folder
```bash
cd movie-recommender
```

### 2. (Optional) Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Open in browser
The app opens automatically at `http://localhost:8501`

---

## 📱 Features

### Page 1: Home & Recommendations
- Multi-select movies you like
- Filter by genre, year range, minimum rating
- Search by title, director, cast, or genre
- Instant recommendations with match percentage bars
- Browse all movies in a card grid

### Page 2: Data Analytics
- Genre distribution bar chart
- Rating distribution histogram
- Movies per decade line chart
- Top 10 highest rated movies
- Cosine similarity heatmap (12×12)
- Full raw dataset table with rating gradient

### Page 3: How It Works
- Step-by-step algorithm explanation
- Mathematical formulas
- System architecture diagram
- Tech stack table
- Limitations and future scope

---

## 📊 Dataset

The dataset (`movies.csv`) contains 25 hand-curated movies with:

| Column | Description |
|--------|-------------|
| movie_id | Unique identifier |
| title | Movie title |
| year | Release year |
| genre | Primary genre |
| director | Director name |
| cast | Main cast |
| rating | IMDb rating (0–10) |
| votes | Number of IMDb votes |
| description | Short plot summary |
| tags | Space-separated feature keywords |
| poster_color | Hex color for UI display |

---

## 🔮 Future Enhancements

1. **Collaborative Filtering** — incorporate user rating data (Matrix Factorization / SVD)
2. **Hybrid Model** — combine content-based + collaborative for higher accuracy
3. **TMDB API Integration** — fetch real movie posters and metadata
4. **User Accounts** — save preferences and improve recommendations over time
5. **Larger Dataset** — scale to MovieLens 100K (100,000+ ratings, 9,000 movies)
6. **NLP Descriptions** — use BERT embeddings on plot summaries for richer features
7. **Mood-Based Filtering** — "I want something funny and light" → NLP → genre tags

---

## 📚 References

1. Ricci, F., Rokach, L., Shapira, B. (2015). *Recommender Systems Handbook*. Springer.
2. Lops, P., de Gemmis, M., Semeraro, G. (2011). Content-based Recommender Systems: State of the Art and Trends.
3. [MovieLens Dataset](https://grouplens.org/datasets/movielens/) — GroupLens Research
4. [scikit-learn TfidfVectorizer Docs](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
5. [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👨‍💻 Author

**[Your Name]**  
BCA — 3rd Year, 6th Semester  
[Your College Name]  
[Academic Year]

---

*This project was developed as a final year BCA project demonstrating practical application of Machine Learning in building intelligent recommendation systems.*
