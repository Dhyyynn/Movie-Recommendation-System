"""
app.py
======
Main Streamlit application for the Movie Recommendation System.
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from recommender import load_data, build_similarity_matrix, get_recommendations, search_movies, get_stats

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 { font-family: 'DM Serif Display', serif; }

    .main { background-color: #0e0e14; }
    .block-container { padding-top: 2rem; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2d2d4e;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #e8b4b8;
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }

    .movie-card {
        background: #1a1a2e;
        border: 1px solid #2d2d4e;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s;
    }
    .movie-card:hover { border-color: #e8b4b8; }

    .match-badge {
        display: inline-block;
        background: #e8b4b8;
        color: #1a1a2e;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
    }

    .genre-tag {
        display: inline-block;
        background: #2d2d4e;
        color: #a0a0c0;
        font-size: 0.75rem;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-right: 0.3rem;
    }

    .stButton > button {
        background: #e8b4b8 !important;
        color: #1a1a2e !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    .stMultiSelect > div > div {
        background: #1a1a2e !important;
        border: 1px solid #2d2d4e !important;
        border-radius: 8px !important;
    }

    .liked-pill {
        display: inline-block;
        background: #2d2d4e;
        color: #e8b4b8;
        border: 1px solid #e8b4b8;
        border-radius: 999px;
        padding: 0.2rem 0.8rem;
        font-size: 0.85rem;
        margin: 0.2rem;
    }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Load data (cached)
# ─────────────────────────────────────────
@st.cache_data
def load_all():
    df = load_data("movies.csv")
    sim_matrix, tfidf_matrix, tfidf = build_similarity_matrix(df)
    stats = get_stats(df)
    return df, sim_matrix, stats

df, sim_matrix, stats = load_all()


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 CineMatch")
    st.markdown("*Content-based Movie Recommender*")
    st.divider()

    st.markdown("### Navigation")
    page = st.radio("", ["🏠 Home & Recommendations", "📊 Data Analytics", "📖 How It Works"], label_visibility="collapsed")

    st.divider()

    st.markdown("### Dataset Stats")
    st.metric("Total Movies", stats["total_movies"])
    st.metric("Genres", stats["genres"])
    st.metric("Avg IMDb Rating", stats["avg_rating"])
    st.metric("Top Rated", stats["top_rated"])

    st.divider()
    st.markdown("<small style='color:#666'>BCA Final Year Project<br>Machine Learning — Content-Based Filtering</small>", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# PAGE 1: Home & Recommendations
# ═══════════════════════════════════════════
if page == "🏠 Home & Recommendations":

    st.markdown("# 🎬 CineMatch")
    st.markdown("#### Tell us what you love. We'll find what to watch next.")
    st.divider()

    # ── Filter options ─────────────────────
    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        genre_filter = st.multiselect("Filter by Genre", options=sorted(df["genre"].unique()), default=[])
    with col_f2:
        year_filter = st.slider("Year Range", int(df["year"].min()), int(df["year"].max()), (1994, 2023))
    with col_f3:
        min_rating = st.number_input("Min Rating", 0.0, 10.0, 7.0, step=0.1)

    # Apply filters to browse list
    filtered_df = df.copy()
    if genre_filter:
        filtered_df = filtered_df[filtered_df["genre"].isin(genre_filter)]
    filtered_df = filtered_df[
        (filtered_df["year"] >= year_filter[0]) &
        (filtered_df["year"] <= year_filter[1]) &
        (filtered_df["rating"] >= min_rating)
    ]

    # ── Movie selection ────────────────────
    st.markdown("### 👍 Select movies you like")
    liked = st.multiselect(
        "Search and select movies you've enjoyed:",
        options=df["title"].tolist(),
        default=[],
        placeholder="Type to search movies..."
    )

    if liked:
        st.markdown("**Your selections:**")
        pills_html = "".join([f'<span class="liked-pill">♥ {m}</span>' for m in liked])
        st.markdown(pills_html, unsafe_allow_html=True)
        st.markdown("")

    # ── Recommendations ────────────────────
    if st.button("✨ Get Recommendations", use_container_width=True):
        if not liked:
            st.warning("Please select at least one movie you like!")
        else:
            with st.spinner("Computing similarity scores..."):
                recs, not_found = get_recommendations(liked, df, sim_matrix, top_n=8)

            if not_found:
                st.error(f"Could not find: {', '.join(not_found)}")

            if not recs.empty:
                st.markdown("---")
                st.markdown(f"### 🎯 Recommended because you liked: {', '.join(liked)}")
                st.markdown(f"*Using TF-IDF cosine similarity + genre boost + rating normalization*")
                st.markdown("")

                for i, (_, row) in enumerate(recs.iterrows()):
                    match = min(int(row["match_percent"] * 3 + 10), 98)  # normalize for display

                    stars = "⭐" * int(row["rating"] / 2)
                    col1, col2 = st.columns([3, 1])

                    with col1:
                        st.markdown(f"""
                        <div class="movie-card">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                                <span style="font-size:1.1rem; font-weight:600; color:#eee;">#{i+1} {row['title']}</span>
                                <span class="match-badge">{match}% match</span>
                            </div>
                            <div style="margin-bottom:0.5rem;">
                                <span class="genre-tag">{row['genre']}</span>
                                <span class="genre-tag">{row['year']}</span>
                                <span style="color:#e8b4b8; font-size:0.85rem;">{stars} {row['rating']}/10</span>
                            </div>
                            <div style="color:#999; font-size:0.85rem; line-height:1.5;">{row['description']}</div>
                            <div style="margin-top:0.5rem; color:#666; font-size:0.78rem;">Director: {row['director']} · Cast: {row['cast'][:60]}...</div>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        # Mini similarity bar chart
                        fig, ax = plt.subplots(figsize=(2, 1.2))
                        fig.patch.set_facecolor('#1a1a2e')
                        ax.set_facecolor('#1a1a2e')
                        bar = ax.barh(["Match"], [match], color='#e8b4b8', height=0.5)
                        ax.barh(["Match"], [100], color='#2d2d4e', height=0.5)
                        ax.set_xlim(0, 100)
                        ax.axis('off')
                        ax.text(match / 2, 0, f"{match}%", ha='center', va='center',
                                color='#1a1a2e', fontsize=10, fontweight='bold')
                        plt.tight_layout(pad=0)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()

    # ── Browse all ─────────────────────────
    st.divider()
    st.markdown(f"### 🎞️ Browse Movies ({len(filtered_df)} found)")

    search = st.text_input("🔍 Search by title, genre, director, cast...", "")
    if search:
        filtered_df = search_movies(search, filtered_df)

    cols = st.columns(4)
    for i, (_, row) in enumerate(filtered_df.iterrows()):
        with cols[i % 4]:
            stars = int(row["rating"] / 2)
            st.markdown(f"""
            <div class="movie-card" style="text-align:center; padding:1rem;">
                <div style="font-size:2.5rem; margin-bottom:0.5rem;">🎬</div>
                <div style="font-weight:600; color:#eee; font-size:0.9rem; margin-bottom:0.3rem;">{row['title']}</div>
                <div style="color:#888; font-size:0.78rem;">{row['year']} · {row['genre']}</div>
                <div style="color:#e8b4b8; font-size:0.85rem; margin-top:0.3rem;">{"⭐" * stars} {row['rating']}</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
# PAGE 2: Data Analytics
# ═══════════════════════════════════════════
elif page == "📊 Data Analytics":

    st.markdown("# 📊 Dataset Analytics")
    st.markdown("Exploratory Data Analysis of the movie dataset used for training.")
    st.divider()

    # ── Metric row ─────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Movies", stats["total_movies"])
    m2.metric("Unique Genres", stats["genres"])
    m3.metric("Avg Rating", stats["avg_rating"])
    m4.metric("Year Range", stats["year_range"])

    st.markdown("")

    # ── Charts row 1 ───────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Genre Distribution")
        genre_counts = df["genre"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#1a1a2e')
        ax.set_facecolor('#1a1a2e')
        colors = ['#e8b4b8', '#c4a0a4', '#a08c90', '#7c787c', '#585468', '#343054', '#b0b0d0', '#9090b0']
        bars = ax.barh(genre_counts.index, genre_counts.values, color=colors[:len(genre_counts)])
        ax.set_xlabel("Number of Movies", color='#888')
        ax.tick_params(colors='#aaa')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine in ['left', 'bottom']:
            ax.spines[spine].set_color('#2d2d4e')
        for bar, val in zip(bars, genre_counts.values):
            ax.text(val + 0.1, bar.get_y() + bar.get_height()/2, str(val),
                    va='center', color='#aaa', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### Rating Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#1a1a2e')
        ax.set_facecolor('#1a1a2e')
        ax.hist(df["rating"], bins=10, color='#e8b4b8', edgecolor='#1a1a2e', alpha=0.9)
        ax.axvline(df["rating"].mean(), color='#a08c90', linestyle='--', linewidth=1.5, label=f'Mean: {df["rating"].mean():.1f}')
        ax.set_xlabel("IMDb Rating", color='#888')
        ax.set_ylabel("Count", color='#888')
        ax.legend(facecolor='#2d2d4e', edgecolor='none', labelcolor='#aaa')
        ax.tick_params(colors='#aaa')
        for spine in ax.spines.values():
            spine.set_color('#2d2d4e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Charts row 2 ───────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Movies per Decade")
        df["decade"] = (df["year"] // 10) * 10
        decade_counts = df["decade"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#1a1a2e')
        ax.set_facecolor('#1a1a2e')
        ax.plot(decade_counts.index.astype(str) + "s", decade_counts.values,
                color='#e8b4b8', marker='o', linewidth=2, markersize=8)
        ax.fill_between(range(len(decade_counts)), decade_counts.values,
                        alpha=0.15, color='#e8b4b8')
        ax.set_ylabel("Count", color='#888')
        ax.tick_params(colors='#aaa')
        for spine in ax.spines.values():
            spine.set_color('#2d2d4e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.markdown("#### Top 10 Highest Rated")
        top10 = df.nlargest(10, "rating")[["title", "rating"]].reset_index(drop=True)
        top10["short_title"] = top10["title"].apply(lambda x: x[:20] + "..." if len(x) > 20 else x)
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor('#1a1a2e')
        ax.set_facecolor('#1a1a2e')
        shades = np.linspace(0.4, 1.0, len(top10))
        colors_top = [(shade * 0.91, shade * 0.71, shade * 0.72) for shade in shades[::-1]]
        bars = ax.barh(top10["short_title"][::-1], top10["rating"][::-1], color=colors_top)
        ax.set_xlim(7, 10)
        ax.set_xlabel("Rating", color='#888')
        ax.tick_params(colors='#aaa', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#2d2d4e')
        for bar, val in zip(bars, top10["rating"][::-1]):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f"{val}",
                    va='center', color='#aaa', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Similarity heatmap ──────────────────
    st.markdown("#### 🔥 Cosine Similarity Heatmap (Top 12 Movies)")
    st.markdown("*Shows how similar each pair of movies is based on their feature vectors*")

    subset_idx = df.nlargest(12, "votes").index.tolist()
    subset_labels = [df.loc[i, "title"][:15] for i in subset_idx]
    heat_data = np.array([[sim_matrix[i][j] for j in subset_idx] for i in subset_idx])

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    im = ax.imshow(heat_data, cmap='RdPu', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(subset_labels)))
    ax.set_yticks(range(len(subset_labels)))
    ax.set_xticklabels(subset_labels, rotation=45, ha='right', color='#aaa', fontsize=8)
    ax.set_yticklabels(subset_labels, color='#aaa', fontsize=8)
    for i in range(len(subset_idx)):
        for j in range(len(subset_idx)):
            val = heat_data[i][j]
            color = 'white' if val > 0.5 else '#888'
            ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=7, color=color)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors='#aaa')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Raw data ────────────────────────────
    st.markdown("#### 📋 Dataset Preview")
    st.dataframe(
        df[["title", "year", "genre", "director", "rating", "votes", "tags"]].style.background_gradient(
            subset=["rating"], cmap="RdPu"
        ),
        use_container_width=True
    )


# ═══════════════════════════════════════════
# PAGE 3: How It Works
# ═══════════════════════════════════════════
elif page == "📖 How It Works":

    st.markdown("# 📖 How CineMatch Works")
    st.markdown("A complete explanation of the machine learning pipeline.")
    st.divider()

    st.markdown("""
    ## 1. Content-Based Filtering

    CineMatch uses **Content-Based Filtering** — one of the two main recommendation system paradigms.

    > *"Find movies that are similar to what you already like, based on their attributes."*

    Unlike collaborative filtering (Netflix-style, requires thousands of users), content-based filtering works with **just the movie metadata**.

    ---

    ## 2. Feature Engineering

    Each movie is described by a **"feature soup"** — a combined string of:
    - 🏷️ Tags (e.g., `mind-bending heist dreams thriller`)
    - 🎭 Genre (doubled for higher weight)
    - 🎬 Director name
    - 🔁 Tags (repeated = extra weight)

    **Example for Inception:**
    ```
    mind-bending heist dreams thriller action surreal psychology
    sci-fi christophernolan sci-fi
    mind-bending heist dreams thriller action surreal psychology
    ```

    ---

    ## 3. TF-IDF Vectorization

    `TfidfVectorizer` converts each movie's feature string into a **numerical vector**.

    - **TF** (Term Frequency): How often a word appears in this movie's features
    - **IDF** (Inverse Document Frequency): How rare the word is across ALL movies
    - Result: Rare but important words like `mind-bending` get higher weight than common words

    ```python
    tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df['features'])
    # Shape: (25 movies × 500 features)
    ```

    ---

    ## 4. Cosine Similarity

    For every pair of movies, we compute the **cosine similarity** between their TF-IDF vectors.

    ```
    cos(θ) = (A · B) / (||A|| × ||B||)
    ```

    - **1.0** = identical features
    - **0.0** = completely different
    - Result: a 25×25 similarity matrix

    ---

    ## 5. Final Scoring Formula

    ```
    final_score = cosine_similarity + genre_boost + rating_boost
                = base_score        + 0.08 (if same genre)  + rating × 0.05
    ```

    This ensures highly-rated movies in the same genre rank higher.

    ---

    ## 6. User Profile (Multiple Likes)

    If you like multiple movies, we **average** their similarity rows:

    ```python
    avg_scores = np.mean(similarity_matrix[liked_indices], axis=0)
    ```

    This creates a *user taste profile* — a blend of all the things you enjoy.
    """)

    # System architecture diagram
    st.markdown("---")
    st.markdown("## System Architecture")

    fig, ax = plt.subplots(figsize=(12, 3))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis('off')

    steps = [
        ("movies.csv\nDataset", 0.7, "#e8b4b8", "#1a1a2e"),
        ("Feature\nEngineering", 2.5, "#c4a0a4", "#1a1a2e"),
        ("TF-IDF\nVectorizer", 4.3, "#a08c90", "#1a1a2e"),
        ("Cosine\nSimilarity", 6.1, "#7c787c", "#eee"),
        ("Score\nBoost", 7.9, "#585468", "#eee"),
        ("Top-N\nResults", 9.7, "#e8b4b8", "#1a1a2e"),
    ]

    for label, x, bg, fg in steps:
        rect = mpatches.FancyBboxPatch((x - 0.6, 0.8), 1.2, 1.4,
                                        boxstyle="round,pad=0.1",
                                        facecolor=bg, edgecolor='none')
        ax.add_patch(rect)
        ax.text(x, 1.5, label, ha='center', va='center',
                fontsize=9, color=fg, fontweight='bold')

    # Arrows
    for i in range(len(steps) - 1):
        x1 = steps[i][1] + 0.6
        x2 = steps[i+1][1] - 0.6
        ax.annotate("", xy=(x2, 1.5), xytext=(x1, 1.5),
                    arrowprops=dict(arrowstyle="->", color='#555', lw=1.5))

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("""
    ---
    ## Tech Stack

    | Component | Technology |
    |-----------|-----------|
    | Language | Python 3.10+ |
    | ML Library | scikit-learn |
    | Data | pandas, numpy |
    | Visualization | matplotlib |
    | Web UI | Streamlit |
    | Dataset | Custom CSV (MovieLens-inspired) |

    ---
    ## Limitations & Future Work

    - 📦 Small dataset (25 movies) — scale to MovieLens 100K+ for production
    - 👤 No user accounts — add collaborative filtering for personalization
    - 🖼️ No real posters — integrate TMDB API for images
    - ⭐ No user ratings — collect feedback to improve recommendations over time
    """)
