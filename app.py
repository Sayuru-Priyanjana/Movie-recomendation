import streamlit as st
import sys
import numpy as np
if 'numpy.core' in sys.modules:
    sys.modules['numpy._core'] = sys.modules.get('numpy.core')
    sys.modules['numpy._core.multiarray'] = sys.modules.get('numpy.core.multiarray')
else:
    import numpy.core
    sys.modules['numpy._core'] = sys.modules.get('numpy.core')
    sys.modules['numpy._core.multiarray'] = sys.modules.get('numpy.core.multiarray')
import pickle
import pandas as pd

# Basic Streamlit app configuration
st.set_page_config(page_title="Movie Recommender System", page_icon="🎬", layout="wide")

st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .stButton>button {
        background-color: #e50914;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #f40612;
        color: white;
    }
    .movie-card {
        background-color: #1e1e24;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        border-left: 5px solid #e50914;
        transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
        height: 100%;
        display: flex;
        flex-direction: column;
    }
    .movie-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.5);
    }
    .movie-title {
        font-size: 1.4rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 8px;
    }
    .movie-genres {
        font-size: 0.85rem;
        color: #e50914;
        font-weight: bold;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .movie-overview {
        font-size: 0.95rem;
        color: #cccccc;
        margin-bottom: 15px;
        line-height: 1.5;
        flex-grow: 1;
    }
    .movie-cast {
        font-size: 0.85rem;
        color: #a0a0a0;
        margin-bottom: 15px;
        font-style: italic;
    }
    .movie-footer {
        margin-top: auto;
    }
    .movie-accuracy {
        font-size: 0.9rem;
        color: #ffffff;
        font-weight: bold;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .progress-bar {
        background-color: #333;
        border-radius: 5px;
        height: 6px;
        margin-top: 8px;
        overflow: hidden;
    }
    .progress-fill {
        background-color: #e50914;
        height: 100%;
    }
    .movie-btn {
        display: block;
        background-color: #2b2b2b;
        color: #ffffff;
        text-decoration: none;
        padding: 10px 15px;
        border-radius: 5px;
        font-weight: bold;
        font-size: 0.9rem;
        transition: background-color 0.2s;
        margin-top: 15px;
        text-align: center;
        width: 100%;
        box-sizing: border-box;
    }
    .movie-btn:hover {
        background-color: #e50914;
        color: #ffffff;
        text-decoration: none;
    }
</style>
""", unsafe_allow_html=True)

st.title("🍿 Interactive Movie Recommender")
st.write("Enter a movie you like, and we'll recommend 10 similar movies!")

@st.cache_resource
def load_data():
    movies_data = pickle.load(open('MatrixModels\movie_list.pkl', 'rb'))
    if not isinstance(movies_data, pd.DataFrame):
        movies_data = pd.DataFrame(movies_data)
    similarity_data = pickle.load(open('MatrixModels\similarity_svd.pkl', 'rb'))
    return movies_data, similarity_data

try:
    movies, similarity = load_data()
    
    # Check if 'title' column exists, otherwise guess it
    if 'title' in movies.columns:
        title_col = 'title'
    elif 'original_title' in movies.columns:
        title_col = 'original_title'
    elif 'Movie_Title' in movies.columns:
        title_col = 'Movie_Title'
    elif 'name' in movies.columns:
        title_col = 'name'
    else:
        # Fallback to the first column mostly likely as string
        title_col = movies.columns[0]
        for col in movies.columns:
            if movies[col].dtype == object:
                title_col = col
                break

    movie_titles = movies[title_col].values

    selected_movie_name = st.selectbox(
        "Search or select a movie:",
        movie_titles
    )

    def recommend(movie):
        # find index
        movie_index = movies[movies[title_col] == movie].index[0]
        distances = similarity[movie_index]
        # sort distances
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:11]
        
        recommended_movies = []
        for i in movies_list:
            row = movies.iloc[i[0]]
            score = i[1] * 100 # similarity score mapped to percentage
            
            # Format overview
            overview_data = row.get('overview', [])
            if isinstance(overview_data, list):
                overview = " ".join(overview_data[:30]) + ("..." if len(overview_data) > 30 else "")
            else:
                overview = str(overview_data)[:150] + "..."

            # Format genres
            genres_data = row.get('genres', [])
            if isinstance(genres_data, list):
                genres = ", ".join(genres_data[:4])
            else:
                genres = str(genres_data)

            # Format cast
            cast_data = row.get('cast', [])
            if isinstance(cast_data, list):
                cast_str = ", ".join(cast_data[:3])
            else:
                cast_str = str(cast_data)
                
            # Get movie_id for URL
            movie_id = row.get('movie_id', '')
            tmdb_url = f"https://www.themoviedb.org/movie/{movie_id}" if pd.notnull(movie_id) else "#"

            recommended_movies.append({
                'title': row[title_col],
                'overview': overview,
                'genres': genres,
                'cast': cast_str,
                'score': score,
                'url': tmdb_url
            })
        return recommended_movies

    if st.button('🎯 Show Recommendations'):
        with st.spinner("Finding best matches..."):
            recommendations = recommend(selected_movie_name)
            
            st.subheader(f"Top 10 Recommendations if you like '{selected_movie_name}':")
            cols = st.columns(2)
            for idx, item in enumerate(recommendations):
                col = cols[idx % 2]
                with col:
                    card_html = f'''
                    <div class="movie-card">
                        <div class="movie-title">{item['title']}</div>
                        <div class="movie-genres">{item['genres']}</div>
                        <div class="movie-overview">{item['overview']}</div>
                        <div class="movie-cast">Starring: {item['cast']}</div>
                        <div class="movie-footer">
                            <div class="movie-accuracy">
                                <span>Match Quality</span> 
                                <span>{item['score']:.1f}%</span>
                            </div>
                            <div class="progress-bar">
                                <div class="progress-fill" style="width: {item['score']}%;"></div>
                            </div>
                            <a href="{item['url']}" target="_blank" class="movie-btn">🍿 View on TMDB</a>
                        </div>
                    </div>
                    '''
                    st.markdown(card_html, unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error loading the application models: {e}")
    st.write("Ensure your project contains: `movie_list.pkl` and `similarity.pkl` and is loaded correctly.")
