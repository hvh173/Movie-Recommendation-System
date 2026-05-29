from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)
DATA_PATH = "data_movies_cleaned1.csv"

# load data
try:
    data_movies_ok = pd.read_csv(DATA_PATH)
    cols_drop = ['adult', 'backdrop_path', 'tagline', 'original_title', 'homepage', 'imdb_id', 'id']
    data_movies_ok = data_movies_ok.drop(columns=[c for c in cols_drop if c in data_movies_ok.columns])
    
    data_movies_ok['overview'] = data_movies_ok['overview'].fillna('').str.strip()
    data_movies_ok = data_movies_ok[~data_movies_ok['overview'].isin(['', 'No description found'])].reset_index(drop=True)
    
    C = data_movies_ok['vote_average'].mean()
    m = data_movies_ok['vote_count'].quantile(0.9)

    def weighted_rating(x, m=m, C=C):
        v = x['vote_count']
        R = x['vote_average']
        return (v/(v+m) * R) + (m/(v+m) * C)
    
    # Vector hóa 
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    overview_tfidf = tfidf.fit_transform(data_movies_ok['overview'])
    mlb = MultiLabelBinarizer()
    genres_sparse = csr_matrix(mlb.fit_transform(data_movies_ok['genres'].fillna('').apply(lambda x: str(x).split(','))))
    keywords_tfidf = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b').fit_transform(data_movies_ok['keywords'].fillna(''))
    title_tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1, 2)).fit_transform(data_movies_ok['title'].fillna(''))

    combined_features = hstack([overview_tfidf, genres_sparse * 5, keywords_tfidf * 5, title_tfidf * 5])
    
    class CosineSimLazy:
        def __init__(self, features): self.features = features
        def __getitem__(self, idx): return cosine_similarity(self.features[idx], self.features).flatten()

    cosine_sim = CosineSimLazy(combined_features)
    indices = pd.Series(data_movies_ok.index, index=data_movies_ok['title'])

except Exception as e:
    raise e

#  Tìm kiếm gợi ý tự động
@app.route('/api/suggest')
def api_suggest():
    query = request.args.get('q', '').lower()
    if not query: return jsonify([])
    # Tên phim chứa từ khóa 
    mask = data_movies_ok['title'].str.lower().str.contains(query, na=False)
    results = data_movies_ok.loc[mask, 'title'].head(8).tolist()
    return jsonify(results)
# ----------------------------------------

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendations = []
    current_movie = None
    error_msg = None
    search_query = request.form.get('movie_name') or request.args.get('movie_name')

    if search_query:
        # Logic tìm kiếm 
        if search_query not in indices:
            matches = data_movies_ok[data_movies_ok['title'].str.contains(search_query, case=False, na=False)]
            if not matches.empty:
                search_query = matches.iloc[0]['title']
            else:
                error_msg = f"Không tìm thấy: '{search_query}'"

        if not error_msg:
            try:
                idx = indices[search_query]
                if isinstance(idx, pd.Series): idx = idx.iloc[0]
                current_movie = data_movies_ok.iloc[idx].to_dict()

                sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:11]
                top_indices = [i[0] for i in sim_scores]
                
                candidates = data_movies_ok.iloc[top_indices].copy()
                candidates['score'] = candidates.apply(weighted_rating, axis=1)
                
                cols = ['title', 'genres', 'vote_average', 'overview', 'release_date']
                if 'poster_path' in candidates.columns: cols.append('poster_path')
                
                recommendations = candidates.sort_values('score', ascending=False).head(5)[cols].to_dict('records')
            except Exception as e:
                error_msg = f"Lỗi: {e}"

    return render_template('index.html', movies=recommendations, current_movie=current_movie, search=search_query, error=error_msg)

if __name__ == '__main__':
    app.run(debug=True)