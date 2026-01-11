import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

movies = movies.merge(credits, on="title")
movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]]
movies.dropna(inplace=True)

import ast

def convert(text):
    return [i["name"] for i in ast.literal_eval(text)]

movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(lambda x: convert(x)[:3])

def fetch_director(text):
    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            return [i["name"]]
    return []

movies["crew"] = movies["crew"].apply(fetch_director)

def clean_text(text):
    return [i.replace(" ", "") for i in text]

movies["genres"] = movies["genres"].apply(clean_text)
movies["keywords"] = movies["keywords"].apply(clean_text)
movies["cast"] = movies["cast"].apply(clean_text)
movies["crew"] = movies["crew"].apply(clean_text)
movies["overview"] = movies["overview"].apply(lambda x: x.split())

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

new_df = movies[["movie_id", "title", "tags"]]
new_df["tags"] = new_df["tags"].apply(lambda x: " ".join(x))

cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(new_df["tags"]).toarray()
similarity = cosine_similarity(vectors)

def recommend(movie):
    if movie not in new_df["title"].values:
        print("Movie not found in database.")
        return

    index = new_df[new_df["title"] == movie].index[0]
    distances = similarity[index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    print(f"Recommended movies for '{movie}':")
    for i in movies_list:
        print(new_df.iloc[i[0]].title)

# Example usage
recommend("Inception")
