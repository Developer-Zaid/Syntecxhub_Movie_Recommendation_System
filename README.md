# Movie Recommendation System – Syntecxhub Internship (Week 4)

## Project Overview
This project implements a content-based movie recommendation system using
movie metadata from the TMDB dataset. The goal is to recommend movies similar
to a given movie by analyzing textual features such as genres, keywords,
cast, crew, and movie overviews.

## Dataset
The project uses the TMDB 5000 Movie Dataset, which contains information about
approximately 5,000 movies including titles, genres, keywords, cast, crew,
and plot descriptions.

## Approach
- Loaded and merged movie metadata and credits datasets
- Performed exploratory data analysis (EDA) to understand genre distribution
  and text characteristics
- Cleaned and processed text-based features
- Combined metadata into a unified feature representation
- Converted text data into numerical vectors using CountVectorizer
- Computed cosine similarity between movies
- Built a recommendation function to suggest similar movies

## Recommendation System
The system recommends movies based on content similarity. Given a movie title,
it returns a list of movies with similar themes, genres, and cast members.
Evaluation is performed qualitatively by checking recommendation relevance.

## Results
The recommendation system successfully suggests relevant movies with similar
content characteristics, demonstrating effective content-based filtering.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Summary
I independently implemented an end-to-end content-based movie recommendation
system, covering data preprocessing, feature engineering, similarity analysis,
and qualitative evaluation. This project demonstrates practical experience in
recommendation systems and text-based machine learning techniques.
