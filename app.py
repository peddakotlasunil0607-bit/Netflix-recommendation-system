import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("netflix_titles.csv")
df = df[['title','type','director','cast','listed_in','description']]
df = df.fillna('')
df['combined'] = df['type'] + ' ' + df['director'] + ' ' + df['cast'] + ' ' + df['listed_in'] + ' ' + df['description']

cv = CountVectorizer(stop_words='english')
matrix = cv.fit_transform(df['combined'])
similarity = cosine_similarity(matrix)

def recommend(title, k=5):
    if title not in df['title'].values:
        return ["Title not found"]
    idx = df[df['title'] == title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:k+1]
    return [df.iloc[i[0]]['title'] for i in scores]

st.title("Netflix Recommendation System")

movie_name = st.selectbox("Select a movie or TV show", df['title'].values)

if st.button("Recommend"):
    recommendations = recommend(movie_name)
    st.write("Recommended titles:")
    for item in recommendations:
        st.write(item)