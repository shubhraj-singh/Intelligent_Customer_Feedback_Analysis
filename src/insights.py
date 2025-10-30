# src/insights.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt
from fbprophet import Prophet   # or prophet

def topic_modeling(clean_texts, n_topics=5):
    vect = TfidfVectorizer(max_features=2000, stop_words='english')
    X = vect.fit_transform(clean_texts)
    nmf = NMF(n_components=n_topics, random_state=0)
    W = nmf.fit_transform(X)
    H = nmf.components_
    topics = []
    for topic_idx, topic in enumerate(H):
        top_indices = topic.argsort()[-10:][::-1]
        topics.append([vect.get_feature_names_out()[i] for i in top_indices])
    return topics

def forecast_ratings(df, periods=30):
    # df must have datetime, rating
    df2 = df.copy()
    df2['ds'] = pd.to_datetime(df2['datetime']).dt.date
    daily = df2.groupby('ds')['rating'].mean().reset_index()
    daily.columns = ['ds', 'y']
    m = Prophet()
    m.fit(daily)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return m, forecast
