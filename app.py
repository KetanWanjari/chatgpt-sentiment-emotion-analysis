import streamlit as st
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nrclex import NRCLex
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import re

# Load data and models
df = pd.read_csv('data/ChatGPT_processed.csv')
vectorizer = joblib.load('models/vectorizer.pkl')
lr_model = joblib.load('models/lr_model.pkl')
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased")

# Clean tweet
def clean_tweet(tweet):
    tweet = re.sub(r"http\S+|www\S+|https\S+", '', tweet)
    tweet = re.sub(r'@\w+|#', '', tweet)
    tweet = re.sub(r'[^A-Za-z0-9\s]+', '', tweet)
    return tweet.lower().strip()

# Sentiment functions
def get_sentiment(text):
    analyzer = SentimentIntensityAnalyzer()
    score = analyzer.polarity_scores(text)['compound']
    if score >= 0.05:
        return 'positive'
    elif score <= -0.05:
        return 'negative'
    else:
        return 'neutral'

def get_emotions(text):
    try:
        nrc = NRCLex(text)
        return max(nrc.top_emotions, key=lambda x: x[1])[0] if nrc.top_emotions else 'none'
    except:
        return 'none'

# Streamlit UI
st.title("ChatGPT Tweet Sentiment & Emotion Analysis")

st.header("Dataset Overview")
st.write(df[['Tweet', 'sentiment', 'top_emotion']].head())

st.header("Predict Sentiment and Emotion")
user_input = st.text_area("Enter a tweet:")

if user_input:
    cleaned_input = clean_tweet(user_input)

    vader_sentiment = get_sentiment(cleaned_input)
    emotion = get_emotions(cleaned_input)

    input_tfidf = vectorizer.transform([cleaned_input])
    lr_pred = lr_model.predict(input_tfidf)[0]

    inputs = tokenizer(cleaned_input, return_tensors='pt', padding=True, truncation=True, max_length=128)
    outputs = model(**inputs)
    bert_pred = outputs.logits.argmax(-1).item()
    bert_label = ['negative', 'neutral', 'positive'][bert_pred]

    st.write(f"Sentiment (VADER): {vader_sentiment}")
    st.write(f"Top Emotion (NRCLex): {emotion}")
    st.write(f"Sentiment (Logistic Regression): {lr_pred}")
    st.write(f"Sentiment (BERT): {bert_label}")

st.header("Visualizations")

st.subheader("Sentiment Distribution")
st.image('images/sentiment_distribution.png')

st.subheader("Emotion Frequency")
st.image('images/emotion_frequency.png')

st.subheader("Word Cloud (Positive Tweets)")
st.image('images/wordcloud_positive.png')

st.subheader("Model Comparison")
st.image('images/model_comparison.png')