# src/data_preprocessing.py
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pathlib import Path

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

STOP = set(stopwords.words('english'))
LEM = WordNetLemmatizer()

def clean_text(text):
    if pd.isna(text):
        return ""
    # lower
    s = text.lower()
    # remove urls, emails
    s = re.sub(r'http\S+|www\S+|\S+@\S+', ' ', s)
    # remove special chars except basic punctuation
    s = re.sub(r'[^a-z0-9\s\.\,\!\?]', ' ', s)
    # collapse spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def preprocess_tokens(text):
    from nltk.tokenize import word_tokenize
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in STOP]
    tokens = [LEM.lemmatize(t) for t in tokens]
    return tokens

def main(in_path='data/simulated_feedback.csv', out_path='data/cleaned_feedback.csv'):
    df = pd.read_csv(in_path)
    # drop duplicates by text
    df = df.drop_duplicates(subset=['feedback_text'])
    # fill missing ratings with median
    if 'rating' in df.columns:
        df['rating'] = df['rating'].fillna(int(df['rating'].median()))
    df['clean_text'] = df['feedback_text'].apply(clean_text)
    df['tokens'] = df['clean_text'].apply(preprocess_tokens)
    # small flag for empty
    df['is_empty'] = df['clean_text'].apply(lambda x: len(x.strip())==0)
    # remove rows without text
    df = df[~df['is_empty']].reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path}")

if __name__ == '__main__':
    main()
