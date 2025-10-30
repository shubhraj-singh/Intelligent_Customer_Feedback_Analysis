import streamlit as st
import pandas as pd
import joblib
from transformers import pipeline
from src.data_preprocessing import clean_text, preprocess_tokens
import os

st.set_page_config(page_title="Feedback Analyzer")

st.title("Intelligent Customer Feedback Analysis")

uploaded = st.file_uploader("Upload feedback CSV", type=['csv'])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.write("Preview:", df.head())
    # quick clean
    df['clean_text'] = df['feedback_text'].fillna('').apply(clean_text)
    # load model
    if st.button("Run analysis"):
        # load model and tokenizer
        from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, pipeline
        model_dir = 'models/distilbert_sentiment'
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        clf = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=False, top_k=1)
        preds = [clf(t[:512])[0] for t in df['clean_text']]
        # preds are like {'label': 'LABEL_2', 'score': 0.98}
        st.write("Sample predictions:", preds[:5])
        # show distribution
        labels = [p['label'] for p in preds]
        st.bar_chart(pd.Series(labels).value_counts())

        # summarization example using summarizer pipeline (if installed)
        if st.checkbox("Show summaries for long feedbacks"):
            from transformers import pipeline as hf_pipeline
            summarizer = hf_pipeline("summarization", model="facebook/bart-large-cnn")
            long_texts = df[df['clean_text'].str.len() > 200]['clean_text'].tolist()[:5]
            for t in long_texts:
                s = summarizer(t, max_length=80)[0]['summary_text']
                st.write("Original:", t)
                st.write("Summary:", s)
                st.write("---")
