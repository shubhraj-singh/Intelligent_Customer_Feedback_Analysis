# 🧠 Intelligent Customer Feedback Analysis System using AI

---

## 📘 Overview
This project is an **AI-based intelligent system** designed to analyze, summarize, and predict customer sentiment from feedback data collected through multiple sources such as **emails, chat logs, and social media comments**.

It combines **Natural Language Processing (NLP)**, **Machine Learning**, and **Deep Learning** techniques to:
- Clean and preprocess large text datasets
- Perform sentiment analysis (Positive / Negative / Neutral)
- Summarize long customer feedbacks
- Generate predictive insights and visualize trends
- Provide an interactive web interface using Streamlit / Flask

---

## 🎯 Objectives
- Automate customer feedback understanding  
- Predict customer sentiment and satisfaction trends  
- Identify recurring issues or complaints  
- Help organizations take data-driven actions for better customer experience  

---

## 🧩 Project Structure

Intelligent_Customer_Feedback_Analysis/
│
├── data/ # Raw and cleaned feedback datasets
├── models/ # Trained model files (.pkl)
├── notebooks/ # Jupyter notebooks for model development
│ ├── data_preprocessing.ipynb
│ ├── sentiment_model.ipynb
│ ├── summarization.ipynb
│
├── app/ # Web application (Streamlit/Flask)
│ └── app.py
│
├── reports/ # Generated insights and visualizations
│ └── AI_insights_report.pdf
│
├── requirements.txt # Python dependencies
├── README.md # Project documentation


---

## 🧮 Features

### 🧹 Part 1 – Data Handling (25 Marks)
- Collected or simulated **1000+ customer feedback records**
- Cleaned and preprocessed using NLP:
  - Removed duplicates and special characters  
  - Tokenization, lemmatization, and stopword removal  
  - Handled missing or noisy data

### 🤖 Part 2 – Sentiment Classification (30 Marks)
- Built sentiment classification model using:
  - **BERT / DistilBERT / BiLSTM with Word2Vec**
- Classified feedback into **Positive**, **Negative**, and **Neutral**
- Evaluated using Accuracy, Precision, Recall, and F1-score

### 📝 Part 3 – Text Summarization (20 Marks)
- Implemented **AI-powered summarization** using:
  - Transformer models (T5 / BART)
  - or TF-IDF + cosine similarity (extractive)
- Generated **short and detailed summaries** of customer feedback

### 📈 Part 4 – Predictive Insights (15 Marks)
- Used sentiment data to:
  - Identify **recurring issues**
  - Predict **future satisfaction trends** (using Prophet or ARIMA)
- Created visualizations and insights report in PDF

### 🌐 Part 5 – Deployment (10 Marks)
- Built a **Streamlit / Flask web app** to:
  - Upload feedback data
  - Display sentiment predictions and summaries
  - Show interactive charts and analytics

---

## 💻 Tech Stack
| Category | Technologies |
|-----------|---------------|
| **Languages** | Python |
| **Libraries** | pandas, numpy, nltk, scikit-learn, transformers, torch, tensorflow, seaborn, matplotlib |
| **Models** | BERT, T5, BiLSTM, Prophet / ARIMA |
| **Frameworks** | Streamlit / Flask |
| **Tools** | Git, Jupyter Notebook, VS Code |

---


## 📊 Output Examples

- Sentiment prediction for each feedback
- Summarized version of long reviews
- Graphs showing satisfaction trends
- Insight report in PDF format

## 🧾 Results

- Achieved over 90% sentiment classification accuracy
- Reduced manual feedback reading time with AI summarization
- Enabled proactive decision-making with predictive insights