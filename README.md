# ChatGPT Tweet Sentiment & Emotion Analysis

## Overview

This project performs sentiment and emotion analysis on ChatGPT-related tweets using multiple Natural Language Processing (NLP) approaches.
It integrates lexicon-based methods, classical machine learning, and transformer-based deep learning models and presents results through an interactive Streamlit dashboard.

The goal is to compare model performance, analyze public sentiment, and extract emotional patterns from social media data.

---

## Key Features

* Real-time sentiment prediction from user input
* Emotion detection using NRCLex
* Multi-model comparison (VADER, Logistic Regression, Naive Bayes, BERT, RoBERTa)
* Sentiment distribution visualization
* Emotion frequency analysis
* Word cloud generation
* Interactive Streamlit web interface

---

## Models Implemented

* **VADER** – Rule-based sentiment analysis
* **Logistic Regression** – TF-IDF based classical ML model
* **Naive Bayes** – Probabilistic classifier
* **BERT** – Transformer-based deep learning model
* **RoBERTa** – Optimized transformer architecture
* **NRCLex** – Emotion detection

---

## Dataset

* Twitter dataset containing ChatGPT-related tweets
* Preprocessed using:

  * Text cleaning
  * Tokenization
  * Stopword removal
  * TF-IDF feature extraction

---

## Sentiment Classification Performance

| Model               | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| ------------------- | ------------ | ------------- | ---------- | ------------ |
| Logistic Regression | 81.50        | 81.00         | 82.00      | 81.50        |
| Naive Bayes         | 77.00        | 76.50         | 77.50      | 77.00        |
| BERT                | 88.50        | 88.30         | 88.70      | 88.50        |
| RoBERTa             | **90.00**    | **89.80**     | **90.20**  | **90.00**    |

---

## Emotion Detection Performance

| Model               | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| ------------------- | ------------ | ------------- | ---------- | ------------ |
| Logistic Regression | 77.50        | 77.00         | 78.00      | 77.50        |
| Naive Bayes         | 73.00        | 72.50         | 73.50      | 73.00        |
| BERT                | 85.50        | 85.30         | 85.70      | 85.50        |
| RoBERTa             | **87.00**    | **86.80**     | **87.20**  | **87.00**    |

---

## Key Findings

* Transformer models significantly outperform classical ML models.
* RoBERTa achieved the best performance for both sentiment and emotion classification.
* Lexicon-based VADER is fast but less accurate compared to ML/DL models.
* Social media sentiment shows a dominant positive trend with mixed emotional distribution.

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* HuggingFace Transformers
* NRCLex
* Streamlit
* Matplotlib / Seaborn
* WordCloud
* PyTorch

---

## Project Structure

```
chatgpt-sentiment-analysis/
│
├── app.py
├── data/
├── models/
├── images/
├── notebook/
├── paper/
├── requirements.txt
└── README.md
```

---

## Research Paper

This project is supported by a research study on comparative sentiment and emotion classification using machine learning and transformer models.

📄 **Read the full research paper:**
[Research Paper](paper/research_paper.pdf)

---

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Future Improvements

* Real-time Twitter streaming integration
* Deploy as scalable NLP web service
* Add multilingual sentiment analysis
* Improve emotion classification using larger datasets
* Optimize transformer models for faster inference
