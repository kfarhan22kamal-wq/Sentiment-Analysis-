# 🛒 Amazon Review Sentiment Analysis

A machine learning project that predicts whether an Amazon product review is **Positive**, **Neutral**, or **Negative**. The project also compares a traditional machine learning model with VADER sentiment analysis to understand the difference between the two approaches.

---

## 📌 Project Overview

Online product reviews help customers make buying decisions, but reading thousands of reviews manually is impossible. This project automates the process by classifying customer reviews based on their sentiment.

The project uses **TF-IDF** for feature extraction and **Logistic Regression** for classification. It also compares the predictions with **VADER**, a lexicon-based sentiment analysis tool.

---

## 🚀 Features

- Data preprocessing and text cleaning
- TF-IDF Vectorization
- Logistic Regression model
- VADER sentiment analysis comparison
- Confusion Matrix
- Sentiment distribution visualizations
- Saved trained model and vectorizer

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Joblib

---

## 📂 Project Structure

```
CodeAlpha_SentimentAnalysis/
│
├── data/
│   └── amazon_reviews.csv
│
├── notebooks/
│   └── Sentiment_Analysis.ipynb
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── sentiment_distribution.png
│   ├── rating_distribution.png
│   └── ...
│
├── src/
│   ├── preprocessing.py
│   ├── ml_model.py
│   ├── lexicon_model.py
│   └── visualize.py
│
├── run_all.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Sentiment-Analysis.git
```

Move into the project folder

```bash
cd Sentiment-Analysis
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python run_all.py
```

---

## 📊 Output

The project generates:

- Sentiment Predictions
- Confusion Matrix
- Sentiment Distribution
- Rating Distribution
- Word Frequency Charts
- Saved ML Model
- Saved TF-IDF Vectorizer

---

## 📈 Future Improvements

- Build a Streamlit web application
- Deploy on Azure Machine Learning
- Experiment with transformer models such as BERT
- Add real-time prediction using a simple web interface

---

## 👨‍💻 Author

**Farhan Kamal**

If you found this project useful, feel free to ⭐ the repository.
