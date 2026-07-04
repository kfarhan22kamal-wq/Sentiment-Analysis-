"""
ml_model.py
-----------
Supervised sentiment classifier: TF-IDF features + Logistic Regression,
trained on star-rating-derived labels. Class weights are balanced to
compensate for the natural skew toward positive reviews.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import RandomOverSampler


def train_ml_model(df: pd.DataFrame, text_col: str = "clean_text", label_col: str = "sentiment"):
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]
    )

    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Oversample minority classes (neutral, negative) on the training set only,
    # so the model sees a balanced mix without leaking info into the test set.
    ros = RandomOverSampler(random_state=42)
    X_train_res, y_train_res = ros.fit_resample(X_train_vec, y_train)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train_res, y_train_res)

    y_pred = model.predict(X_test_vec)
    report = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["positive", "neutral", "negative"])

    return {
        "model": model,
        "vectorizer": vectorizer,
        "y_test": y_test,
        "y_pred": y_pred,
        "report": report,
        "report_text": report_text,
        "confusion_matrix": cm,
    }


def save_model(model, vectorizer, model_path="outputs/sentiment_model.joblib",
                vec_path="outputs/tfidf_vectorizer.joblib"):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)


def predict_sentiment(text: str, model, vectorizer) -> str:
    from preprocessing import clean_text
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]


if __name__ == "__main__":
    from preprocessing import load_and_prepare

    data = load_and_prepare("data/amazon_reviews.csv")
    result = train_ml_model(data)
    print(result["report_text"])
    save_model(result["model"], result["vectorizer"])
    print("Model saved to outputs/")
