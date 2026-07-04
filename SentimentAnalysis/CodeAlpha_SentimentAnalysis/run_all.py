"""
run_all.py
----------
Runs the full sentiment analysis pipeline end-to-end:
  1. Load & clean the Amazon reviews dataset
  2. Apply the VADER lexicon-based sentiment method
  3. Train a TF-IDF + Logistic Regression ML classifier
  4. Generate all charts into outputs/
  5. Print a summary comparing both approaches

Usage:
    python run_all.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import load_and_prepare
from lexicon_model import apply_vader
from ml_model import train_ml_model, save_model, predict_sentiment
import visualize as viz

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "amazon_reviews.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Step 1/5: Loading & cleaning data...")
    df = load_and_prepare(DATA_PATH)
    print(f"  Loaded {len(df):,} reviews")
    print(df["sentiment"].value_counts().to_string())

    print("\nStep 2/5: Applying VADER lexicon-based sentiment...")
    df = apply_vader(df)
    vader_acc = (df["vader_sentiment"] == df["sentiment"]).mean()
    print(f"  VADER agreement with star-rating label: {vader_acc:.3f}")

    print("\nStep 3/5: Training TF-IDF + Logistic Regression model...")
    result = train_ml_model(df)
    print(result["report_text"])
    save_model(result["model"], result["vectorizer"],
               os.path.join(OUT_DIR, "sentiment_model.joblib"),
               os.path.join(OUT_DIR, "tfidf_vectorizer.joblib"))

    print("\nStep 4/5: Generating visualizations...")
    viz.plot_sentiment_distribution(df, os.path.join(OUT_DIR, "sentiment_distribution.png"))
    viz.plot_rating_distribution(df, os.path.join(OUT_DIR, "rating_distribution.png"))
    viz.plot_vader_scores(df, os.path.join(OUT_DIR, "vader_score_distribution.png"))
    viz.plot_confusion_matrix(result["confusion_matrix"], ["positive", "neutral", "negative"],
                               os.path.join(OUT_DIR, "confusion_matrix.png"))
    viz.plot_method_agreement(df, os.path.join(OUT_DIR, "method_agreement.png"))
    for s in ["positive", "neutral", "negative"]:
        viz.plot_top_words(df, s, os.path.join(OUT_DIR, f"top_words_{s}.png"))
    print(f"  Charts saved to {OUT_DIR}/")

    print("\nStep 5/5: Example predictions")
    samples = [
        "This product is absolutely amazing, I love it so much!",
        "It's okay, does the job but nothing special.",
        "Terrible quality, broke after two days. Very disappointed.",
    ]
    from lexicon_model import vader_label
    for text in samples:
        v_pred = vader_label(text)
        ml_pred = predict_sentiment(text, result["model"], result["vectorizer"])
        print(f'  "{text}"\n    -> VADER: {v_pred} | ML model: {ml_pred}')

    print("\nDone. See outputs/ for charts, trained model, and evaluation report.")


if __name__ == "__main__":
    main()
