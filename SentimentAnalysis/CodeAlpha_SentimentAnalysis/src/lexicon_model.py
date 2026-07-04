"""
lexicon_model.py
-----------------
Lexicon-based sentiment classification using VADER (vaderSentiment).
VADER works well on raw (uncleaned) text since it relies on punctuation,
capitalization, and intensifiers, so we score the original review_text
rather than the stopword-stripped clean_text.
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()


def vader_label(text: str, pos_threshold: float = 0.05, neg_threshold: float = -0.05) -> str:
    """Classify text as positive/negative/neutral using VADER's compound score."""
    if not isinstance(text, str) or not text.strip():
        return "neutral"
    score = analyzer.polarity_scores(text)["compound"]
    if score >= pos_threshold:
        return "positive"
    elif score <= neg_threshold:
        return "negative"
    return "neutral"


def apply_vader(df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
    df = df.copy()
    df["vader_compound"] = df[text_col].apply(
        lambda t: analyzer.polarity_scores(t)["compound"] if isinstance(t, str) else 0.0
    )
    df["vader_sentiment"] = df["vader_compound"].apply(
        lambda s: "positive" if s >= 0.05 else ("negative" if s <= -0.05 else "neutral")
    )
    return df


if __name__ == "__main__":
    from preprocessing import load_and_prepare

    data = load_and_prepare("data/amazon_reviews.csv")
    data = apply_vader(data)
    acc = (data["vader_sentiment"] == data["sentiment"]).mean()
    print(f"VADER agreement with star-rating label: {acc:.3f}")
    print(data["vader_sentiment"].value_counts())
