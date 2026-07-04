"""
preprocessing.py
-----------------
Loads the Amazon reviews dataset, derives sentiment labels from star
ratings, and cleans review text for downstream analysis.
"""

import re
import string
import pandas as pd

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
    "same", "she", "should", "so", "some", "such", "t", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves",
}


def rating_to_sentiment(rating: int) -> str:
    """Map a 1-5 star rating to a 3-class sentiment label."""
    if rating <= 2:
        return "negative"
    elif rating == 3:
        return "neutral"
    else:
        return "positive"


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/punctuation/numbers, and remove stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def load_and_prepare(path: str) -> pd.DataFrame:
    """Load the raw CSV, add sentiment labels, and clean text."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["rating", "review_text"]).reset_index(drop=True)
    df["rating"] = df["rating"].astype(int)
    df["sentiment"] = df["rating"].apply(rating_to_sentiment)
    df["clean_text"] = df["review_text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


if __name__ == "__main__":
    data = load_and_prepare("data/amazon_reviews.csv")
    print(data["sentiment"].value_counts())
    print(data[["review_text", "clean_text", "sentiment"]].head())
