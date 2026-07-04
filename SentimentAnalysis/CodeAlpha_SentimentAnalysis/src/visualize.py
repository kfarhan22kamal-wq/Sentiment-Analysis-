"""
visualize.py
------------
Generates all charts used in the project report: sentiment distribution,
rating distribution, VADER score spread, confusion matrix, and word
frequency by sentiment class.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import Counter

sns.set_theme(style="whitegrid")
PALETTE = {"positive": "#2E7D32", "neutral": "#F9A825", "negative": "#C62828"}


def plot_sentiment_distribution(df, out_path="outputs/sentiment_distribution.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["positive", "neutral", "negative"]
    counts = df["sentiment"].value_counts().reindex(order)
    ax.bar(order, counts.values, color=[PALETTE[s] for s in order])
    ax.set_title("Sentiment Distribution (from star ratings)")
    ax.set_ylabel("Number of Reviews")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 200, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_rating_distribution(df, out_path="outputs/rating_distribution.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    df["rating"].value_counts().sort_index().plot(kind="bar", color="#1565C0", ax=ax)
    ax.set_title("Star Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_vader_scores(df, out_path="outputs/vader_score_distribution.png"):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["vader_compound"], bins=40, kde=True, color="#5E35B1", ax=ax)
    ax.axvline(0.05, color="green", linestyle="--", label="positive threshold")
    ax.axvline(-0.05, color="red", linestyle="--", label="negative threshold")
    ax.set_title("VADER Compound Score Distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, labels, out_path="outputs/confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("ML Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_top_words(df, sentiment, out_path, top_n=15):
    text = " ".join(df.loc[df["sentiment"] == sentiment, "clean_text"])
    words = [w for w in text.split() if len(w) > 2]
    common = Counter(words).most_common(top_n)
    if not common:
        return
    labels, counts = zip(*common)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(labels[::-1], counts[::-1], color=PALETTE.get(sentiment, "#455A64"))
    ax.set_title(f"Top Words in {sentiment.capitalize()} Reviews")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_method_agreement(df, out_path="outputs/method_agreement.png"):
    """Compare VADER vs star-rating-derived label agreement per class."""
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["positive", "neutral", "negative"]
    agreement = []
    for s in order:
        subset = df[df["sentiment"] == s]
        agree = (subset["vader_sentiment"] == subset["sentiment"]).mean() if len(subset) else 0
        agreement.append(agree * 100)
    ax.bar(order, agreement, color=[PALETTE[s] for s in order])
    ax.set_title("VADER Agreement with Star-Rating Label, by Class")
    ax.set_ylabel("Agreement (%)")
    ax.set_ylim(0, 100)
    for i, v in enumerate(agreement):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
