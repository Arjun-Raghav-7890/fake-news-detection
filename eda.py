#!/usr/bin/env python
"""Fake News Detection -- exploratory analysis and result figures (Step 16).

Writes four PNGs to reports/:
  class_balance.png            - count of FAKE vs REAL articles
  length_distribution.png      - article length (word count) distribution
  frequent_terms.png           - most frequent terms per class
  confusion_matrix.png         - confusion matrix of the selected model
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.feature_extraction.text import CountVectorizer

from src.preprocessing import load_and_label_data, make_demo_dataset

LABEL_NAMES = {0: "FAKE", 1: "REAL"}


def plot_class_balance(df, out_dir):
    counts = df["label"].value_counts().sort_index()
    labels = [LABEL_NAMES[i] for i in counts.index]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(labels, counts.values, color=["#d9534f", "#5cb85c"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Class Balance")
    ax.set_ylabel("Number of articles")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "class_balance.png"), dpi=150)
    plt.close(fig)


def plot_length_distribution(df, out_dir):
    lengths = df["content"].str.split().str.len()

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, color in [(0, "#d9534f"), (1, "#5cb85c")]:
        subset = lengths[df["label"] == label]
        ax.hist(subset, bins=40, alpha=0.6, label=LABEL_NAMES[label], color=color)
    ax.set_title("Article Length Distribution")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Number of articles")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "length_distribution.png"), dpi=150)
    plt.close(fig)


def plot_frequent_terms(df, out_dir, top_n=15):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, label, color in [(axes[0], 0, "#d9534f"), (axes[1], 1, "#5cb85c")]:
        texts = df.loc[df["label"] == label, "content"]
        vec = CountVectorizer(stop_words="english", max_features=top_n)
        counts = vec.fit_transform(texts)
        freqs = np.asarray(counts.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        order = np.argsort(freqs)
        ax.barh(np.array(terms)[order], freqs[order], color=color)
        ax.set_title(f"Most Frequent Terms -- {LABEL_NAMES[label]}")
        ax.set_xlabel("Frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "frequent_terms.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, model_name, out_dir):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["FAKE", "REAL"])
    ax.set_yticklabels(["FAKE", "REAL"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix -- {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate EDA / results figures.")
    parser.add_argument("--data-dir", default="data",
                         help="Directory containing Fake.csv and True.csv.")
    parser.add_argument("--demo", action="store_true",
                         help="Use the synthetic demo dataset instead of real data.")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.demo:
        df = make_demo_dataset()
        metrics_path = os.path.join(args.out_dir, "demo_metrics.json")
    else:
        df = load_and_label_data(args.data_dir)
        metrics_path = os.path.join(args.out_dir, "metrics.json")

    print(f"Plotting class balance and length distribution over {len(df)} articles...")
    plot_class_balance(df, args.out_dir)
    plot_length_distribution(df, args.out_dir)

    print("Plotting most frequent terms per class...")
    plot_frequent_terms(df, args.out_dir)

    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        cm = metrics["results_per_model"][metrics["selected_model"]]["confusion_matrix"]
        print(f"Plotting confusion matrix for selected model '{metrics['selected_model']}'...")
        plot_confusion_matrix(cm, metrics["selected_model"], args.out_dir)
    else:
        print(f"No metrics file found at {metrics_path} -- run train.py first for the "
              f"confusion matrix figure. Skipping.")

    print(f"\nFigures written to {args.out_dir}/")


if __name__ == "__main__":
    main()
