"""Text cleaning and dataset loading utilities for the fake news detection project.

Kept separate from train.py / predict.py / app.py so that training and inference
apply *exactly* the same cleaning function (Step 7 / Step 17 of PROCEDURE.md).
"""

import re
import random

import numpy as np
import pandas as pd

RANDOM_SEED = 42

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase and strip URLs, HTML tags, punctuation, digits and non-alphabetic
    characters; collapse repeated whitespace. Applied identically at train and
    inference time (PROCEDURE.md Step 7 and Step 17)."""
    if text is None:
        return ""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_WS_RE.sub(" ", text).strip()
    return text


def load_and_label_data(data_dir: str) -> pd.DataFrame:
    """Step 5-8: load Fake.csv (label 0) and True.csv (label 1), concatenate,
    prefix title to text to form `content`, clean, and filter short/duplicate
    articles."""
    fake_path = f"{data_dir}/Fake.csv"
    true_path = f"{data_dir}/True.csv"

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0  # FAKE
    true_df["label"] = 1  # REAL

    df = pd.concat([fake_df, true_df], ignore_index=True)

    title = df["title"].fillna("") if "title" in df.columns else ""
    text = df["text"].fillna("") if "text" in df.columns else df.iloc[:, 0].fillna("")
    df["content"] = (title + " " + text).str.strip() if isinstance(title, pd.Series) else text

    df["content"] = df["content"].apply(clean_text)

    # Step 8: filter articles shorter than five words, drop exact duplicates
    word_count = df["content"].str.split().str.len().fillna(0)
    df = df[word_count >= 5]
    df = df.drop_duplicates(subset="content")

    df = df[["content", "label"]].reset_index(drop=True)
    return df


def make_demo_dataset(n_per_class: int = 300, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a small synthetic dataset that is linearly separable by
    construction (Step 4). Used only to smoke-test the pipeline end to end
    before real data is available -- the accuracy on this data is meaningless."""
    rng = random.Random(seed)

    fake_vocab = [
        "shocking", "secret", "miracle", "cure", "hoax", "conspiracy",
        "banned", "exposed", "hidden", "aliens", "cover", "up",
        "government", "lying", "click", "here", "unbelievable", "scandal",
        "leaked", "insider", "warning", "doctors", "hate", "trick",
    ]
    real_vocab = [
        "reuters", "officials", "said", "reported", "according", "to",
        "the", "statement", "committee", "policy", "budget", "meeting",
        "election", "minister", "economy", "quarter", "data", "study",
        "researchers", "university", "published", "journal", "council", "session",
    ]

    def make_article(vocab, length):
        return " ".join(rng.choice(vocab) for _ in range(length))

    rows = []
    for _ in range(n_per_class):
        length = rng.randint(20, 60)
        rows.append({"content": clean_text(make_article(fake_vocab, length)), "label": 0})
    for _ in range(n_per_class):
        length = rng.randint(20, 60)
        rows.append({"content": clean_text(make_article(real_vocab, length)), "label": 1})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df
