#!/usr/bin/env python
"""Fake News Detection -- command line inference (Step 17).

Usage:
    python predict.py "paste a headline or article here"
    python predict.py --file article.txt
"""

import argparse
import os
import sys

import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocessing import clean_text

LABEL_NAMES = {0: "FAKE", 1: "REAL"}
DEFAULT_MODEL_PATHS = ["models/fake_news_model.joblib", "models/demo_model.joblib"]


def resolve_model_path(explicit=None):
    if explicit:
        return explicit
    for path in DEFAULT_MODEL_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "No trained model found. Run `python train.py --demo` or "
        "`python train.py --data-dir data` first."
    )


def predict(pipeline, raw_text: str) -> dict:
    """Apply the identical cleaning function used in training, then classify."""
    cleaned = clean_text(raw_text)
    pred = pipeline.predict([cleaned])[0]
    proba = pipeline.predict_proba([cleaned])[0]
    return {
        "label": LABEL_NAMES[pred],
        "confidence": float(proba[pred]),
        "proba_fake": float(proba[0]),
        "proba_real": float(proba[1]),
    }


def main():
    parser = argparse.ArgumentParser(description="Classify a news article as FAKE or REAL.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("text", nargs="?", help="Article text or headline, as a quoted string.")
    group.add_argument("--file", help="Path to a text file containing the article.")
    parser.add_argument("--model", default=None, help="Path to a trained .joblib pipeline.")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
    else:
        raw_text = args.text

    if not raw_text or not raw_text.strip():
        print("No input text provided.")
        sys.exit(1)

    model_path = resolve_model_path(args.model)
    pipeline = joblib.load(model_path)

    result = predict(pipeline, raw_text)

    print(f"Model: {model_path}")
    print(f"Prediction: {result['label']}  (confidence: {result['confidence']:.2%})")
    print(f"  P(FAKE) = {result['proba_fake']:.4f}")
    print(f"  P(REAL) = {result['proba_real']:.4f}")


if __name__ == "__main__":
    main()
