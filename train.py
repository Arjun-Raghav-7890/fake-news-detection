#!/usr/bin/env python
"""Fake News Detection -- training script.

Implements PROCEDURE.md steps 4 and 9-15:
  --demo                 : verifies the pipeline end to end on synthetic data (Step 4)
  --data-dir DIR --cv K  : full training run on the real dataset (Steps 9-15)
"""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.interpret import top_terms
from src.models import build_candidate_models, build_pipeline
from src.preprocessing import RANDOM_SEED, load_and_label_data, make_demo_dataset

LABEL_NAMES = {0: "FAKE", 1: "REAL"}


def evaluate(pipeline, X_test, y_test) -> dict:
    """Step 12: accuracy, F1, ROC-AUC, confusion matrix, per-class precision/recall."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    precision, recall, _, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": cm.tolist(),
        "precision_per_class": {"FAKE": precision[0], "REAL": precision[1]},
        "recall_per_class": {"FAKE": recall[0], "REAL": recall[1]},
    }


def print_top_terms(pipeline, top_n: int = 20) -> dict:
    """Step 14: sort learned coefficients to find terms pushing most strongly
    toward each class."""
    terms = top_terms(pipeline, top_n=top_n)
    if not terms["fake_terms"] and not terms["real_terms"]:
        print(f"  (feature interpretation not available for {terms['classifier']})")
        return terms

    print(f"  Strongest FAKE indicators: {', '.join(terms['fake_terms'][:10])}")
    print(f"  Strongest REAL indicators: {', '.join(terms['real_terms'][:10])}")
    return terms


def run(df, cv_folds: int, demo: bool):
    X = df["content"].astype(object).to_numpy()
    y = df["label"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )

    candidates = build_candidate_models()
    results = {}
    fitted_pipelines = {}

    print(f"Training {len(candidates)} candidate models on {len(X_train)} articles "
          f"(test set: {len(X_test)})...\n")

    for name, clf in candidates.items():
        t0 = time.time()
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)
        metrics = evaluate(pipeline, X_test, y_test)
        elapsed = time.time() - t0

        results[name] = metrics
        fitted_pipelines[name] = pipeline

        print(f"[{name}] accuracy={metrics['accuracy']:.4f}  f1={metrics['f1']:.4f}  "
              f"roc_auc={metrics['roc_auc']:.4f}  ({elapsed:.1f}s)")

    # Step 13: select the model with the highest test F1-score
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_pipeline = fitted_pipelines[best_name]
    print(f"\nSelected model: {best_name} (highest F1 = {results[best_name]['f1']:.4f})")

    # Step 13: validate with 5-fold cross-validation over the full dataset
    print(f"Running {cv_folds}-fold cross-validation on the full dataset to confirm stability...")
    cv_pipeline = build_pipeline(build_candidate_models()[best_name])
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(cv_pipeline, X, y, cv=skf, scoring="f1")
    print(f"  CV F1 scores: {np.round(cv_scores, 4).tolist()}")
    print(f"  Mean = {cv_scores.mean():.4f}  Std = {cv_scores.std():.4f}")

    # Step 14: interpret the selected model
    print("\nInterpreting the selected model:")
    top_terms = print_top_terms(best_pipeline)

    # Step 15: persist the fitted pipeline and metrics
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    model_path = "models/fake_news_model.joblib" if not demo else "models/demo_model.joblib"
    joblib.dump(best_pipeline, model_path)

    metrics_out = {
        "demo": demo,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "results_per_model": results,
        "selected_model": best_name,
        "cross_validation": {
            "folds": cv_folds,
            "scores": cv_scores.tolist(),
            "mean_f1": cv_scores.mean(),
            "std_f1": cv_scores.std(),
        },
        "top_terms": top_terms,
        "model_path": model_path,
    }
    metrics_path = "reports/metrics.json" if not demo else "reports/demo_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2, default=float)

    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    return metrics_out


def main():
    parser = argparse.ArgumentParser(description="Train the fake news detection pipeline.")
    parser.add_argument("--demo", action="store_true",
                         help="Run on a small synthetic dataset to verify the pipeline end to end.")
    parser.add_argument("--data-dir", default="data",
                         help="Directory containing Fake.csv and True.csv.")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds.")
    args = parser.parse_args()

    if args.demo:
        print("Running in --demo mode on synthetic, linearly-separable data.")
        print("(Accuracy here confirms the pipeline runs -- it is not a real result.)\n")
        df = make_demo_dataset()
    else:
        print(f"Loading real dataset from '{args.data_dir}'...")
        df = load_and_label_data(args.data_dir)
        print(f"Loaded {len(df)} articles after cleaning and de-duplication "
              f"({(df['label'] == 0).sum()} FAKE, {(df['label'] == 1).sum()} REAL).\n")

    run(df, cv_folds=args.cv, demo=args.demo)


if __name__ == "__main__":
    main()
