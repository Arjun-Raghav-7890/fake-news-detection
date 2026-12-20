"""Model interpretation helpers shared by train.py and app.py (Step 14 / Step 18)."""

import numpy as np


def get_feature_importance(pipeline):
    """Return a signed per-feature score where positive leans REAL (label 1) and
    negative leans FAKE (label 0), regardless of which of the four classifier
    types was selected. Returns (importance_array_or_None, classifier_name)."""
    clf = pipeline.named_steps["clf"]
    clf_name = type(clf).__name__

    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_).ravel(), clf_name

    if hasattr(clf, "feature_log_prob_"):
        # MultinomialNB: class 1 (REAL) log-prob minus class 0 (FAKE) log-prob
        return clf.feature_log_prob_[1] - clf.feature_log_prob_[0], clf_name

    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cc in clf.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coefs.append(np.asarray(base.coef_).ravel())
        if coefs:
            return np.mean(coefs, axis=0), clf_name

    return None, clf_name


def top_terms(pipeline, top_n: int = 20):
    """Sort learned coefficients to extract terms that push most strongly
    toward each class (Step 14)."""
    importance, clf_name = get_feature_importance(pipeline)
    if importance is None:
        return {"fake_terms": [], "real_terms": [], "classifier": clf_name}

    feature_names = pipeline.named_steps["tfidf"].get_feature_names_out()
    order = np.argsort(importance)

    return {
        "fake_terms": [feature_names[i] for i in order[:top_n]],
        "real_terms": [feature_names[i] for i in order[::-1][:top_n]],
        "classifier": clf_name,
    }


def word_level_breakdown(pipeline, cleaned_text: str, top_n: int = 15):
    """Step 18: for a single article, compute each term's TF-IDF weight
    multiplied by its model coefficient, to show which terms drove the
    decision. Returns a list of (term, contribution) sorted by |contribution|
    descending. Contribution > 0 pushes toward REAL, < 0 toward FAKE."""
    importance, _ = get_feature_importance(pipeline)
    if importance is None:
        return []

    vectorizer = pipeline.named_steps["tfidf"]
    tfidf_vec = vectorizer.transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()

    rows, cols = tfidf_vec.nonzero()
    contributions = []
    for col in cols:
        weight = tfidf_vec[0, col]
        contributions.append((feature_names[col], float(weight * importance[col])))

    contributions.sort(key=lambda t: abs(t[1]), reverse=True)
    return contributions[:top_n]
