"""Feature extraction (Step 10) and candidate model definitions (Step 11)."""

import warnings

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_SEED = 42

warnings.filterwarnings(
    "ignore",
    message="Class PassiveAggressiveClassifier is deprecated",
    category=FutureWarning,
)


def build_vectorizer() -> TfidfVectorizer:
    """Step 10: TF-IDF with the configuration specified in PROCEDURE.md."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50_000,
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )


def build_candidate_models() -> dict:
    """Step 11: four candidate classifiers. LinearSVC and PassiveAggressive
    produce raw decision margins rather than probabilities, so each is wrapped
    in CalibratedClassifierCV to yield calibrated probability estimates."""
    return {
        "logistic_regression": LogisticRegression(C=5.0, max_iter=1000, random_state=RANDOM_SEED),
        "multinomial_nb": MultinomialNB(alpha=0.1),
        "linear_svc": CalibratedClassifierCV(
            LinearSVC(C=0.5, random_state=RANDOM_SEED), method="sigmoid", cv=5
        ),
        "passive_aggressive": CalibratedClassifierCV(
            PassiveAggressiveClassifier(random_state=RANDOM_SEED), method="sigmoid", cv=5
        ),
    }


def build_pipeline(classifier) -> Pipeline:
    """Wrap the vectorizer and a classifier in a single Pipeline so that the
    vectorizer is fit on the training split only (Step 10) and inference
    always applies the identical transformation used at training time
    (Step 15)."""
    return Pipeline([
        ("tfidf", build_vectorizer()),
        ("clf", classifier),
    ])
