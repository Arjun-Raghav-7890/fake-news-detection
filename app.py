#!/usr/bin/env python
"""Fake News Detection -- Streamlit web application (Step 18).

Run with:
    streamlit run app.py
"""

import os
import sys

import joblib
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.interpret import word_level_breakdown
from src.preprocessing import clean_text

LABEL_NAMES = {0: "FAKE", 1: "REAL"}
DEFAULT_MODEL_PATHS = ["models/fake_news_model.joblib", "models/demo_model.joblib"]

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


@st.cache_resource
def load_pipeline(model_path: str):
    return joblib.load(model_path)


def resolve_model_path():
    for path in DEFAULT_MODEL_PATHS:
        if os.path.exists(path):
            return path
    return None


st.title("📰 Fake News Detector")
st.caption(
    "Classifies a news article as FAKE or REAL from its text alone, using a "
    "TF-IDF + linear classifier pipeline. This evaluates writing style, not "
    "factual accuracy -- it has no knowledge base and cannot verify a claim."
)

model_path = resolve_model_path()

if model_path is None:
    st.error(
        "No trained model found. Run `python train.py --demo` (for a quick smoke "
        "test) or `python train.py --data-dir data` (with the real dataset in "
        "place) before launching this app."
    )
    st.stop()

pipeline = load_pipeline(model_path)
st.caption(f"Loaded model: `{model_path}`")

article = st.text_area(
    "Paste an article or headline",
    height=220,
    placeholder="Paste the text of a news article here...",
)

if st.button("Classify", type="primary", disabled=not article.strip()):
    cleaned = clean_text(article)

    if not cleaned.strip():
        st.warning("No usable text after cleaning -- try a longer article.")
    else:
        pred = pipeline.predict([cleaned])[0]
        proba = pipeline.predict_proba([cleaned])[0]
        label = LABEL_NAMES[pred]
        confidence = proba[pred]

        if label == "REAL":
            st.success(f"### Prediction: {label}")
        else:
            st.error(f"### Prediction: {label}")

        st.progress(float(confidence), text=f"Confidence: {confidence:.1%}")

        col1, col2 = st.columns(2)
        col1.metric("P(FAKE)", f"{proba[0]:.1%}")
        col2.metric("P(REAL)", f"{proba[1]:.1%}")

        st.subheader("What drove this decision")
        breakdown = word_level_breakdown(pipeline, cleaned, top_n=15)
        if breakdown:
            st.caption(
                "Each term's TF-IDF weight multiplied by its model coefficient. "
                "Positive (green) pushes toward REAL, negative (red) toward FAKE."
            )
            for term, contribution in breakdown:
                bar_color = "#5cb85c" if contribution > 0 else "#d9534f"
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;'>"
                    f"<div style='width:120px'><code>{term}</code></div>"
                    f"<div style='background:{bar_color};height:14px;"
                    f"width:{min(abs(contribution) * 400, 300)}px;border-radius:3px;'></div>"
                    f"<div style='font-size:0.85em;color:gray;'>{contribution:+.4f}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Word-level breakdown is not available for this model type.")

st.divider()
st.caption(
    "Note: on the ISOT dataset this model typically exceeds 99% test accuracy, but "
    "the FAKE and REAL halves come from different publishers and formatting "
    "conventions, so it partly learns stylistic fingerprints rather than deception "
    "itself. A well-written false report or a poorly written true one can both be "
    "misclassified."
)
