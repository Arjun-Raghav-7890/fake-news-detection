# Fake News Detection — Step-by-Step Procedure

## Aim

To build and evaluate a supervised machine learning system that classifies a news
article as **FAKE** or **REAL** from its text alone, and to deploy it as an
interactive web application.

## Requirements

**Software:** Python 3.9 or above, pip
**Libraries:** scikit-learn, pandas, NumPy, joblib, matplotlib, streamlit
**Dataset:** ISOT Fake News dataset — `Fake.csv` and `True.csv` (Kaggle: *Fake and
real news dataset*, Clément Bisaillon), approximately 45,000 labelled articles
**Hardware:** any standard laptop; no GPU required

---

## Procedure

### A. Environment setup

**Step 1.** Verify the Python installation:

```bash
python --version
```

It must report 3.9 or higher.

**Step 2.** Open a terminal in the project root — the folder containing `train.py`,
`predict.py`, `app.py`, `eda.py` and the `src/` directory. All subsequent commands
are executed from here.

**Step 3.** Install the dependencies:

```bash
pip install -r requirements.txt
```

**Step 4.** Verify the pipeline end to end before introducing real data:

```bash
python train.py --demo
```

This trains on a small synthetic dataset generated inside the program. A successful
run prints four model scores and a saved model path, which confirms that all modules
import correctly and the pipeline executes. The accuracy here is not a result — the
synthetic classes are linearly separable by construction.

### B. Data acquisition and preparation

**Step 5.** Download the dataset from Kaggle, extract the archive, and place
`Fake.csv` and `True.csv` directly inside the `data/` folder.

**Step 6.** Load and label the data. `Fake.csv` is assigned label **0** (FAKE) and
`True.csv` label **1** (REAL). The two frames are concatenated, and each article's
`title` is prefixed to its `text` to form a single `content` field, since headlines
carry strong classification signal.

**Step 7.** Clean the text. Each article is converted to lowercase, and URLs, HTML
tags, punctuation, digits and non-alphabetic characters are removed. Repeated
whitespace is collapsed to a single space.

**Step 8.** Filter the corpus. Articles shorter than five words are dropped, as are
exact duplicates, so that identical items cannot appear in both the training and
test splits.

**Step 9.** Split the data into training and test sets in an 80:20 ratio using
stratified sampling, preserving the class ratio in both splits. A fixed random seed
(42) is used so that the experiment is reproducible.

### C. Feature extraction

**Step 10.** Convert the cleaned text into numerical feature vectors using **TF-IDF**
(Term Frequency – Inverse Document Frequency) with the following configuration:

| Parameter | Value | Reason |
|---|---|---|
| `ngram_range` | (1, 2) | captures unigrams and bigrams |
| `max_features` | 50,000 | bounds dimensionality |
| `min_df` | 2 | discards terms occurring in a single document |
| `max_df` | 0.9 | discards near-universal terms |
| `sublinear_tf` | True | applies 1 + log(tf) damping |
| `stop_words` | english | removes function words |

The vectorizer is placed inside a scikit-learn `Pipeline` so that it is fitted on the
training split only. This prevents test-set vocabulary from leaking into training.

### D. Model training

**Step 11.** Train the classifier. Run:

```bash
python train.py --data-dir data --cv 5
```

Four candidate classifiers are trained on the same TF-IDF features:

1. Logistic Regression (C = 5.0)
2. Multinomial Naive Bayes (α = 0.1)
3. Linear Support Vector Classifier (C = 0.5)
4. Passive-Aggressive Classifier

Linear SVC and Passive-Aggressive produce raw decision margins rather than
probabilities, so each is wrapped in `CalibratedClassifierCV`. This converts the
margins into calibrated probability estimates, which the application later reports
as confidence values.

### E. Evaluation and model selection

**Step 12.** Evaluate every trained model on the held-out 20% test split using
accuracy, F1-score and ROC-AUC, and record the confusion matrix and per-class
precision and recall.

**Step 13.** Select the model with the highest test F1-score, then validate it with
5-fold cross-validation over the full dataset to confirm the score is stable and not
an artefact of one favourable split.

**Step 14.** Interpret the model by sorting its learned coefficients to extract the
terms that push most strongly toward each class. These indicative terms show what the
classifier has actually learned.

**Step 15.** Persist the results. The complete fitted pipeline (vectorizer plus
classifier) is serialised to `models/fake_news_model.joblib` using joblib, and all
metrics are written to `reports/metrics.json`. Saving the whole pipeline guarantees
that inference applies exactly the same transformation as training.

**Step 16.** Generate the analysis figures:

```bash
python eda.py --data-dir data
```

This writes four plots to `reports/`: class balance, article length distribution,
most frequent terms per class, and the confusion matrix of the selected model.

### F. Inference and deployment

**Step 17.** Test the saved model from the command line:

```bash
python predict.py "paste a headline or article here"
python predict.py --file article.txt
```

The input passes through the identical cleaning function used in training, and the
program outputs the predicted class with its confidence and both class probabilities.

**Step 18.** Launch the web application:

```bash
streamlit run app.py
```

The interface opens at `http://localhost:8501`. The user pastes an article and
receives the predicted label, a confidence bar, and a word-level breakdown showing
which terms drove the decision, computed as each term's TF-IDF weight multiplied by
its model coefficient.

---

## Expected Output

- Console output listing accuracy, F1 and ROC-AUC for all four classifiers
- A classification report and confusion matrix for the selected model
- A 5-fold cross-validation score with standard deviation
- Lists of the strongest FAKE and REAL indicator terms
- `models/fake_news_model.joblib` and `reports/metrics.json`
- Four PNG figures in `reports/`
- A running web application returning live predictions

## Observations

On the ISOT dataset, accuracy typically exceeds 99%. This figure should be reported
with a qualification: the fake and real halves originate from different publishers,
date ranges and formatting conventions, so the classifier partly learns stylistic
fingerprints rather than deception itself. Examining the indicative terms makes this
visible — agency boilerplate and dateline vocabulary appear among the strongest REAL
markers.

The system evaluates writing style, not factual accuracy. It maintains no knowledge
base and cannot verify a claim, so a carefully written false report and a poorly
written true one are both liable to be misclassified.

## Result

A fake news detection system was successfully implemented using TF-IDF feature
extraction and linear classification, evaluated against standard classification
metrics with cross-validation, and deployed as a working web application.
