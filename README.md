# Fake News Detection

A supervised ML system that classifies a news article as **FAKE** or **REAL**
from its text alone (TF-IDF + linear classification), with a Streamlit web app
for interactive predictions. Implements the procedure in `PROCEDURE.md`.

## Project layout

```
train.py              training pipeline (Steps 9-15; --demo runs Step 4)
eda.py                generates the 4 result/analysis figures (Step 16)
predict.py             command-line inference (Step 17)
app.py                 Streamlit web app (Step 18)
src/
  preprocessing.py     text cleaning + dataset loading (Steps 6-8) + demo data generator
  models.py             TF-IDF vectorizer + the 4 candidate classifiers (Steps 10-11)
  interpret.py          coefficient interpretation shared by train.py and app.py (Step 14/18)
data/                  put Fake.csv and True.csv here (not included, see below)
models/                trained pipeline is saved here (.joblib)
reports/               metrics.json + PNG figures are saved here
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Smoke-test the whole pipeline on synthetic data (no dataset needed)
python train.py --demo

# 2. Try the CLI on the demo model
python predict.py "click here for a shocking secret the government is hiding"

# 3. Try the app on the demo model
streamlit run app.py
```

This confirms every module imports and runs correctly before you touch the
real dataset.

## Using the real ISOT dataset

This sandbox's network is restricted to package registries (pip/npm), so it
cannot download the dataset from Kaggle itself. To run the real pipeline:

1. Download **"Fake and real news dataset"** by Clément Bisaillon from Kaggle
   (requires a free Kaggle account):
   `https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset`
2. Extract `Fake.csv` and `True.csv` directly into `data/`.
3. Run the full pipeline:

   ```bash
   python train.py --data-dir data --cv 5
   python eda.py --data-dir data
   ```

4. Use the trained model:

   ```bash
   python predict.py --file article.txt
   streamlit run app.py
   ```

`train.py` will now train and evaluate all four classifiers (Logistic
Regression, Multinomial Naive Bayes, calibrated Linear SVC, calibrated
Passive-Aggressive), pick the best by test F1, cross-validate it, extract the
most indicative terms per class, and save `models/fake_news_model.joblib` +
`reports/metrics.json`. `eda.py` then writes four PNGs to `reports/`.

## Notes

- The vectorizer and classifier are fit inside a single scikit-learn
  `Pipeline`, so `predict.py` and `app.py` apply exactly the same cleaning and
  transformation used during training.
- On the ISOT dataset, accuracy typically exceeds 99% -- but the FAKE and REAL
  halves come from different publishers and formatting conventions, so the
  model partly learns stylistic fingerprints rather than deception itself.
  This is visible in the indicative terms (agency boilerplate and dateline
  vocabulary show up as strong REAL markers). The system evaluates writing
  style, not factual accuracy, and cannot verify a claim.
