"""
bank_pipeline.py
================
Single source of truth for data loading, cleaning, preprocessing, splitting,
evaluation and artifact saving. Import this from BOTH the training notebooks
and the Streamlit app, so training and serving can never drift apart.

Raw input columns expected by the pipeline (19, i.e. the UCI file without
`y` and `duration`):
    age, job, marital, education, default, housing, loan, contact, month,
    day_of_week, campaign, pdays, previous, poutcome,
    emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed

Typical use (training):
    from bank_pipeline import *
    X, y = load_raw_data("bank-additional-full.csv")
    X_tr, X_te, y_tr, y_te = random_split(X, y)
    pipe = build_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"))
    scores = cross_validate(pipe, X_tr, y_tr, cv=CV_RANDOM, scoring=SCORING)
    pipe.fit(X_tr, y_tr)
    save_artifacts(pipe, X_tr, "artifacts", extra={"threshold": 0.5})

Typical use (Streamlit):
    pipe = joblib.load("artifacts/model.joblib")     # needs bank_pipeline.py importable
    prob = predict_one(pipe, {"age": 35, "job": "student", ...})
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# Column definitions
# ----------------------------------------------------------------------------
# Raw columns the user (or the CSV) supplies
RAW_FEATURES = ["age", "job", "marital", "education", "default", "housing", "loan",
                "contact", "month", "day_of_week", "campaign", "pdays", "previous",
                "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
                "euribor3m", "nr.employed"]

# Columns after BankCleaner (what the ColumnTransformer sees)
NUM_COLS = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
            "cons.conf.idx", "euribor3m", "nr.employed"]
BINARY_COLS = ["previously_contacted", "pdays_recorded"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan", "contact",
            "month", "day_of_week", "poutcome"]
ALL_FEATURES = NUM_COLS + BINARY_COLS + CAT_COLS

FEATURE_GROUPS = {
    "demographic":      ["age", "job", "marital", "education"],
    "credit":           ["default", "housing", "loan"],
    "campaign_current": ["contact", "month", "day_of_week", "campaign"],
    "campaign_history": ["pdays", "pdays_recorded", "previous", "previously_contacted", "poutcome"],
    "economic":         ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"],
}

CAMPAIGN_CAP = 10

# ----------------------------------------------------------------------------
# 1. Cleaning + feature engineering (stateless, so it is safe inside CV and in the app)
# ----------------------------------------------------------------------------
class BankCleaner(BaseEstimator, TransformerMixin):
    """Turns RAW rows into the cleaned feature table.

    Steps (all deterministic, nothing is learned from data):
      * drop `duration` / `y` / `target` if present  (leakage safety net)
      * education 'illiterate' -> 'basic.4y'
      * default: 'no' stays, 'unknown'/'yes' -> 'unknown_or_yes'
      * campaign capped at CAMPAIGN_CAP
      * pdays: 999 (or missing) -> NaN, flag `pdays_recorded`
      * previously_contacted = previous > 0
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X = X.drop(columns=[c for c in ("duration", "y", "target") if c in X.columns])

        X["education"] = X["education"].replace({"illiterate": "basic.4y"})
        X["default"] = np.where(X["default"] == "no", "no", "unknown_or_yes")

        X["campaign"] = pd.to_numeric(X["campaign"], errors="coerce").clip(upper=CAMPAIGN_CAP)
        X["previous"] = pd.to_numeric(X["previous"], errors="coerce")

        pdays = pd.to_numeric(X["pdays"], errors="coerce")
        pdays = pdays.mask(pdays == 999)                      # placeholder -> missing
        X["pdays"] = pdays
        X["pdays_recorded"] = pdays.notna().astype(int)
        X["previously_contacted"] = (X["previous"] > 0).astype(int)

        return X[ALL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.array(ALL_FEATURES)


# ----------------------------------------------------------------------------
# 2. Encoding / scaling / imputation
# ----------------------------------------------------------------------------
def make_preprocessor(cols=None, scale=True):
    """ColumnTransformer on the CLEANED table.

    cols  : optional subset of ALL_FEATURES (for feature-group ablations)
    scale : True for linear / distance-based models (LogReg, SVC, LDA, PCA, KNN);
            False for trees / boosting.
    """
    cols = ALL_FEATURES if cols is None else list(cols)
    num = [c for c in cols if c in NUM_COLS]
    bin_ = [c for c in cols if c in BINARY_COLS]
    cat = [c for c in cols if c in CAT_COLS]

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    parts = []
    if num:
        parts.append(("num", Pipeline(num_steps), num))
    if bin_:
        parts.append(("bin", "passthrough", bin_))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))

    return ColumnTransformer(parts, verbose_feature_names_out=False).set_output(transform="pandas")


# ----------------------------------------------------------------------------
# 3. Full pipeline: raw rows -> probability
# ----------------------------------------------------------------------------
def build_pipeline(model, scale=True, cols=None, pca_components=None, sampler=None):
    """raw DataFrame -> BankCleaner -> preprocessor -> [PCA] -> [sampler] -> model

    scale          : standardise numeric columns (set False for tree models)
    cols           : optional feature subset (see FEATURE_GROUPS)
    pca_components : int or float (variance ratio) to add a PCA step; None = no PCA
    sampler        : an imblearn sampler (e.g. SMOTE). When given, an imblearn
                     Pipeline is used so resampling only touches training folds.
    """
    steps = [("clean", BankCleaner()),
             ("prep", make_preprocessor(cols, scale=scale))]
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=RANDOM_STATE)))
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline   # pip install imbalanced-learn
        steps.append(("sampler", sampler))
        steps.append(("model", model))
        return ImbPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)


# ----------------------------------------------------------------------------
# 4. Data loading and splits
# ----------------------------------------------------------------------------
def load_raw_data(path):
    """Read bank-additional-full.csv; remove the 12 exact duplicate rows
    (checked while `duration` is still present), build the 0/1 target and
    drop `duration`. Row order is preserved (it is time order in this file).

    Returns X (19 raw feature columns) and y (Series of 0/1).
    """
    df = pd.read_csv(path, sep=";")
    df = df.drop_duplicates().reset_index(drop=True)
    y = (df["y"] == "yes").astype(int)
    X = df.drop(columns=["y", "duration"])[RAW_FEATURES]
    return X, y


def random_split(X, y, test_size=0.20):
    """Stratified random split (main evaluation)."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def chronological_split(X, y, test_size=0.20):
    """Earliest rows train, latest rows test (stress test; positive rate shifts a lot)."""
    cut = int(len(X) * (1 - test_size))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


CV_RANDOM = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
CV_TIME = TimeSeriesSplit(n_splits=5)

# Use with cross_validate(..., scoring=SCORING). PR-AUC is the headline metric.
SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc",
           "f1": "f1", "precision": "precision", "recall": "recall"}


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
def evaluate(pipe, X, y, threshold=0.5):
    """Metrics on a held-out set at a given decision threshold."""
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_f1_threshold(y_true, proba):
    """Threshold maximising F1. Choose it on VALIDATION data / OOF predictions, never on test."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


# ----------------------------------------------------------------------------
# 6. Saving artifacts for the Streamlit app, and one-row prediction
# ----------------------------------------------------------------------------
def build_metadata(X_raw_train: pd.DataFrame, extra: dict | None = None) -> dict:
    """What the app needs to build its form: allowed categories, numeric ranges."""
    meta = {"raw_features": RAW_FEATURES, "categorical": {}, "numeric": {}}
    for c in ["job", "marital", "education", "default", "housing", "loan", "contact",
              "month", "day_of_week", "poutcome"]:
        meta["categorical"][c] = sorted(X_raw_train[c].astype(str).unique().tolist())
    for c in ["age", "campaign", "previous", "emp.var.rate", "cons.price.idx",
              "cons.conf.idx", "euribor3m", "nr.employed"]:
        s = X_raw_train[c]
        meta["numeric"][c] = {"min": float(s.min()), "max": float(s.max()),
                              "median": float(s.median())}
    s = X_raw_train["pdays"].replace(999, np.nan).dropna()
    meta["numeric"]["pdays"] = {"min": float(s.min()), "max": float(s.max()),
                                "median": float(s.median()),
                                "note": "999 / missing = not previously contacted"}
    meta["economic_presets"] = (
        X_raw_train[["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]]
        .drop_duplicates().round(3).to_dict(orient="records"))
    meta.update(extra or {})
    return meta


def save_artifacts(pipe, X_raw_train, out_dir="artifacts", extra=None):
    """Writes model.joblib (the WHOLE pipeline) and metadata.json."""
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(pipe, os.path.join(out_dir, "model.joblib"))
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(build_metadata(X_raw_train, extra), f, indent=2)
    print(f"Saved model.joblib and metadata.json to '{out_dir}/'")


def load_artifacts(out_dir="artifacts"):
    pipe = joblib.load(os.path.join(out_dir, "model.joblib"))
    with open(os.path.join(out_dir, "metadata.json")) as f:
        meta = json.load(f)
    return pipe, meta


def predict_one(pipe, row: dict, threshold=0.5):
    """row = dict of the 19 RAW features. Missing `pdays` -> use None or 999.
    Returns (probability_of_yes, predicted_class)."""
    df = pd.DataFrame([row])
    for c in RAW_FEATURES:
        if c not in df.columns:
            raise KeyError(f"missing input feature: {c}")
    proba = float(pipe.predict_proba(df[RAW_FEATURES])[0, 1])
    return proba, int(proba >= threshold)