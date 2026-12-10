"""Stateless data cleaning and feature engineering shared by the notebook and the app.

Nothing here learns from data, so applying it before a train/validation split cannot leak.
It must stay importable: the saved model refers to these functions when it is unpickled.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# Columns a caller supplies, with the names used in bank-additional-full.csv (`duration` is not an input)
RAW_FEATURES = ["age", "job", "marital", "education", "default", "housing", "loan", "contact", "month",
                "day_of_week", "campaign", "pdays", "previous", "poutcome", "emp.var.rate",
                "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def clean_raw(df):
    """Raw rows -> the 21 features defined in 01_eda_preprocessing.ipynb. Safe to apply to cleaned rows too."""
    d = df[[c for c in df.columns if c in RAW_FEATURES or c in ("previously_contacted", "pdays_recorded")]].copy()
    d["education"] = d["education"].replace({"illiterate": "basic.4y"})
    d["default"] = d["default"].replace({"unknown": "unknown_or_yes", "yes": "unknown_or_yes"})
    d["campaign"] = d["campaign"].clip(upper=10)
    d["pdays"] = d["pdays"].astype(float).replace(999, np.nan)
    d["previously_contacted"] = (d["previous"] > 0).astype(int)
    d["pdays_recorded"] = d["pdays"].notna().astype(int)
    return d


def add_features(df):
    """Extra candidate features. Each one is a row-wise rule suggested by the EDA."""
    d = df.copy()
    d["age_band"] = pd.cut(d["age"], [0, 25, 30, 40, 50, 60, 200],
                           labels=["<=25", "26-30", "31-40", "41-50", "51-60", "60+"]).astype(str)
    d["campaign_log"] = np.log(d["campaign"])
    d["unknown_count"] = sum((d[c].astype(str).str.startswith("unknown")).astype(int)
                             for c in ["job", "marital", "education", "default", "housing", "loan"])
    d["contact_month"] = d["contact"].astype(str) + "_" + d["month"].astype(str)
    d["pdays_within_week"] = (d["pdays"] <= 7).astype(int)
    d["previous_success"] = (d["poutcome"] == "success").astype(int)
    return d


ENGINEERED_NUM = ["campaign_log", "unknown_count"]
ENGINEERED_BIN = ["pdays_within_week", "previous_success"]
ENGINEERED_CAT = ["age_band", "contact_month"]


class ClusterFeatures(BaseEstimator, TransformerMixin):
    """Appends K-Means distances or GMM memberships to the inputs (fitted inside each CV fold)."""

    def __init__(self, kind="kmeans", k=5, random_state=42):
        self.kind, self.k, self.random_state = kind, k, random_state

    def fit(self, X, y=None):
        Xv = np.asarray(X)
        model = (KMeans(self.k, n_init=5, random_state=self.random_state) if self.kind == "kmeans"
                 else GaussianMixture(self.k, covariance_type="diag", random_state=self.random_state))
        self.model_ = model.fit(Xv)
        return self

    def transform(self, X):
        Xv = np.asarray(X)
        extra = self.model_.transform(Xv) if self.kind == "kmeans" else self.model_.predict_proba(Xv)
        return np.hstack([Xv, extra])
