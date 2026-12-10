"""
model_utils.py  –  tiny helpers shared by every model notebook.
Keeps all notebooks on the same protocol and writes to one shared results table.
Put it next to bank_pipeline.py.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import (PrecisionRecallDisplay, ConfusionMatrixDisplay,
                             average_precision_score)
import matplotlib.pyplot as plt
from bank_pipeline import SCORING, CV_RANDOM, best_f1_threshold

LOG = "../results/team_model_comparison.csv"      # the consolidated table for the report


def tune(name, pipe, grid, X, y, note="", log=LOG):
    """Grid-search with the shared CV + SCORING; refit on PR-AUC; log best row to `log`.
    Re-running a model replaces its row instead of duplicating it."""
    s = GridSearchCV(pipe, grid, scoring=SCORING, refit="pr_auc",
                     cv=CV_RANDOM, n_jobs=-1).fit(X, y)
    i = s.best_index_
    row = {"model": name,
           "params": str({k.replace("model__", ""): v for k, v in s.best_params_.items()}),
           **{f"cv_{m}": s.cv_results_[f"mean_test_{m}"][i] for m in SCORING},
           "cv_pr_auc_std": s.cv_results_["std_test_pr_auc"][i],
           "observations": note}
    old = pd.read_csv(log) if os.path.exists(log) else pd.DataFrame()
    if len(old):
        old = old[old["model"] != name]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(log, index=False)
    print(f"{name}: CV PR-AUC={row['cv_pr_auc']:.4f} ± {row['cv_pr_auc_std']:.4f} | {row['params']}")
    return s


def oof_report(model, X, y, name="model"):
    """Out-of-fold probabilities on the TRAIN set -> best-F1 threshold + PR curve + confusion matrix.
    No test data is touched, so this is safe for model selection."""
    oof = cross_val_predict(model, X, y, cv=CV_RANDOM, method="predict_proba", n_jobs=-1)[:, 1]
    thr = best_f1_threshold(y, oof)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    PrecisionRecallDisplay.from_predictions(y, oof, ax=ax[0], name=name)
    ax[0].axhline(y.mean(), ls="--", c="grey", label="no skill"); ax[0].legend()
    ax[0].set_title("Precision-Recall (out-of-fold, train)")
    ConfusionMatrixDisplay.from_predictions(y, (oof >= thr).astype(int), ax=ax[1], colorbar=False)
    ax[1].set_title(f"OOF confusion matrix @ thr={thr:.3f}")
    plt.tight_layout(); plt.show()
    print(f"OOF PR-AUC={average_precision_score(y, oof):.4f}   best-F1 threshold={thr:.3f}")
    return oof, thr
