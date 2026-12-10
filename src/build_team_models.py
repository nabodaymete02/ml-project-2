"""Fit the two team models that beat the models2.ipynb versions, for use in the app.

Settings and cut-offs are the ones recorded in notebooks 05 and 09; nothing is tuned here.
Run from the project folder:  python src/build_team_models.py     (a few seconds)
"""
from pathlib import Path

import joblib
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from bank_pipeline import RANDOM_STATE, build_pipeline, load_raw_data, random_split

ROOT = Path(__file__).resolve().parent.parent


def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-4, activation="relu", solver="adam", learning_rate_init=1e-3,
                         batch_size=256, max_iter=200, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=10, random_state=seed)


def main():
    X, y = load_raw_data(ROOT / "data" / "bank-additional-full.csv")
    X_train, _, y_train, _ = random_split(X, y)
    models = {
        "Neural network (MLP, 5-seed average)": {
            "pipeline": build_pipeline(VotingClassifier([(f"s{i}", mlp(i)) for i in range(5)], voting="soft")),
            "threshold": 0.213},
        "Decision tree": {
            "pipeline": build_pipeline(DecisionTreeClassifier(criterion="gini", min_samples_leaf=100, class_weight="balanced",
                                                              random_state=RANDOM_STATE), scale=False),
            "threshold": 0.696},
    }
    for item in models.values():
        item["pipeline"].fit(X_train, y_train)
    joblib.dump(models, ROOT / "models" / "team_models.joblib", compress=3)
    print("models/team_models.joblib written")


if __name__ == "__main__":
    main()
