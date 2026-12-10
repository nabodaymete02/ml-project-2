# Bank Term-Deposit Subscription Prediction

This project predicts whether a bank customer will subscribe to a term deposit, using the UCI Bank Marketing data on phone campaigns run by a Portuguese bank (May 2008 to November 2010). It is a binary classification problem with strong class imbalance (11.27% positives). The prediction is assumed to be made before the call, so call `duration` is excluded to avoid target leakage. The project also studies how campaign-related variables relate to subscription.

## Dataset

- Source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), file `bank-additional-full.csv` (41,188 rows, 21 columns)
- Licence: CC BY 4.0
- Citation: S. Moro, P. Cortez, P. Rita (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing*. Decision Support Systems. https://doi.org/10.1016/j.dss.2014.03.001

The data is not stored in this repository. See [data/README.md](data/README.md).

## How to run

1. `pip install -r requirements.txt`
2. Download the data as described in [data/README.md](data/README.md).
3. Open `notebooks/01_eda_preprocessing.ipynb` and choose **Restart & Run All**.
4. Do the same for `notebooks/models2.ipynb` (about 17 minutes on 2 cores). It writes `models/` and `results/`.
5. `python src/build_team_models.py` fits the neural network and decision tree shown in the app (a few seconds).

Notebooks `02` to `09` hold the team experiments, one per model: logistic regression, LDA, naive Bayes, decision tree, random forest, gradient boosting, SVM (including the exact RBF kernel) and neural network.
`results/best_models.csv` lists the version kept for each model; `results/team_recorded_cv.csv` has all team scores.
The report is in `report/`.

To load the saved model, put `src/` on the Python path, then `joblib.load("models/best_model.joblib")`.

## Run the app

From the project folder:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app uses the saved models in `models/` and the tables in `results/`, so it does not need the data file or a retrain.

## Status

- [x] Dataset identification and problem formulation
- [x] Exploratory data analysis
- [x] Preprocessing, train/test splits, leakage checks and dummy baseline
- [x] Modelling and imbalance handling
- [x] Campaign-variable analysis
- [x] App
- [x] Report
