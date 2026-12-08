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
3. Open `notebooks/01_eda_preprocessing.ipynb`.
4. Choose **Restart & Run All**.

## Status

- [x] Dataset identification and problem formulation
- [x] Exploratory data analysis
- [x] Preprocessing, train/test splits, leakage checks and dummy baseline
- [ ] Modelling and imbalance handling
- [ ] Campaign-variable analysis
- [ ] App
- [ ] Report
