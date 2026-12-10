"""Streamlit app: will a bank customer subscribe to a term deposit?

Run from the project folder:  streamlit run app.py
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))          # saved models import bank_features / bank_pipeline

from bank_features import RAW_FEATURES      # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
AVERAGE_RATE = 0.1127                          # share of customers who subscribed in the data
MONTHS = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
ECONOMY = {   # real combinations from the data set
    "High interest rates, 4.86% (most common)": (1.1, 93.994, -36.4, 4.857, 5191.0),
    "High interest rates, 4.96%": (1.4, 93.918, -42.7, 4.962, 5228.1),
    "Low interest rates, 1.29%": (-1.8, 92.893, -46.2, 1.291, 5099.1),
    "Very low interest rates, 0.74%": (-3.4, 92.431, -26.9, 0.739, 5017.5),
}
ECONOMY_COLS = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

st.set_page_config(page_title="Term deposit prediction", layout="wide")


@st.cache_resource
def load_model(name):
    return joblib.load(ROOT / "models" / f"{name}.joblib")


@st.cache_data
def load_table(name, **kwargs):
    return pd.read_csv(ROOT / "results" / f"{name}.csv", **kwargs)


def bar_chart(data, category, value, title, highlight=None, fmt=".3f", horizontal=True, sort="-x", labels=None):
    """One bar per category with a value label and tooltip. `highlight` names a True/False column."""
    colour = alt.value(BLUE)
    if highlight:
        names = labels or ("Other", "Highlighted")
        data = data.assign(group=data[highlight].map({False: names[0], True: names[1]}))
        colour = alt.Color("group:N", scale=alt.Scale(domain=list(names), range=[BLUE, ORANGE]),
                           legend=alt.Legend(title=None, orient="top"))
    tooltip = [alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", format=fmt)]
    cat_axis = alt.Axis(title=None, labelLimit=260, labelAngle=0, labelOverlap=False)
    val_axis = alt.Axis(title=None, format=fmt, grid=True)
    if sort == "-x":                      # an explicit order survives the layered, coloured chart
        sort = data.sort_values(value, ascending=False)[category].tolist()
    if horizontal:
        enc = {"y": alt.Y(f"{category}:N", sort=sort, axis=cat_axis), "x": alt.X(f"{value}:Q", axis=val_axis)}
        text = {"align": "left", "dx": 4}
        height = alt.Step(28)
    else:
        enc = {"x": alt.X(f"{category}:N", sort=sort, axis=cat_axis), "y": alt.Y(f"{value}:Q", axis=val_axis)}
        text = {"baseline": "bottom", "dy": -3}
        height = 260
    base = alt.Chart(data, title=title).encode(**enc)
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=colour, tooltip=tooltip)
    values = base.mark_text(**text).encode(text=alt.Text(f"{value}:Q", format=fmt))
    st.altair_chart((bars + values).properties(height=height), width="stretch")


def customer_form():
    """Collect one raw customer record, using the column names of the data set."""
    row = {}
    a, b, c = st.columns(3)
    with a:
        st.subheader("Customer")
        row["age"] = st.number_input("Age", 17, 98, 40)
        row["job"] = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                                          "self-employed", "services", "student", "technician", "unemployed", "unknown"])
        row["marital"] = st.selectbox("Marital status", ["married", "single", "divorced", "unknown"])
        row["education"] = st.selectbox("Education", ["university.degree", "high.school", "professional.course", "basic.9y",
                                                      "basic.6y", "basic.4y", "illiterate", "unknown"])
        row["default"] = st.selectbox("Has credit in default?", ["no", "unknown", "yes"])
        row["housing"] = st.selectbox("Has a housing loan?", ["no", "yes", "unknown"])
        row["loan"] = st.selectbox("Has a personal loan?", ["no", "yes", "unknown"])
    with b:
        st.subheader("This campaign")
        row["contact"] = st.selectbox("Contact type", ["cellular", "telephone"])
        row["month"] = st.selectbox("Month of call", MONTHS, index=MONTHS.index("may"))
        row["day_of_week"] = st.selectbox("Day of week", ["mon", "tue", "wed", "thu", "fri"])
        row["campaign"] = st.number_input("Number of this call (1 = first call)", 1, 56, 1,
                                          help="Calls to this customer in this campaign, including this one.")
        st.subheader("Earlier campaigns")
        if st.checkbox("Contacted in an earlier campaign"):
            row["previous"] = st.number_input("Number of earlier contacts", 1, 7, 1)
            row["poutcome"] = st.selectbox("Result of that campaign", ["failure", "success"])
            if st.checkbox("Days since last contact is known", value=row["poutcome"] == "success"):
                row["pdays"] = st.number_input("Days since last contact", 0, 27, 6)
            else:
                row["pdays"] = 999
        else:
            row.update(previous=0, poutcome="nonexistent", pdays=999)
    with c:
        st.subheader("Economic conditions")
        preset = st.selectbox("Period", list(ECONOMY))
        row.update(zip(ECONOMY_COLS, ECONOMY[preset]))
        st.dataframe(pd.DataFrame({"indicator": ECONOMY_COLS, "value": [f"{v:g}" for v in ECONOMY[preset]]}),
                     hide_index=True, width="stretch")
    return pd.DataFrame([row])[RAW_FEATURES]


try:
    best = load_model("best_model")
    second = load_model("logistic_regression")
    team_models = load_model("team_models")
except FileNotFoundError:
    st.error("Saved model not found. Run notebooks/models2.ipynb and then python src/build_team_models.py.")
    st.stop()

st.title("Term deposit subscription predictor")
st.caption(f"Predicts, before a call is made, whether a customer will subscribe. Model: {best['family']}. "
           "A course project, not a decision system.")

predict_tab, compare_tab, eval_tab, factors_tab, about_tab = st.tabs(
    ["Predict", "Model comparison", "Evaluation", "What matters", "About and limitations"])

with predict_tab:
    record = customer_form()
    threshold = best["threshold"]
    probability = float(best["pipeline"].predict_proba(record)[0, 1])

    st.divider()
    left, middle, right = st.columns(3)
    left.metric("Probability of subscribing", f"{probability:.1%}")
    middle.metric("Compared with the average customer", f"{probability / AVERAGE_RATE:.1f}x",
                  help=f"Average subscription rate in the data: {AVERAGE_RATE:.1%}")
    right.metric("Cut-off for a yes", f"{threshold:.1%}")
    if probability >= threshold:
        st.success(f"**Prediction: likely to subscribe. Worth calling.** The probability is at or above the cut-off of {threshold:.1%}.")
    else:
        st.info(f"**Prediction: unlikely to subscribe. Lower priority.** The probability is below the cut-off of {threshold:.1%}.")
    st.progress(min(probability, 1.0))

    st.markdown("**What the other models say about this customer**")
    views = []
    others = {"Logistic regression": second, **team_models}
    for name, item in others.items():
        score = float(item["pipeline"].predict_proba(record)[0, 1])
        views.append({"model": name, "score": f"{score:.1%}", "its own cut-off": f"{item['threshold']:.1%}",
                      "would call?": "yes" if score >= item["threshold"] else "no"})
    st.dataframe(pd.DataFrame(views), hide_index=True, width="stretch")
    st.caption("Compare each score with its own cut-off. The decision tree was trained with class weights, "
               "so its score is not a real probability.")

    with st.expander("What if this customer were called differently?"):
        x, y = st.columns(2)
        for column, field, values, title in [(x, "campaign", list(range(1, 11)), "Probability by call number"),
                                             (y, "month", MONTHS, "Probability by month")]:
            variants = pd.concat([record.assign(**{field: v}) for v in values], ignore_index=True)
            out = pd.DataFrame({field: [str(v) for v in values],
                                "probability": best["pipeline"].predict_proba(variants)[:, 1]})
            with column:
                bar_chart(out, field, "probability", title, fmt=".0%", horizontal=False, sort=None)
        st.caption("These show how the model's output changes. They do not prove that changing the call would change the customer's decision.")

with compare_tab:
    leaders = load_table("best_models")
    bar_chart(leaders, "family", "cv_pr_auc", "Cross-validation PR-AUC, best version of each model",
              highlight="chosen", labels=("Other models", "Chosen model"))
    st.caption(f"Higher is better. A random guess scores about {AVERAGE_RATE:.3f}. The top few models are practically tied; "
               "the chosen model was fixed by scoring on new folds.")
    table = leaders[["family", "setting", "source", "cv_pr_auc"]].rename(columns={"family": "model", "cv_pr_auc": "CV PR-AUC"})
    st.dataframe(table.round(4), hide_index=True, width="stretch")
    with st.expander("Scores recorded in the team notebooks"):
        st.dataframe(load_table("team_recorded_cv"), hide_index=True, width="stretch")
    st.subheader("Test set results (random split)")
    test = load_table("test_results")
    test = test[test["split"] == "random_stratified"].drop(columns=["split", "chosen"])
    st.dataframe(test.round(3), hide_index=True, width="stretch")
    st.subheader("Handling class imbalance (training data)")
    st.dataframe(load_table("imbalance").round(3), hide_index=True, width="stretch")
    with st.expander("Every tuned configuration"):
        st.dataframe(load_table("cv_comparison").drop(columns="seconds").round(4), hide_index=True, width="stretch")

with eval_tab:
    metrics = best["test_metrics"]
    st.subheader("Performance on 8,236 customers the model never trained on")
    for column, key in zip(st.columns(6), ["PR-AUC", "ROC-AUC", "precision", "recall", "F1", "accuracy"]):
        column.metric(key, f"{metrics[key]:.3f}")
    st.caption("Always answering 'no' would score 0.887 accuracy while finding no subscribers, so PR-AUC is the main measure.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Confusion matrix**")
        st.dataframe(load_table("confusion_matrix", index_col=0), width="stretch")
    with b:
        st.markdown("**Calling the highest-scored customers first**")
        gains = load_table("gains")
        st.dataframe(pd.DataFrame({"customers called": gains["called"].map("{:.0%}".format),
                                   "subscribers reached": gains["reached"].map("{:.1%}".format),
                                   "times better than random": gains["lift"].map("{:.2f}".format)}),
                     hide_index=True, width="stretch")

with factors_tab:
    importance = load_table("permutation_importance").rename(columns={"Unnamed: 0": "feature"})
    campaign_fields = ["contact", "month", "day_of_week", "campaign", "pdays", "pdays_recorded",
                       "previous", "previously_contacted", "poutcome"]
    importance["is_campaign"] = importance["feature"].isin(campaign_fields)
    bar_chart(importance.head(12), "feature", "drop_in_pr_auc", "Feature importance: drop in PR-AUC when shuffled",
              highlight="is_campaign", labels=("Customer or economy", "Campaign variable"))
    st.markdown("**Effect of removing a whole group of variables** (gradient boosting, cross-validation)")
    ablation = load_table("campaign_ablation")
    st.dataframe(ablation.round(4), hide_index=True, width="stretch")
    st.caption("These are associations in past data, not proof of cause: the bank chose whom to call and when.")

with about_tab:
    st.markdown(f"""
### The problem
A bank phones customers to offer a term deposit. Only about 11% subscribe. This model ranks customers **before the call**
so that the team can contact the most promising ones first.

### Data
UCI Bank Marketing, `bank-additional-full.csv` (Portuguese bank, 2008 to 2010), licence CC BY 4.0.
S. Moro, P. Cortez and P. Rita (2014), *Decision Support Systems*.

### Intended use
To help prioritise a call list in a course demonstration. It should not be used to refuse anyone a product.

### Limitations
- Precision is about 47%: roughly half of the customers it recommends do not subscribe.
- It is much weaker on later time periods than on a random split, because the economy changed during the data. Retrain on recent data.
- Economic indicators partly act as a stand-in for the date.
- It learned only from customers the bank chose to call.
- `duration` (length of the call) is left out on purpose: it is not known before calling.
- It uses personal attributes such as age, job and marital status. Check fairness and consent before any real use.

Cut-off used for the yes/no answer: **{best['threshold']:.1%}**, chosen on training data to balance precision and recall (F1).
""")
