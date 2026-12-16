import streamlit as st
import pandas as pd

st.set_page_config(page_title="PayerGuard | Healthcare Fraud Analytics", page_icon="🛡️", layout="wide")

st.title("🛡️ PayerGuard")
st.subheader("Healthcare Claims Fraud Detection — Project Dashboard")
st.caption("An educational machine-learning demonstration using synthetic healthcare claims data.")

st.warning("Important: This project uses synthetic data. A model flag is an investigation signal, not proof of fraud. These results do not establish real-world performance.")

st.header("Project at a glance")
st.write("PayerGuard demonstrates an eight-step workflow covering synthetic data generation, exploratory analysis, fair-amount estimation, provider profiling, clustering, fraud classification, held-out evaluation, and explainable AI.")

steps = [
    ("1", "Synthetic data generation", "Generate sample healthcare claims and provider records."),
    ("2", "Exploratory data analysis", "Explore the data and prepare train, validation, and test splits."),
    ("3", "Linear Regression", "Estimate expected claim amounts and calculate overbilling gaps."),
    ("4", "PCA", "Reduce provider-level billing behaviour features."),
    ("5", "K-Means clustering", "Group providers by billing patterns."),
    ("6", "XGBoost classification", "Train a fraud classifier and tune its decision threshold."),
    ("7", "Held-out test evaluation", "Evaluate the selected model on 4,000 unseen test claims."),
    ("8", "SHAP explainability", "Explain global feature influence and an individual prediction.")
]
with st.expander("View the eight project stages", expanded=False):
    for n, title, desc in steps:
        st.markdown(f"**Step {n}: {title}** — {desc}")

st.header("Step 7 — Held-out test results")
st.write("Evaluation on 4,000 held-out synthetic claims at a classification threshold of 0.70.")

cols = st.columns(4)
metrics = [
    ("Accuracy", "94.80%"),
    ("Fraud precision", "44.04%"),
    ("Fraud recall", "45.95%"),
    ("Fraud F1-score", "44.97%"),
    ("ROC-AUC", "86.68%"),
    ("PR-AUC", "49.69%"),
    ("Threshold", "0.70"),
    ("Test claims", "4,000"),
]
for i, (label, value) in enumerate(metrics):
    with cols[i % 4]:
        st.metric(label, value)

st.subheader("Confusion matrix")
st.caption("Rows are actual labels; columns are model predictions.")
cm = pd.DataFrame(
    [[3707, 108], [100, 85]],
    index=["Actual: Not Fraud", "Actual: Fraud"],
    columns=["Predicted: Not Fraud", "Predicted: Fraud"]
)
st.dataframe(cm, use_container_width=True)

c1, c2, c3 = st.columns(3)
c1.metric("True negatives", "3,707")
c2.metric("False positives", "108")
c3.metric("False negatives", "100")
st.metric("True positives", "85")

st.info("Interpretation: the model identified 85 of 185 fraud-labelled test claims and missed 100. It also incorrectly flagged 108 non-fraud claims. Accuracy alone is not sufficient, especially with imbalanced data.")

st.header("Step 8 — Explainable AI example")
st.write("The SHAP workflow produces global feature-importance and summary plots, plus a local explanation for one selected validation claim.")
claim = pd.DataFrame([{
    "Claim ID": "C000905",
    "Actual label": "Not fraud (0)",
    "Model fraud probability": "79.81%",
    "Model prediction": "Fraud (1)",
    "Decision threshold": "70%"
}])
st.dataframe(claim, use_container_width=True)
st.warning("This example is a false positive: the claim is labelled non-fraud, although the model flagged it. SHAP explains feature contributions; it does not prove fraud or intent.")

st.header("Technology")
st.write("Python · Pandas · Scikit-learn · XGBoost · PCA · K-Means · SHAP · Streamlit")

st.markdown("---")
st.markdown("**Source code:** [PayerGuard on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard)")
st.caption("Project demonstration only. Synthetic data is used; no real patient or insurance-claim records are presented.")
