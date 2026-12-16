import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="PayerGuard | Healthcare Claims Fraud Analytics",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ PayerGuard")
st.subheader("Healthcare Claims Fraud Detection — Interactive Project Dashboard")
st.caption(
    "An educational eight-step machine-learning demonstration using synthetic healthcare claims data."
)
st.warning(
    "Important: This project uses synthetic data. A model flag is an investigation signal, "
    "not proof of fraud. These results do not establish real-world performance."
)

# Navigation
pages = [
    "Overview",
    "Steps 1–4: Data & profiling",
    "Step 5: K-Means",
    "Step 6: XGBoost",
    "Step 7: Test evaluation",
    "Step 8: SHAP explainability",
    "Data & downloads",
]
page = st.sidebar.radio("Explore PayerGuard", pages)
st.sidebar.markdown("---")
st.sidebar.markdown("[View source code on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard)")
st.sidebar.caption("Synthetic demonstration only")


def show_image(filename: str, caption: str):
    path = REPORTS / filename
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Report image not found in repository: reports/{filename}")


def show_csv(filename: str, label: str, preview: bool = True):
    path = DATA / filename
    if not path.is_file():
        path = REPORTS / filename
    if path.is_file():
        data = pd.read_csv(path)
        st.download_button(
            f"Download {label}",
            data=path.read_bytes(),
            file_name=filename,
            mime="text/csv",
            key=f"download_{filename}",
        )
        if preview:
            st.caption(f"{label} — preview")
            st.dataframe(data.head(20), use_container_width=True)
    else:
        st.info(f"File not found in repository: {filename}")


def show_json_metrics(filename: str):
    path = REPORTS / filename
    if path.is_file():
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
            st.json(metrics)
        except (json.JSONDecodeError, OSError):
            st.warning(f"Could not read {filename}.")


if page == "Overview":
    st.header("Project at a glance")
    st.write(
        "PayerGuard demonstrates a complete workflow: synthetic data generation, "
        "exploratory analysis, expected-amount estimation, provider profiling, clustering, "
        "fraud classification, held-out testing, and explainable AI."
    )

    stages = [
        ("1", "Synthetic data generation", "Create synthetic healthcare claims and provider records."),
        ("2", "Exploratory data analysis", "Inspect data and prepare training, validation, and test splits."),
        ("3", "Linear Regression", "Estimate expected claim amounts and calculate overbilling gaps."),
        ("4", "PCA", "Reduce provider-level billing-behaviour features."),
        ("5", "K-Means clustering", "Group providers by billing patterns."),
        ("6", "XGBoost classification", "Train a fraud classifier and tune its decision threshold."),
        ("7", "Held-out test evaluation", "Evaluate the selected model on 4,000 unseen synthetic claims."),
        ("8", "SHAP explainability", "Explain global feature influence and an individual prediction."),
    ]
    for number, name, description in stages:
        with st.expander(f"Step {number}: {name}"):
            st.write(description)

    st.header("Step 7 — Key test results")
    st.caption("Held-out synthetic test set; decision threshold 0.70.")
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Accuracy", "Fraud precision", "Fraud recall", "Fraud F1-score"],
        ["94.80%", "44.04%", "45.95%", "44.97%"],
    ):
        col.metric(label, value)
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["ROC-AUC", "PR-AUC", "Threshold", "Test claims"],
        ["86.68%", "49.69%", "0.70", "4,000"],
    ):
        col.metric(label, value)

    st.info(
        "The model identified 85 of 185 fraud-labelled test claims, missed 100, "
        "and incorrectly flagged 108 non-fraud claims. Accuracy alone is not sufficient "
        "for an imbalanced classification problem."
    )
    st.markdown("Use the navigation menu to explore the detailed results, charts, and downloadable files for each step.")

elif page == "Steps 1–4: Data & profiling":
    st.header("Steps 1–4 — Data preparation and provider profiling")
    with st.expander("Step 1 — Synthetic data generation", expanded=True):
        st.write(
            "Synthetic healthcare claim and provider records are generated for this educational "
            "project. They are not real patient, provider, or insurance records."
        )
        show_csv("claims.csv", "Synthetic claims dataset", preview=False)
    with st.expander("Step 2 — Exploratory data analysis and splitting", expanded=True):
        st.write(
            "The dataset is explored and separated into training, validation, and test subsets. "
            "The test set is held out for final evaluation and is not used for model training "
            "or threshold selection."
        )
        split_cols = st.columns(3)
        for col, filename, label in zip(
            split_cols, ["train.csv", "val.csv", "test.csv"],
            ["Training data", "Validation data", "Test data"]
        ):
            path = DATA / filename
            if path.is_file():
                col.metric(label, f"{len(pd.read_csv(path)):,} rows")
            else:
                col.caption(f"{label}: file not found")
    with st.expander("Step 3 — Linear Regression fair-amount estimation", expanded=True):
        st.write(
            "Linear Regression estimates an expected claim amount. The difference between "
            "the submitted amount and estimated fair amount is used as an overbilling-gap feature "
            "for further analysis. It is an analytical signal, not evidence of fraud."
        )
    with st.expander("Step 4 — PCA provider profiling", expanded=True):
        st.write(
            "Principal Component Analysis (PCA) reduces provider-level billing-behaviour "
            "features into fewer dimensions to support pattern analysis."
        )
        show_csv("provider_pcs.csv", "Provider PCA output")

elif page == "Step 5: K-Means":
    st.header("Step 5 — K-Means provider clustering")
    st.write(
        "K-Means groups providers with similar billing patterns. Clusters can help prioritize "
        "review, but a high-risk-looking cluster is not proof that a provider committed fraud."
    )
    c1, c2 = st.columns(2)
    with c1:
        show_image("step5_elbow.png", "Elbow method — within-cluster variation")
    with c2:
        show_image("step5_silhouette.png", "Silhouette analysis — cluster separation")
    show_image("step5_provider_clusters.png", "Provider clusters")
    show_csv("kmeans_scores.csv", "K-Means evaluation scores")
    show_csv("provider_clusters.csv", "Provider cluster assignments")

elif page == "Step 6: XGBoost":
    st.header("Step 6 — XGBoost fraud classification")
    st.write(
        "XGBoost is trained to classify claims. A separate threshold-tuning stage compares "
        "decision thresholds using validation predictions. The validation set is used for "
        "model selection; the held-out test set is reserved for Step 7."
    )
    c1, c2 = st.columns(2)
    with c1:
        show_image("step6_confusion_matrix.png", "Validation confusion matrix")
    with c2:
        show_image("step6_roc_curve.png", "Validation ROC curve")
    show_image("step6_precision_recall_curve.png", "Validation precision-recall curve")
    st.subheader("Training / validation metrics")
    show_json_metrics("step6_metrics.json")
    show_csv("step6_1_threshold_comparison.csv", "Threshold comparison")
    show_csv("step6_validation_predictions.csv", "Validation predictions")

elif page == "Step 7: Test evaluation":
    st.header("Step 7 — Held-out test evaluation")
    st.write(
        "The selected model is evaluated on 4,000 held-out synthetic test claims. "
        "The test set was not used to train the model or tune the threshold."
    )
    cols = st.columns(4)
    for col, label, value in zip(
        cols,
        ["Accuracy", "Fraud precision", "Fraud recall", "Fraud F1-score"],
        ["94.80%", "44.04%", "45.95%", "44.97%"],
    ):
        col.metric(label, value)
    cols = st.columns(4)
    for col, label, value in zip(
        cols, ["ROC-AUC", "PR-AUC", "Threshold", "Test claims"],
        ["86.68%", "49.69%", "0.70", "4,000"]
    ):
        col.metric(label, value)
    show_image("step7_test_confusion_matrix.png", "Held-out test confusion matrix")
    st.subheader("Confusion matrix values")
    cm = pd.DataFrame(
        [[3707, 108], [100, 85]],
        index=["Actual: Not Fraud", "Actual: Fraud"],
        columns=["Predicted: Not Fraud", "Predicted: Fraud"],
    )
    st.dataframe(cm, use_container_width=True)
    a, b, c, d = st.columns(4)
    a.metric("True negatives", "3,707")
    b.metric("False positives", "108")
    c.metric("False negatives", "100")
    d.metric("True positives", "85")
    st.subheader("Metrics file")
    show_json_metrics("step7_test_metrics.json")
    show_csv("step7_test_predictions.csv", "Held-out test predictions")
    st.warning(
        "The model found 85 of 185 fraud-labelled test claims and missed 100. "
        "It also flagged 108 non-fraud claims. The high accuracy is influenced by class "
        "imbalance; precision and recall must also be considered."
    )

elif page == "Step 8: SHAP explainability":
    st.header("Step 8 — SHAP explainable AI")
    st.write(
        "SHAP (SHapley Additive exPlanations) helps describe how model features contribute "
        "to predictions. Global plots summarize feature influence across a sample; the local "
        "plot explains one selected claim."
    )
    show_image("step8_shap_feature_importance.png", "Global SHAP feature importance")
    show_image("step8_shap_summary.png", "SHAP summary (beeswarm) plot")
    show_image("step8_shap_individual_claim.png", "Local explanation for one claim")
    st.subheader("Explained claim example")
    show_csv("step8_explained_claim.csv", "Explained claim details")
    st.warning(
        "The displayed example is a false positive: claim C000905 is labelled non-fraud, "
        "but the model predicted fraud at a probability of 79.81%, above the 70% threshold. "
        "An explanation describes model behaviour; it does not prove fraud or intent."
    )

elif page == "Data & downloads":
    st.header("Data and downloadable project outputs")
    st.write(
        "The files below are synthetic project artifacts committed to the GitHub repository. "
        "Download only for educational review; do not interpret model flags as confirmed fraud."
    )
    st.subheader("Data files")
    for filename, label in [
        ("claims.csv", "Synthetic claims"),
        ("provider_pcs.csv", "Provider PCA features"),
        ("provider_clusters.csv", "Provider cluster assignments"),
        ("kmeans_scores.csv", "K-Means scores"),
        ("step6_validation_predictions.csv", "Validation predictions"),
        ("step7_test_predictions.csv", "Held-out test predictions"),
    ]:
        show_csv(filename, label, preview=False)
    st.subheader("Report files")
    for filename, label in [
        ("step6_1_threshold_comparison.csv", "Threshold comparison"),
        ("step8_explained_claim.csv", "Explained claim"),
    ]:
        show_csv(filename, label, preview=False)

st.markdown("---")
st.markdown(
    "**Source code:** [PayerGuard on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard) "
    "| **Project dashboard:** [payerguard.streamlit.app](https://payerguard.streamlit.app/)"
)
st.caption(
    "Project demonstration only. Synthetic data is used; no real patient or insurance-claim "
    "records are presented. Results do not establish real-world performance."
)
