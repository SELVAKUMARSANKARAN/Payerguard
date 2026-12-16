import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="PayerGuard | Healthcare Claims Fraud Analytics", page_icon="🛡️", layout="wide")
st.title("🛡️ PayerGuard")
st.subheader("Healthcare Claims Fraud Detection — Interactive Project Dashboard")
st.caption("An educational eight-step machine-learning demonstration using synthetic healthcare claims data.")
st.warning("Important: This project uses synthetic data. A model flag is an investigation signal, not proof of fraud. These results do not establish real-world performance.")

pages = [
    "Overview",
    "Step 1: Synthetic data",
    "Step 2: EDA & data splitting",
    "Step 3: Linear Regression",
    "Step 4: PCA provider profiling",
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
        st.download_button(f"Download {label}", data=path.read_bytes(), file_name=filename, mime="text/csv", key=f"download_{filename}")
        if preview:
            st.caption(f"{label} — preview")
            st.dataframe(data.head(20), use_container_width=True)
    else:
        st.info(f"File not found in repository: {filename}")


def show_json_metrics(filename: str):
    path = REPORTS / filename
    if path.is_file():
        try:
            st.json(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            st.warning(f"Could not read {filename}.")


if page == "Overview":
    st.header("Project at a glance")
    st.write("PayerGuard demonstrates an eight-step workflow: synthetic data generation, exploratory analysis and data splitting, expected-amount estimation, provider profiling, clustering, fraud classification, held-out testing, and explainable AI.")
    st.subheader("The eight project steps")
    stages = [
        ("1", "Synthetic data generation", "Create 20,000 artificial healthcare claims linked to 300 synthetic providers."),
        ("2", "EDA and data splitting", "Inspect claim fields and create stratified training, validation, and test datasets."),
        ("3", "Linear Regression", "Learn expected billed amounts from non-fraud-labelled training claims and calculate an overbilling gap."),
        ("4", "PCA provider profiling", "Summarize provider billing behaviour and reduce the profile to three principal components."),
        ("5", "K-Means clustering", "Group providers with similar billing patterns."),
        ("6", "XGBoost classification", "Train a fraud classifier and tune its decision threshold using validation data."),
        ("7", "Held-out test evaluation", "Evaluate the selected model on 4,000 unseen synthetic claims."),
        ("8", "SHAP explainability", "Explain global feature influence and an individual prediction."),
    ]
    for number, name, description in stages:
        st.markdown(f"**Step {number} — {name}**")
        st.write(description)
    st.header("Step 7 — Key test results")
    st.caption("Held-out synthetic test set; decision threshold 0.70.")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Accuracy", "Fraud precision", "Fraud recall", "Fraud F1-score"], ["94.80%", "44.04%", "45.95%", "44.97%"]):
        col.metric(label, value)
    cols = st.columns(4)
    for col, label, value in zip(cols, ["ROC-AUC", "PR-AUC", "Threshold", "Test claims"], ["86.68%", "49.69%", "0.70", "4,000"]):
        col.metric(label, value)
    st.info("The model identified 85 of 185 fraud-labelled test claims, missed 100, and incorrectly flagged 108 non-fraud claims. Accuracy alone is not sufficient for an imbalanced classification problem.")
    st.markdown("Choose any individual step from the left navigation to explore its method and outputs.")

elif page == "Step 1: Synthetic data":
    st.header("Step 1 — Synthetic healthcare claims generation")
    st.subheader("Objective")
    st.write("Create a reproducible artificial claims dataset so the full fraud-analytics workflow can be demonstrated without using real patient, provider, or insurance records.")
    st.subheader("How the data is generated")
    st.markdown("""
- **20,000 synthetic claims** are generated using a fixed random seed (42), so rerunning the script reproduces the dataset.
- Claims are associated with **300 synthetic providers** across five specialties: Primary Care, Cardiology, Orthopedics, Dermatology, and Physical Therapy.
- Claim fields include service setting, evaluation/management level, procedures, units, diagnosis count, travel distance, visit interval, and billed amount.
- The generator plants illustrative patterns labelled as upcoding, unbundling, and phantom-type activity, and adds some random fraud-label noise.
- Billed amounts are simulated from specialty and service characteristics, with additional inflation applied to generated fraud-labelled claims.
""")
    st.subheader("Why synthetic data?")
    st.write("It allows the workflow to be tested and shared safely for learning. The patterns and labels are designed by the project generator; they are not a representation of verified real-world fraud.")
    claims_path = DATA / "claims.csv"
    if claims_path.is_file():
        claims = pd.read_csv(claims_path)
        a, b, c = st.columns(3)
        a.metric("Claims", f"{len(claims):,}")
        b.metric("Columns", f"{len(claims.columns):,}")
        if "provider_id" in claims:
            c.metric("Providers represented", f"{claims['provider_id'].nunique():,}")
        st.subheader("Dataset fields and sample")
        st.write("Each row represents one synthetic healthcare claim.")
        st.dataframe(claims.head(10), use_container_width=True)
        st.download_button("Download synthetic claims CSV", data=claims_path.read_bytes(), file_name="claims.csv", mime="text/csv")
    else:
        st.info("The file data/claims.csv was not found in the deployed repository.")
    st.subheader("Source script")
    st.code("src/generate_data.py", language="text")

elif page == "Step 2: EDA & data splitting":
    st.header("Step 2 — Exploratory data analysis and data splitting")
    st.subheader("Objective")
    st.write("Inspect the generated claims, understand the available fields and fraud-label distribution, and divide the data into separate subsets for model development and final evaluation.")
    st.subheader("Exploratory analysis performed")
    st.markdown("""
- Inspected the first rows and dataset structure using Pandas.
- Checked column types and non-null counts.
- Counted fraud and non-fraud labels and compared selected claim characteristics by label.
- Used stratified splitting so the fraud proportion remains similar across the three subsets.
""")
    st.subheader("Train / validation / test split")
    split_data = [
        {"Dataset": "Training", "Rows": "12,000", "Share": "60%", "Purpose": "Fit models"},
        {"Dataset": "Validation", "Rows": "4,000", "Share": "20%", "Purpose": "Compare models and tune threshold"},
        {"Dataset": "Test", "Rows": "4,000", "Share": "20%", "Purpose": "Final evaluation only"},
    ]
    st.dataframe(pd.DataFrame(split_data), hide_index=True, use_container_width=True)
    st.info("The split uses stratification on is_fraud and random_state=42. The test set is held aside and is not used for model training or threshold selection.")
    st.subheader("Available split files")
    cols = st.columns(3)
    for col, filename, label in zip(cols, ["train.csv", "val.csv", "test.csv"], ["Training data", "Validation data", "Test data"]):
        path = DATA / filename
        if path.is_file():
            data = pd.read_csv(path)
            col.metric(label, f"{len(data):,} rows")
            col.download_button(f"Download {filename}", data=path.read_bytes(), file_name=filename, mime="text/csv", key=f"split_{filename}")
        else:
            col.caption(f"{filename} not found")
    st.subheader("Source notebook")
    st.markdown("[Open EDA and splitting notebook on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard/blob/main/notebooks/01_eda_and_split.ipynb)")

elif page == "Step 3: Linear Regression":
    st.header("Step 3 — Linear Regression: expected claim amount")
    st.subheader("Objective")
    st.write("Estimate an expected billed amount for each claim based on its service characteristics. The difference between the actual billed amount and this estimate becomes the overbilling_gap feature used in later provider analysis.")
    st.subheader("Model development")
    st.markdown("""
1. Load the training and validation datasets.
2. Train the regression model using only training claims labelled non-fraud.
3. Use numeric features: evaluation/management level, number of procedures, units, and diagnosis count.
4. One-hot encode specialty and place of service.
5. Fit a Linear Regression pipeline to estimate billed_amount.
6. Evaluate on non-fraud-labelled validation claims using MAE, MSE, RMSE, and R².
7. Apply the model to validation claims and calculate actual billed amount minus expected amount.
""")
    st.subheader("Key concept: overbilling gap")
    st.latex(r"\text{overbilling\_gap} = \text{billed\_amount} - \text{expected\_amount}")
    st.write("A positive gap means the submitted amount is above the model estimate; a negative gap means it is below. A large positive gap may warrant review, but it is not proof of fraud.")
    st.subheader("Regularization comparison")
    st.write("The script also compares Ridge Regression (L2 regularization) and Lasso Regression (L1 regularization) against the basic Linear Regression model on validation data.")
    st.subheader("Outputs")
    st.markdown("""
- Trained model: models/linear_regression.joblib
- The overbilling_gap is calculated in the validation data for use in subsequent analysis.
- Step 4 reuses the saved model to calculate provider-level billing profiles.
""")
    st.caption("The script prints validation metrics during execution; no separate Step 3 metrics report is currently published.")
    st.subheader("Source script")
    st.markdown("[Open Step 3 Python script on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard/blob/main/src/step3_linear_regression.py)")

elif page == "Step 4: PCA provider profiling":
    st.header("Step 4 — Principal Component Analysis (PCA)")
    st.subheader("Objective")
    st.write("Convert claim-level activity into one summary profile per provider, then reduce the many provider-behaviour measurements into three principal components. These components are passed to Step 5 for K-Means clustering.")
    st.subheader("How the provider profile is built")
    st.markdown("""
1. Load the training claims and the saved Step 3 Linear Regression model.
2. Calculate an overbilling gap for each training claim.
3. Group claims by provider to create one row per provider.
4. Calculate ten profile measurements: claim count, average evaluation/management level, percentage of high-level visits, average procedures, percentage with modifier 59, average units, average travel distance, average days since previous visit, percentage of weekend claims, and average overbilling gap.
5. Standardize the profile features using StandardScaler because PCA is sensitive to different scales.
6. Inspect explained variance and feature loadings, then retain three principal components.
""")
    st.subheader("What PCA does")
    st.write("PCA creates new combined variables called principal components. The first component captures the largest share of variation in the provider profiles; the next components capture further variation while remaining orthogonal to earlier components.")
    st.subheader("Important distinction")
    st.write("The fraud labels are not used to fit PCA. The script performs a separate sanity-check comparison after the PCA transformation; that comparison does not train the PCA model.")
    st.subheader("Outputs")
    st.markdown("""
- Saved transformation: models/pca.joblib (scaler, PCA model, and input column names).
- Provider coordinates: data/provider_pcs.csv with PC1, PC2, and PC3.
- These three values are used as input for Step 5 K-Means clustering.
""")
    show_csv("provider_pcs.csv", "Provider PCA coordinates")
    st.subheader("Source script")
    st.markdown("[Open Step 4 Python script on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard/blob/main/src/step4_pca.py)")

elif page == "Step 5: K-Means":
    st.header("Step 5 — K-Means provider clustering")
    st.write("K-Means groups providers with similar billing patterns. Clusters can help prioritize review, but a high-risk-looking cluster is not proof that a provider committed fraud.")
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
    st.write("XGBoost is trained to classify claims. A separate threshold-tuning stage compares decision thresholds using validation predictions. The validation set is used for model selection; the held-out test set is reserved for Step 7.")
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
    st.write("The selected model is evaluated on 4,000 held-out synthetic test claims. The test set was not used to train the model or tune the threshold.")
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Accuracy", "Fraud precision", "Fraud recall", "Fraud F1-score"], ["94.80%", "44.04%", "45.95%", "44.97%"]):
        col.metric(label, value)
    cols = st.columns(4)
    for col, label, value in zip(cols, ["ROC-AUC", "PR-AUC", "Threshold", "Test claims"], ["86.68%", "49.69%", "0.70", "4,000"]):
        col.metric(label, value)
    show_image("step7_test_confusion_matrix.png", "Held-out test confusion matrix")
    st.subheader("Confusion matrix values")
    cm = pd.DataFrame([[3707, 108], [100, 85]], index=["Actual: Not Fraud", "Actual: Fraud"], columns=["Predicted: Not Fraud", "Predicted: Fraud"])
    st.dataframe(cm, use_container_width=True)
    a, b, c, d = st.columns(4)
    a.metric("True negatives", "3,707")
    b.metric("False positives", "108")
    c.metric("False negatives", "100")
    d.metric("True positives", "85")
    st.subheader("Metrics file")
    show_json_metrics("step7_test_metrics.json")
    show_csv("step7_test_predictions.csv", "Held-out test predictions")
    st.warning("The model found 85 of 185 fraud-labelled test claims and missed 100. It also flagged 108 non-fraud claims. The high accuracy is influenced by class imbalance; precision and recall must also be considered.")

elif page == "Step 8: SHAP explainability":
    st.header("Step 8 — SHAP explainable AI")
    st.write("SHAP (SHapley Additive exPlanations) helps describe how model features contribute to predictions. Global plots summarize feature influence across a sample; the local plot explains one selected claim.")
    show_image("step8_shap_feature_importance.png", "Global SHAP feature importance")
    show_image("step8_shap_summary.png", "SHAP summary (beeswarm) plot")
    show_image("step8_shap_individual_claim.png", "Local explanation for one claim")
    st.subheader("Explained claim example")
    show_csv("step8_explained_claim.csv", "Explained claim details")
    st.warning("The displayed example is a false positive: claim C000905 is labelled non-fraud, but the model predicted fraud at a probability of 79.81%, above the 70% threshold. An explanation describes model behaviour; it does not prove fraud or intent.")

elif page == "Data & downloads":
    st.header("Data and downloadable project outputs")
    st.write("The files below are synthetic project artifacts committed to the GitHub repository. Download only for educational review; do not interpret model flags as confirmed fraud.")
    st.subheader("Data files")
    for filename, label in [
        ("claims.csv", "Synthetic claims"),
        ("train.csv", "Training split"),
        ("val.csv", "Validation split"),
        ("test.csv", "Test split"),
        ("provider_pcs.csv", "Provider PCA features"),
        ("provider_clusters.csv", "Provider cluster assignments"),
        ("kmeans_scores.csv", "K-Means scores"),
        ("step6_validation_predictions.csv", "Validation predictions"),
        ("step7_test_predictions.csv", "Held-out test predictions"),
    ]:
        show_csv(filename, label, preview=False)
    st.subheader("Report files")
    for filename, label in [("step6_1_threshold_comparison.csv", "Threshold comparison"), ("step8_explained_claim.csv", "Explained claim")]:
        show_csv(filename, label, preview=False)

st.markdown("---")
st.markdown("**Source code:** [PayerGuard on GitHub](https://github.com/SELVAKUMARSANKARAN/Payerguard) | **Project dashboard:** [payerguard.streamlit.app](https://payerguard.streamlit.app/)")
st.caption("Project demonstration only. Synthetic data is used; no real patient or insurance-claim records are presented. Results do not establish real-world performance.")
