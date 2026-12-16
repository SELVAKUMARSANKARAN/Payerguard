
import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

# Configuration
THRESHOLD = 0.70
SAMPLE_SIZE = 500

# Create reports folder if needed
os.makedirs("reports", exist_ok=True)

print("Loading saved XGBoost model...")

# Load the complete trained pipeline
model = joblib.load("models/xgboost_fraud_model.joblib")

# Load validation data (test.csv remains untouched)
df = pd.read_csv("data/val.csv")

X = df.drop(columns=["claim_id", "provider_id", "is_fraud"])
y = df["is_fraud"]

# Separate preprocessing pipeline and XGBoost classifier
preprocessor = model[:-1]
classifier = model.steps[-1][1]

# Transform data using the saved preprocessing steps
X_transformed = preprocessor.transform(X)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

# Use a sample to make SHAP calculations faster
X_sample = X_transformed_df.sample(
    n=min(SAMPLE_SIZE, len(X_transformed_df)),
    random_state=42
)

print("Calculating SHAP values...")

# Explain the XGBoost model
explainer = shap.TreeExplainer(classifier)
shap_values = explainer(X_sample)

# Handle possible binary-class output dimensions
if len(shap_values.values.shape) == 3:
    shap_values = shap_values[:, :, 1]

# 1. Overall feature importance
plt.figure()
shap.plots.bar(shap_values, max_display=15, show=False)
plt.title("SHAP - Feature Importance")
plt.tight_layout()
plt.savefig(
    "reports/step8_shap_feature_importance.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

# 2. SHAP summary plot
plt.figure()
shap.plots.beeswarm(shap_values, max_display=15, show=False)
plt.title("SHAP - Feature Impact Summary")
plt.tight_layout()
plt.savefig(
    "reports/step8_shap_summary.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

# 3. Explain one flagged validation claim
probabilities = model.predict_proba(X)[:, 1]
predictions = (probabilities >= THRESHOLD).astype(int)

flagged_positions = [
    i for i, prediction in enumerate(predictions)
    if prediction == 1
]

if flagged_positions:
    selected_position = flagged_positions[0]
else:
    selected_position = int(probabilities.argmax())

# Transform the selected claim
one_claim = X_transformed_df.iloc[[selected_position]]
one_explanation = explainer(one_claim)

if len(one_explanation.values.shape) == 3:
    one_explanation = one_explanation[:, :, 1]

plt.figure()
shap.plots.waterfall(
    one_explanation[0],
    max_display=15,
    show=False
)
plt.title("SHAP - Individual Claim Explanation")
plt.tight_layout()
plt.savefig(
    "reports/step8_shap_individual_claim.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

# Save individual claim details
claim_details = {
    "claim_id": str(df.iloc[selected_position]["claim_id"]),
    "actual_is_fraud": int(y.iloc[selected_position]),
    "fraud_probability": round(
        float(probabilities[selected_position]), 4
    ),
    "predicted_is_fraud": int(predictions[selected_position]),
    "threshold": THRESHOLD
}

pd.DataFrame([claim_details]).to_csv(
    "reports/step8_explained_claim.csv",
    index=False
)

print("\nStep 8 complete!")

print("\nGenerated files:")
print("reports/step8_shap_feature_importance.png")
print("reports/step8_shap_summary.png")
print("reports/step8_shap_individual_claim.png")
print("reports/step8_explained_claim.csv")

print("\nExplained claim:")
print(claim_details)
