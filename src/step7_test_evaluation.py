
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Configuration
THRESHOLD = 0.70

# Load saved model
model = joblib.load("models/xgboost_fraud_model.joblib")

# Load untouched test dataset
test_df = pd.read_csv("data/test.csv")

# Separate target and features
y_test = test_df["is_fraud"]

X_test = test_df.drop(
    columns=["claim_id", "provider_id", "is_fraud"]
)

print("Evaluating model on test data...")
print("Test rows:", len(test_df))

# Predict fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
predictions = (probabilities >= THRESHOLD).astype(int)

# Calculate metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)
pr_auc = average_precision_score(y_test, probabilities)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

# Display results
print("\nFINAL TEST RESULTS")
print("------------------")
print("Threshold:", THRESHOLD)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nConfusion Matrix [[TN, FP], [FN, TP]]:")
print([[tn, fp], [fn, tp]])

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Fraud", "Fraud"],
    zero_division=0
))

# Save metrics
metrics = {
    "threshold": THRESHOLD,
    "test_rows": len(test_df),
    "accuracy": round(accuracy, 4),
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "f1_score": round(f1, 4),
    "roc_auc": round(roc_auc, 4),
    "average_precision_pr_auc": round(pr_auc, 4),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp)
}

with open("reports/step7_test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Save test predictions
test_predictions = pd.DataFrame({
    "claim_id": test_df["claim_id"],
    "actual_is_fraud": y_test,
    "fraud_probability": probabilities,
    "predicted_is_fraud": predictions
})

test_predictions.to_csv(
    "data/step7_test_predictions.csv",
    index=False
)

# Save confusion matrix image
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Not Fraud", "Fraud"],
    cmap="Blues"
)

plt.title("Step 7 - Final Test Confusion Matrix")
plt.tight_layout()
plt.savefig("reports/step7_test_confusion_matrix.png", dpi=150)
plt.close()

print("\nSaved:")
print("reports/step7_test_metrics.json")
print("data/step7_test_predictions.csv")
print("reports/step7_test_confusion_matrix.png")

print("\nStep 7 complete. Final test evaluation finished.")
