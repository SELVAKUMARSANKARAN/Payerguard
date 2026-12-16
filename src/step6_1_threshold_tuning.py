
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# Load validation predictions
df = pd.read_csv("data/step6_validation_predictions.csv")

y_true = df["actual_is_fraud"]
probabilities = df["fraud_probability"]

# Thresholds to compare
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    f1 = f1_score(y_true, predictions, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "claims_flagged": tp + fp
    })

results_df = pd.DataFrame(results)

print("\nTHRESHOLD COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/step6_1_threshold_comparison.csv",
    index=False
)

print("\nSaved: reports/step6_1_threshold_comparison.csv")
