"""
Step 6: Claim-level fraud detection with XGBoost.

Run from the project root:
    python src/step6_xgboost.py

Uses train.csv for fitting and val.csv for evaluation.
Does NOT read test.csv.
"""
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TARGET = "is_fraud"

# IDs are excluded: claim_id is just a record identifier, and provider_id
# could let the model memorize providers rather than learn claim patterns.
# billed_amount is retained because this is post-billing fraud detection;
# the synthetic data intentionally inflates it on fraudulent claims.
DROP_COLUMNS = ["claim_id", "provider_id", TARGET]


def load_data():
    train_path = DATA_DIR / "train.csv"
    val_path = DATA_DIR / "val.csv"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Could not find data/train.csv and data/val.csv. "
            "Run this script from your project structure."
        )

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)

    for name, frame in [("train", train), ("validation", val)]:
        if TARGET not in frame.columns:
            raise ValueError(f"{name}.csv is missing target column: {TARGET}")
        if frame[TARGET].nunique() != 2:
            raise ValueError(f"{name}.csv must contain both target classes.")

    return train, val


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train, val = load_data()

    missing = set(train.columns) - set(val.columns)
    if missing:
        raise ValueError(f"Validation data is missing columns: {sorted(missing)}")

    feature_columns = [
        col for col in train.columns
        if col not in DROP_COLUMNS
    ]

    X_train = train[feature_columns].copy()
    y_train = train[TARGET].astype(int)
    X_val = val[feature_columns].copy()
    y_val = val[TARGET].astype(int)

    categorical_features = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numeric_features = [
        col for col in feature_columns if col not in categorical_features
    ]

    # Impute missing values if present, then one-hot encode categorical fields.
    # XGBoost can handle numeric NaNs; categorical values are encoded here.
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as SklearnPipeline

    numeric_transformer = SklearnPipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_transformer = SklearnPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features),
    ])

    positives = int(y_train.sum())
    negatives = int((y_train == 0).sum())
    if positives == 0:
        raise ValueError("Training data has no positive fraud examples.")

    class_weight_ratio = negatives / positives

    classifier = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=class_weight_ratio,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    print("Training XGBoost model...")
    print(f"Training rows: {len(train):,}")
    print(f"Training fraud cases: {positives:,} ({y_train.mean() * 100:.2f}%)")
    print(f"Training non-fraud cases: {negatives:,}")
    print(f"scale_pos_weight: {class_weight_ratio:.2f}")
    print(f"Features used: {feature_columns}")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]
    # Initial threshold only. Later we can tune it using validation data.
    threshold = 0.70
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "threshold": threshold,
        "validation_rows": int(len(val)),
        "validation_fraud_rate_percent": round(float(y_val.mean() * 100), 3),
        "accuracy": round(float(accuracy_score(y_val, predictions)), 4),
        "precision": round(float(precision_score(y_val, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_val, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_val, probabilities)), 4),
        "average_precision_pr_auc": round(float(average_precision_score(y_val, probabilities)), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "features": feature_columns,
        "excluded_columns": DROP_COLUMNS,
    }

    report = classification_report(
        y_val, predictions, target_names=["Not Fraud", "Fraud"], zero_division=0
    )
    print("\nValidation results (threshold = 0.50)")
    print(report)
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print([[int(tn), int(fp)], [int(fn), int(tp)]])
    print(json.dumps(metrics, indent=2))

    # Save model, validation predictions, and metrics.
    joblib.dump(model, MODEL_DIR / "xgboost_fraud_model.joblib")
    metrics_path = REPORT_DIR / "step6_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    val_output = val[["claim_id"]].copy() if "claim_id" in val.columns else pd.DataFrame(index=val.index)
    val_output["actual_is_fraud"] = y_val.values
    val_output["fraud_probability"] = probabilities
    val_output["predicted_is_fraud"] = predictions
    val_output.to_csv(DATA_DIR / "step6_validation_predictions.csv", index=False)

    # Confusion matrix plot.
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_val, predictions,
        display_labels=["Not Fraud", "Fraud"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title("Step 6 - XGBoost Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step6_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve.
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_val, probabilities, ax=ax)
    ax.set_title("Step 6 - XGBoost ROC Curve")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step6_roc_curve.png", dpi=150)
    plt.close(fig)

    # Precision-recall curve is especially useful for imbalanced fraud data.
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_val, probabilities, ax=ax)
    ax.set_title("Step 6 - XGBoost Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step6_precision_recall_curve.png", dpi=150)
    plt.close(fig)

    print("\nSaved:")
    print("  models/xgboost_fraud_model.joblib")
    print("  reports/step6_metrics.json")
    print("  reports/step6_confusion_matrix.png")
    print("  reports/step6_roc_curve.png")
    print("  reports/step6_precision_recall_curve.png")
    print("  data/step6_validation_predictions.csv")
    print("\nStep 6 complete. The test.csv file was not used.")


if __name__ == "__main__":
    main()
