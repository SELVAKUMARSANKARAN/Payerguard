# PayerGuard – Healthcare Fraud Detection System

PayerGuard is an end-to-end machine-learning project that explores healthcare insurance claim fraud detection. It combines synthetic data generation, exploratory analysis, fair-price estimation, provider-level dimensionality reduction, clustering, supervised classification, test evaluation, and explainable AI.

> **Important:** This project uses synthetic claims data. A model prediction or a provider cluster is a risk signal for investigation, not proof of fraud.

## Project workflow: Steps 1–8

| Step | Focus | Main file |
|---|---|---|
| 1 | Generate synthetic healthcare providers and claims, including planted fraud patterns | [src/generate_data.py](src/generate_data.py) |
| 2 | Exploratory data analysis and train/validation/test data preparation | [notebooks/01_eda_and_split.ipynb](notebooks/01_eda_and_split.ipynb) |
| 3 | Linear Regression to estimate expected/fair claim amounts and calculate the overbilling gap | [src/step3_linear_regression.py](src/step3_linear_regression.py) |
| 4 | Provider-level feature profiling and PCA to reduce billing-behaviour features to principal components | [src/step4_pca.py](src/step4_pca.py) |
| 5 | K-Means clustering of provider profiles; evaluate cluster quality and inspect fraud concentration | [src/step5_kmeans.py](src/step5_kmeans.py) |
| 6 | XGBoost fraud classification and validation-based threshold tuning | [src/step6_xgboost.py](src/step6_xgboost.py) · [threshold tuning](src/step6_1_threshold_tuning.py) |
| 7 | Final evaluation on the held-out test dataset | [src/step7_test_evaluation.py](src/step7_test_evaluation.py) |
| 8 | SHAP global and individual prediction explanations | [src/step8_shap_explainability.py](src/step8_shap_explainability.py) |

## Technologies

- Python, Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- SHAP
- Joblib
- Jupyter Notebook

## Repository structure

```text
Payerguard/
├── data/                 # Generated claims, provider profiles and predictions
├── models/               # Saved regression, PCA, clustering and classification models
├── notebooks/
│   └── 01_eda_and_split.ipynb
├── reports/              # Evaluation charts and SHAP visualizations
├── src/
│   ├── generate_data.py
│   ├── step3_linear_regression.py
│   ├── step4_pca.py
│   ├── step5_kmeans.py
│   ├── step6_xgboost.py
│   ├── step6_1_threshold_tuning.py
│   ├── step7_test_evaluation.py
│   └── step8_shap_explainability.py
├── check_setup.py
├── requirements.txt
└── README.md
```

## Key outputs

Depending on the pipeline step, generated artifacts include:

- Synthetic claims and provider data.
- A Linear Regression model and calculated overbilling-gap feature.
- Scaled provider profiles and PCA components.
- K-Means provider clusters and clustering evaluation results.
- A trained XGBoost model and validation/test predictions.
- Confusion matrix, ROC and Precision–Recall plots.
- SHAP feature-importance, summary and individual-claim explanations.

## Setup

Clone the repository and enter the project directory:

```bash
git clone https://github.com/SELVAKUMARSANKARAN/Payerguard.git
cd Payerguard
```

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## Run the pipeline

Run the scripts/notebook in the intended order. Step 2 is a Jupyter notebook; open it with Jupyter after installing the requirements.

```powershell
python src/generate_data.py
```

Then run `notebooks/01_eda_and_split.ipynb`, followed by the Step 3–8 scripts in order. Some steps depend on data and model artifacts produced by earlier steps, so run each stage before the next.

## Step 7 – Held-out test results

The XGBoost model was evaluated on **4,000 held-out test claims** using the selected classification threshold of **0.70**. The test set was not used for model training or threshold tuning.

| Metric | Result |
|---|---:|
| Accuracy | 94.80% |
| Fraud precision | 44.04% |
| Fraud recall | 45.95% |
| Fraud F1-score | 44.97% |
| ROC-AUC | 86.68% |
| PR-AUC (average precision) | 49.69% |

Confusion matrix (actual rows: Not Fraud, Fraud; predicted columns: Not Fraud, Fraud):

| | Predicted Not Fraud | Predicted Fraud |
|---|---:|---:|
| Actual Not Fraud | 3,707 | 108 |
| Actual Fraud | 100 | 85 |

These results show why accuracy should not be considered alone on an imbalanced fraud dataset. At this threshold, the model detected 85 of 185 fraud claims and incorrectly flagged 108 non-fraud claims. These are synthetic-data test results, not evidence of real-world fraud-detection performance.

## Evaluation and responsible interpretation

- Keep the held-out test dataset separate from training and threshold selection.
- Review precision, recall, F1-score, ROC-AUC and the confusion matrix together; no single metric tells the whole story.
- A high-fraud provider cluster is an investigation lead, not a definitive finding.
- SHAP explains how model features contribute to a prediction; it does not establish intent or prove fraud.
- Protect healthcare information. Do not publish real patient, member, provider, or claim data in this repository.

## Project objective

PayerGuard demonstrates a reproducible machine-learning workflow for identifying potentially suspicious healthcare claims and provider billing patterns, evaluating predictive performance, and explaining model outputs.
