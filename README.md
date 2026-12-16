\# PayerGuard – Healthcare Fraud Detection System



\## 1. Project Overview



PayerGuard is a machine learning-based healthcare fraud detection project designed to identify potentially fraudulent insurance claims and suspicious provider patterns.



The project combines unsupervised learning, supervised machine learning, model evaluation, and explainable AI to support healthcare insurance fraud investigation.



\*\*Objective:\*\* Build an end-to-end fraud detection pipeline that identifies suspicious claims, evaluates model performance, and explains why a claim is flagged.



\## 2. Technologies Used



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- XGBoost

\- Matplotlib and Seaborn

\- SHAP

\- Joblib



\## 3. Project Workflow



\### Step 1 – Data Loading

\- Load healthcare claims and related datasets.

\- Understand the dataset structure and available variables.

\- Perform initial data checks.



\### Step 2 – Exploratory Data Analysis (EDA)

\- Analyze claim distributions and patterns.

\- Examine fraud and non-fraud distributions.

\- Identify missing values and unusual patterns.

\- Visualize important variables.



\### Step 3 – Feature Engineering

\- Create useful features for fraud detection.

\- Transform relevant variables into model-ready features.

\- Identify potentially important fraud indicators.



\### Step 4 – Data Preparation

\- Prepare features and target variables.

\- Split data into training, validation, and test datasets.

\- Prepare data for machine learning.



\### Step 5 – Provider Clustering Using K-Means

\- Apply K-Means clustering to identify provider behavior patterns.

\- Evaluate cluster quality using the Elbow Method and Silhouette Score.

\- Analyze fraud concentration across provider clusters.



\*\*Important:\*\* A high-fraud cluster is an investigation lead, not proof of fraud.



\### Step 6 – Fraud Detection Using XGBoost

\- Train an XGBoost classification model.

\- Evaluate model performance.

\- Analyze confusion matrix, ROC curve, and Precision-Recall curve.

\- Tune the classification threshold using validation data.



\### Step 7 – Final Test Evaluation

\- Evaluate the selected model on the held-out test dataset.

\- Generate fraud probabilities and predictions.

\- Assess final model performance on unseen data.



\### Step 8 – Explainable AI Using SHAP

\- Apply SHAP to explain model predictions.

\- Identify important features influencing fraud predictions.

\- Generate global feature importance and summary plots.

\- Explain individual claim predictions.



\## 4. Model Outputs



The project generates outputs including:



\- Trained XGBoost fraud detection model.

\- K-Means clustering model.

\- Provider cluster assignments.

\- Validation and test predictions.

\- Confusion matrix and ROC visualizations.

\- Precision-Recall curve.

\- SHAP feature importance and explanation plots.



\## 5. Project Structure



```text

PayerGuard/

│

├── data/

│   ├── kmeans\_scores.csv

│   ├── provider\_clusters.csv

│   ├── step6\_validation\_predictions.csv

│   └── step7\_test\_predictions.csv

│

├── models/

│   ├── kmeans.joblib

│   └── xgboost\_fraud\_model.joblib

│

├── reports/

│   ├── step5\_elbow.png

│   ├── step5\_silhouette.png

│   ├── step5\_provider\_clusters.png

│   ├── step6\_confusion\_matrix.png

│   ├── step6\_roc\_curve.png

│   ├── step6\_precision\_recall\_curve.png

│   ├── step8\_shap\_feature\_importance.png

│   ├── step8\_shap\_summary.png

│   └── step8\_shap\_individual\_claim.png

│

└── src/

&#x20;   ├── step5\_kmeans.py

&#x20;   ├── step6\_xgboost.py

&#x20;   ├── step6\_1\_threshold\_tuning.py

&#x20;   ├── step7\_test\_evaluation.py

&#x20;   └── step8\_shap\_explainability.py

```



\*Steps 1–4 scripts and additional project files should also be included in the repository.\*



\## 6. How to Run



Clone the repository:



```bash

git clone https://github.com/SELVAKUMARSANKARAN/Payerguard.git

cd Payerguard

```



Create a virtual environment:



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



Install dependencies:



```bash

pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap joblib

```



Run the project scripts in the correct pipeline order, starting with Step 1.



\## 7. Important Considerations



\- Fraud predictions are risk indicators, not definitive proof of fraud.

\- Model performance should be assessed using appropriate evaluation metrics.

\- The test dataset must remain separate from model training and threshold tuning.

\- Explainability helps investigators understand the factors behind predictions.

\- Healthcare data must be protected and handled responsibly.



\## 8. Project Goal



PayerGuard demonstrates an end-to-end machine learning approach to healthcare insurance

