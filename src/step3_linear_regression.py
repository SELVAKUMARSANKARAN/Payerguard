"""Step 3: Linear Regression - learn the fair price, compute overbilling_gap."""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/val.csv")

NUM = ["em_level", "num_procedures", "units", "diagnosis_count"]   # numeric features
CAT = ["specialty", "place_of_service"]                            # text categories
TARGET = "billed_amount"

# 1) Learn the fair price from HONEST claims only
honest_train = train[train["is_fraud"] == 0]
honest_val = val[val["is_fraud"] == 0]
print("Training on", len(honest_train), "honest claims")

# 2) One-hot encode text columns, keep numbers as they are
prep = ColumnTransformer([("cat", OneHotEncoder(drop="first"), CAT)], remainder="passthrough")
model = Pipeline([("prep", prep), ("reg", LinearRegression())])
model.fit(honest_train[NUM + CAT], honest_train[TARGET])

# 3) Look inside the model: intercept and coefficients
names = model.named_steps["prep"].get_feature_names_out()
reg = model.named_steps["reg"]
print(f"\nIntercept: {reg.intercept_:.2f}")
for n, c in zip(names, reg.coef_):
    print(f"  {n:35s} {c:8.2f}")

# 4) Evaluate on validation honest claims
pred = model.predict(honest_val[NUM + CAT])
y = honest_val[TARGET]
mae = mean_absolute_error(y, pred)
mse = mean_squared_error(y, pred)
print(f"\nValidation: MAE={mae:.2f}  MSE={mse:.0f}  RMSE={np.sqrt(mse):.2f}  R2={r2_score(y, pred):.3f}")

# 5) Bonus: Ridge (L2) and Lasso (L1) regularization
for name, r in [("Ridge(alpha=10)", Ridge(alpha=10)), ("Lasso(alpha=1)", Lasso(alpha=1))]:
    m = Pipeline([("prep", prep), ("reg", r)]).fit(honest_train[NUM + CAT], honest_train[TARGET])
    p = m.predict(honest_val[NUM + CAT])
    print(f"{name:16s} R2={r2_score(y, p):.3f}  RMSE={np.sqrt(mean_squared_error(y, p)):.2f}")

# 6) The payoff: overbilling_gap on ALL validation claims
val["expected_amount"] = model.predict(val[NUM + CAT])
val["overbilling_gap"] = val[TARGET] - val["expected_amount"]
print("\nAverage overbilling_gap (0 = normal, 1 = fraud):")
print(val.groupby("is_fraud")["overbilling_gap"].mean().round(2))

# 7) Save the model for later steps
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/linear_regression.joblib")
print("\nSaved models/linear_regression.joblib")