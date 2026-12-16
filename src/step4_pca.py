"""Step 4: PCA - compress each provider's billing profile."""
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

train = pd.read_csv("data/train.csv")

# 1) Reuse Step 3's model to add overbilling_gap to every training claim
linreg = joblib.load("models/linear_regression.joblib")
NUM = ["em_level", "num_procedures", "units", "diagnosis_count"]
CAT = ["specialty", "place_of_service"]
train["overbilling_gap"] = train["billed_amount"] - linreg.predict(train[NUM + CAT])

# 2) Build ONE row per provider = their billing habits (claims -> provider level)
profile = train.groupby("provider_id").agg(
    claim_count=("claim_id", "count"),
    avg_em_level=("em_level", "mean"),
    pct_high_em=("em_level", lambda s: (s >= 4).mean()),
    avg_procedures=("num_procedures", "mean"),
    pct_modifier_59=("modifier_59", "mean"),
    avg_units=("units", "mean"),
    avg_distance_km=("distance_km", "mean"),
    avg_days_since_visit=("days_since_last_visit", "mean"),
    pct_weekend=("is_weekend", "mean"),
    avg_overbilling_gap=("overbilling_gap", "mean"),
)
print("Provider profile:", profile.shape)
print(profile.head().round(2))

# 3) Scale (mean 0, std 1) - PCA is sensitive to scale
scaler = StandardScaler()
Xs = scaler.fit_transform(profile)

# 4) Fit PCA with ALL components first, to see explained variance
pca_full = PCA().fit(Xs)
print("\nExplained variance per PC:")
cum = np.cumsum(pca_full.explained_variance_ratio_)
for i, (r, c) in enumerate(zip(pca_full.explained_variance_ratio_, cum), 1):
    print(f"  PC{i:<2d} {r*100:5.1f}%   cumulative {c*100:5.1f}%")

# 5) Keep 3 components and look at the loadings
pca = PCA(n_components=3).fit(Xs)
loadings = pd.DataFrame(pca.components_.T, index=profile.columns, columns=["PC1", "PC2", "PC3"])
print("\nLoadings (how each feature builds a PC):")
print(loadings.round(2))

# 6) Transform providers into PC space
pcs = pd.DataFrame(pca.transform(Xs), index=profile.index, columns=["PC1", "PC2", "PC3"])

# 7) Sanity check only (labels NOT used to fit PCA): do fraud providers score differently?
fraud_share = train.groupby("provider_id")["is_fraud"].mean()
check = pcs.assign(fraud_provider=(fraud_share > 0.3).astype(int))
print("\nAverage PC1 (0 = honest provider, 1 = fraud provider):")
print(check.groupby("fraud_provider")["PC1"].mean().round(2))

# 8) Save for Step 5 (K-Means)
joblib.dump({"scaler": scaler, "pca": pca, "columns": list(profile.columns)}, "models/pca.joblib")
pcs.to_csv("data/provider_pcs.csv")
print("\nSaved models/pca.joblib and data/provider_pcs.csv")