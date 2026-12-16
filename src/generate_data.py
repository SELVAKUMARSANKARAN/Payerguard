"""Generate synthetic payer claims with planted fraud patterns."""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)      # fixed seed -> same data every run
N_PROVIDERS = 300
N_CLAIMS = 20_000
FRAUD_PROVIDER_RATE = 0.08           # ~8% of providers commit fraud

# Normal base cost of a visit by specialty ($)
BASE_COST = {"Primary Care": 120, "Cardiology": 250, "Orthopedics": 220,
             "Dermatology": 150, "Physical Therapy": 100}


def make_providers():
    return pd.DataFrame({
        "provider_id": [f"P{i:04d}" for i in range(N_PROVIDERS)],
        "specialty": RNG.choice(list(BASE_COST), size=N_PROVIDERS),
        "is_fraud_provider": RNG.random(N_PROVIDERS) < FRAUD_PROVIDER_RATE,
    })


def make_claims(providers):
    n = N_CLAIMS
    p = providers.sample(n, replace=True, random_state=42).reset_index(drop=True)

    # 1) Normal (honest) claims
    df = pd.DataFrame({
        "claim_id": [f"C{i:06d}" for i in range(n)],
        "provider_id": p["provider_id"],
        "specialty": p["specialty"],
        "member_age": RNG.integers(18, 90, n),
        "place_of_service": RNG.choice(["Office", "Outpatient", "Telehealth"], n, p=[0.6, 0.3, 0.1]),
        "em_level": RNG.choice([1, 2, 3, 4, 5], n, p=[0.10, 0.25, 0.35, 0.20, 0.10]),
        "num_procedures": RNG.integers(1, 4, n),
        "units": RNG.integers(1, 6, n),
        "diagnosis_count": RNG.integers(1, 6, n),
        "modifier_59": (RNG.random(n) < 0.05).astype(int),
        "distance_km": RNG.gamma(2.0, 6.0, n).round(1),
        "days_since_last_visit": RNG.integers(7, 365, n),
        "is_weekend": (RNG.random(n) < 0.08).astype(int),
    })

    # 2) Who commits fraud? 60% of a fraud provider's claims + 0.5% random noise
    fraud = (p["is_fraud_provider"].values & (RNG.random(n) < 0.6)) | (RNG.random(n) < 0.005)
    df["is_fraud"] = fraud.astype(int)

    # 3) Plant one fraud scheme per fraud claim
    scheme = RNG.choice(["upcoding", "unbundling", "phantom"], n)
    up = fraud & (scheme == "upcoding")
    ub = fraud & (scheme == "unbundling")
    ph = fraud & (scheme == "phantom")
    df.loc[up, "em_level"] = RNG.choice([3, 4, 5], up.sum(), p=[0.3, 0.4, 0.3])
    df.loc[ub, "num_procedures"] = RNG.integers(2, 6, ub.sum())
    df.loc[ub, "modifier_59"] = (RNG.random(ub.sum()) < 0.3).astype(int)
    df.loc[ph, "days_since_last_visit"] = RNG.integers(1, 90, ph.sum())
    df.loc[ph, "distance_km"] = RNG.gamma(3.0, 8.0, ph.sum()).round(1)

    # 4) Billed amount = fair price from features + noise; fraud claims inflated
    billed = (df["specialty"].map(BASE_COST) + 45 * df["em_level"] + 90 * df["num_procedures"]
              + 20 * df["units"] + 15 * df["diagnosis_count"] + RNG.normal(0, 60, n))
    billed = np.where(df["place_of_service"] == "Telehealth", billed * 0.8, billed)
    billed = np.where(fraud, billed * RNG.uniform(1.00, 1.30, n), billed)
    df["billed_amount"] = np.round(billed, 2)
    return df



if __name__ == "__main__":
    claims = make_claims(make_providers())
    claims.to_csv("data/claims.csv", index=False)
    print("Shape      :", claims.shape)
    print("Fraud rate :", round(claims["is_fraud"].mean() * 100, 2), "%")
    print(claims.head())