"""Step 5: K-Means - cluster providers using their PCA billing profiles.

Run from the repository root:
    python src/step5_kmeans.py

Inputs:
    data/provider_pcs.csv  (created by Step 4)
    data/train.csv         (used only after clustering to interpret clusters)

Outputs:
    models/kmeans.joblib
    data/provider_clusters.csv
    data/kmeans_scores.csv
    reports/step5_elbow.png
    reports/step5_silhouette.png
    reports/step5_provider_clusters.png

Fraud labels are NEVER used as K-Means input features. They are joined only
after clustering to help interpret the resulting provider groups.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

PCA_FILE = DATA_DIR / "provider_pcs.csv"
TRAIN_FILE = DATA_DIR / "train.csv"

RANDOM_STATE = 42
MIN_K = 2
MAX_K = 10
N_INIT = 20

FEATURES = ["PC1", "PC2", "PC3"]


def load_inputs():
    """Load PCA coordinates and training claims; validate required columns."""
    if not PCA_FILE.exists():
        raise FileNotFoundError(
            f"{PCA_FILE} not found. Run Step 4 first: python src/step4_pca.py"
        )
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"{TRAIN_FILE} not found.")

    pcs = pd.read_csv(PCA_FILE)
    train = pd.read_csv(TRAIN_FILE)

    required_pcs = {"provider_id", *FEATURES}
    missing_pcs = required_pcs - set(pcs.columns)
    if missing_pcs:
        raise ValueError(f"provider_pcs.csv is missing columns: {sorted(missing_pcs)}")

    required_train = {"provider_id", "is_fraud"}
    missing_train = required_train - set(train.columns)
    if missing_train:
        raise ValueError(f"train.csv is missing columns: {sorted(missing_train)}")

    if pcs["provider_id"].duplicated().any():
        raise ValueError("provider_pcs.csv must contain exactly one row per provider.")
    if pcs[FEATURES].isna().any().any():
        raise ValueError("PCA features contain missing values.")
    if not np.isfinite(pcs[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("PCA features contain infinite or non-numeric values.")

    pcs["provider_id"] = pcs["provider_id"].astype(str)
    train["provider_id"] = train["provider_id"].astype(str)
    return pcs, train


def evaluate_k_values(X):
    """Calculate inertia and silhouette score for candidate cluster counts."""
    max_k = min(MAX_K, len(X) - 1)
    if max_k < MIN_K:
        raise ValueError("At least three providers are required for K-Means evaluation.")

    rows = []
    for k in range(MIN_K, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=N_INIT,
        )
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette_score": float(score),
            }
        )
        print(
            f"K={k:2d} | inertia={model.inertia_:10.3f} "
            f"| silhouette={score:.4f}"
        )

    return pd.DataFrame(rows)


def save_evaluation_plots(scores):
    """Save Elbow and Silhouette charts for model selection transparency."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(scores["k"], scores["inertia"], marker="o")
    ax.set(
        title="K-Means Elbow Method",
        xlabel="Number of clusters (K)",
        ylabel="Inertia (within-cluster sum of squares)",
    )
    ax.set_xticks(scores["k"])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step5_elbow.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(scores["k"], scores["silhouette_score"], marker="o")
    ax.set(
        title="K-Means Silhouette Analysis",
        xlabel="Number of clusters (K)",
        ylabel="Silhouette score",
    )
    ax.set_xticks(scores["k"])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step5_silhouette.png", dpi=150)
    plt.close(fig)


def build_provider_labels(train):
    """Create provider-level fraud statistics for post-clustering interpretation."""
    return (
        train.groupby("provider_id")
        .agg(
            claim_count=("is_fraud", "size"),
            fraud_claim_rate=("is_fraud", "mean"),
        )
        .reset_index()
        .assign(
            # Same descriptive threshold used in Step 4; not a K-Means feature.
            fraud_provider=lambda df: (df["fraud_claim_rate"] > 0.30).astype(int)
        )
    )


def main():
    pcs, train = load_inputs()
    X = pcs[FEATURES].to_numpy(dtype=float)

    print(f"Providers available: {len(pcs)}")
    print(f"Clustering features: {FEATURES}")
    print("\nEvaluating candidate cluster counts...")
    scores = evaluate_k_values(X)

    # Select K by the highest silhouette score. Fraud labels are not involved.
    best_row = scores.loc[scores["silhouette_score"].idxmax()]
    best_k = int(best_row["k"])
    print(
        f"\nSelected K={best_k} using the highest silhouette score "
        f"({best_row['silhouette_score']:.4f})."
    )

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )
    cluster_labels = final_model.fit_predict(X)

    clustered = pcs.copy()
    clustered["cluster"] = cluster_labels

    # Join labels only AFTER unsupervised fitting, for descriptive evaluation.
    provider_labels = build_provider_labels(train)
    clustered = clustered.merge(
        provider_labels,
        on="provider_id",
        how="left",
        validate="one_to_one",
    )

    if clustered["fraud_claim_rate"].isna().any():
        missing = int(clustered["fraud_claim_rate"].isna().sum())
        print(f"Warning: {missing} PCA providers have no matching training claims.")

    summary = (
        clustered.groupby("cluster")
        .agg(
            providers=("provider_id", "size"),
            mean_fraud_claim_rate=("fraud_claim_rate", "mean"),
            fraud_provider_count=("fraud_provider", "sum"),
            fraud_provider_rate=("fraud_provider", "mean"),
        )
        .reset_index()
        .sort_values("cluster")
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    clustered.to_csv(DATA_DIR / "provider_clusters.csv", index=False)
    scores.to_csv(DATA_DIR / "kmeans_scores.csv", index=False)
    save_evaluation_plots(scores)

    # Visualize PC1 vs PC2; all three PCs are used for clustering.
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        clustered["PC1"],
        clustered["PC2"],
        c=clustered["cluster"],
        cmap="tab10",
        alpha=0.8,
        edgecolors="black",
        linewidths=0.25,
    )
    ax.set(
        title=f"Provider Clusters from PCA Features (K={best_k})",
        xlabel="Principal Component 1",
        ylabel="Principal Component 2",
    )
    ax.grid(True, alpha=0.2)
    legend = ax.legend(
        *scatter.legend_elements(),
        title="Cluster",
        loc="best",
    )
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "step5_provider_clusters.png", dpi=150)
    plt.close(fig)

    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "selected_k": best_k,
            "selection_metric": "highest silhouette score",
            "random_state": RANDOM_STATE,
        },
        MODEL_DIR / "kmeans.joblib",
    )

    print("\nCluster summary (fraud labels used only for interpretation):")
    print(summary.round(3).to_string(index=False))
    print("\nSaved:")
    print("  models/kmeans.joblib")
    print("  data/provider_clusters.csv")
    print("  data/kmeans_scores.csv")
    print("  reports/step5_elbow.png")
    print("  reports/step5_silhouette.png")
    print("  reports/step5_provider_clusters.png")
    print("\nStep 5 complete. Review cluster separation and fraud concentration;")
    print("a high-fraud cluster is an investigation lead, not proof of fraud.")


if __name__ == "__main__":
    main()
