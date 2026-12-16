from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Mall_Customers.csv"
PLOTS_DIR = BASE_DIR / "plots"


def evaluate_clustering(X: np.ndarray, labels: np.ndarray, name: str) -> dict:
    unique_labels = set(labels)
    n_noise = int(np.sum(labels == -1))
    n_clusters = len(unique_labels - {-1})

    # Compute metrics on non-noise points if DBSCAN produced noise (-1)
    mask = labels != -1
    if n_clusters < 2 or np.sum(mask) <= n_clusters:
        return {
            "Algorithm": name,
            "Clusters": n_clusters,
            "Noise Points": n_noise,
            "Silhouette": float("nan"),
            "Calinski-Harabasz": float("nan"),
            "Davies-Bouldin": float("nan"),
        }

    X_eval = X[mask]
    labels_eval = labels[mask]
    return {
        "Algorithm": name,
        "Clusters": n_clusters,
        "Noise Points": n_noise,
        "Silhouette": silhouette_score(X_eval, labels_eval),
        "Calinski-Harabasz": calinski_harabasz_score(X_eval, labels_eval),
        "Davies-Bouldin": davies_bouldin_score(X_eval, labels_eval),
    }


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: Import Dataset (No Target Variable)
    # =========================================================================
    print("=" * 75)
    print("STEP 1: Importing Dataset (Mall_Customers.csv)")
    print("=" * 75)

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape:  {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicates:     {int(df.duplicated().sum())}")
    print("\nFirst 5 rows:")
    print(df.head())

    # Drop ID column; keep Genre separately for post-clustering interpretation
    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])

    feature_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    # =========================================================================
    # STEP 2: Outlier Analysis, Cleaning & Standardization
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 2: Outlier Inspection, IQR Clipping & Standardization")
    print("=" * 75)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for idx, col in enumerate(feature_cols):
        sns.boxplot(x=df[col], ax=axes[0, idx], color="#4C72B0")
        axes[0, idx].set_title(f"{col} (Before)")
        axes[0, idx].set_xlabel("")

    for col in feature_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        print(f"  {col:25s}: {n_out} outliers (bounds: [{lower:.2f}, {upper:.2f}])")
        if n_out > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)

    for idx, col in enumerate(feature_cols):
        sns.boxplot(x=df[col], ax=axes[1, idx], color="#2E8B57")
        axes[1, idx].set_title(f"{col} (After IQR Clipping)")
        axes[1, idx].set_xlabel("")

    fig.suptitle("BoxPlots Before and After Outlier Treatment", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])

    # =========================================================================
    # STEP 3: Dimensionality Reduction (PCA & t-SNE)
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 3: Dimensionality Reduction via PCA and t-SNE (3D -> 2D)")
    print("=" * 75)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA explained variance ratio: {np.round(pca.explained_variance_ratio_, 4)} "
          f"(Total: {pca.explained_variance_ratio_.sum():.4f})")

    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42)
    X_tsne = tsne.fit_transform(X_scaled)

    # =========================================================================
    # STEP 5: Optimal Cluster Selection (Elbow, Silhouette, Dendrogram)
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 5: Determining Optimal Number of Clusters (k = 2..10)")
    print("=" * 75)

    k_range = list(range(2, 11))
    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels)
        silhouettes.append(sil)
        print(f"  k = {k:2d} | Inertia (WCSS) = {km.inertia_:7.2f} | Silhouette = {sil:.4f}")

    optimal_k = k_range[int(np.argmax(silhouettes))]
    print(f"\nSelected optimal k (by peak Silhouette Score): k = {optimal_k}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(k_range, inertias, marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_title("Elbow Method (K-Means WCSS)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(k_range, silhouettes, marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(optimal_k, color="red", linestyle="--", label=f"Optimal k = {optimal_k}")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    linked = linkage(X_scaled, method="ward")
    dendrogram(linked, truncate_mode="lastp", p=15, ax=axes[2], color_threshold=7.0)
    axes[2].set_title("Hierarchical Clustering Dendrogram (Ward)")
    axes[2].set_xlabel("Cluster Size / Sample Index")
    axes[2].set_ylabel("Euclidean Distance")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_optimal_k_and_dendrogram.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # STEP 4 & 6: Train Multiple Clustering Models & Evaluate Quality
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 4 & 6: Clustering Models & Quality Evaluation")
    print("=" * 75)

    # 1. K-Means
    kmeans = KMeans(n_clusters=optimal_k, n_init=20, random_state=42)
    labels_km = kmeans.fit_predict(X_scaled)

    # 2. Hierarchical (Agglomerative)
    agg = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    labels_agg = agg.fit_predict(X_scaled)

    # 3. Gaussian Mixture Model (GMM)
    gmm = GaussianMixture(n_components=optimal_k, n_init=10, random_state=42)
    labels_gmm = gmm.fit_predict(X_scaled)

    # 4. DBSCAN (tune eps & min_samples for valid cluster separation)
    best_db_score = -1.0
    best_db_params = (0.55, 5)
    labels_db = None

    for eps in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75]:
        for ms in [4, 5, 6]:
            cand = DBSCAN(eps=eps, min_samples=ms).fit_predict(X_scaled)
            n_cl = len(set(cand) - {-1})
            noise_ratio = float(np.mean(cand == -1))
            if n_cl >= 2 and noise_ratio <= 0.30:
                mask = cand != -1
                sc = silhouette_score(X_scaled[mask], cand[mask])
                if sc > best_db_score:
                    best_db_score = sc
                    best_db_params = (eps, ms)
                    labels_db = cand

    if labels_db is None:
        labels_db = DBSCAN(eps=0.55, min_samples=5).fit_predict(X_scaled)

    print(f"DBSCAN tuned parameters: eps={best_db_params[0]}, min_samples={best_db_params[1]}")

    metrics_list = [
        evaluate_clustering(X_scaled, labels_km, f"K-Means (k={optimal_k})"),
        evaluate_clustering(X_scaled, labels_agg, f"Agglomerative Ward (k={optimal_k})"),
        evaluate_clustering(X_scaled, labels_gmm, f"Gaussian Mixture (k={optimal_k})"),
        evaluate_clustering(X_scaled, labels_db, f"DBSCAN (eps={best_db_params[0]})"),
    ]

    metrics_df = pd.DataFrame(metrics_list).set_index("Algorithm")
    print("\nClustering Quality Comparison:")
    print(metrics_df.round(4).to_string())

    # Cluster profiling for best model (K-Means)
    df_profile = df.copy()
    df_profile["Cluster"] = labels_km
    print(f"\nCustomer Segment Profiles (K-Means, k={optimal_k}):")
    summary = df_profile.groupby("Cluster").agg(
        Count=("Age", "count"),
        Avg_Age=("Age", "mean"),
        Avg_Income_k=("Annual Income (k$)", "mean"),
        Avg_Spending=("Spending Score (1-100)", "mean"),
        Female_Share=("Genre", lambda s: (s == "Female").mean()),
    )
    print(summary.round(2).to_string())

    # Plot 3: 2x2 PCA Comparison of all 4 clustering methods
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    algos = [
        (f"K-Means (k={optimal_k})", labels_km),
        (f"Agglomerative Ward (k={optimal_k})", labels_agg),
        (f"Gaussian Mixture (k={optimal_k})", labels_gmm),
        (f"DBSCAN (eps={best_db_params[0]}, min_samples={best_db_params[1]})", labels_db),
    ]

    for ax, (title, lbls) in zip(axes.flatten(), algos):
        unique_lbls = sorted(set(lbls))
        palette = sns.color_palette("tab10", len([u for u in unique_lbls if u != -1]))
        color_idx = 0
        for lbl in unique_lbls:
            mask = lbls == lbl
            if lbl == -1:
                ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c="gray", marker="x", s=35, label="Noise (-1)")
            else:
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    color=palette[color_idx],
                    s=45,
                    alpha=0.85,
                    label=f"Cluster {lbl}",
                )
                color_idx += 1
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Clustering Results Projected onto 2D PCA Space", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_clustering_pca_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: t-SNE projection & Annual Income vs Spending Score segmentation
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.scatterplot(
        x=X_tsne[:, 0],
        y=X_tsne[:, 1],
        hue=labels_km,
        palette="tab10",
        s=55,
        ax=axes[0],
        legend="full",
    )
    axes[0].set_title(f"K-Means (k={optimal_k}) in 2D t-SNE Space", fontsize=12)
    axes[0].set_xlabel("t-SNE Dimension 1")
    axes[0].set_ylabel("t-SNE Dimension 2")

    sns.scatterplot(
        x=df["Annual Income (k$)"],
        y=df["Spending Score (1-100)"],
        hue=labels_km,
        palette="tab10",
        s=60,
        ax=axes[1],
        legend="full",
    )
    axes[1].set_title(f"Customer Segments: Annual Income vs. Spending Score (k={optimal_k})", fontsize=12)
    axes[1].set_xlabel("Annual Income (k$)")
    axes[1].set_ylabel("Spending Score (1-100)")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_tsne_and_segments.png", dpi=150)
    plt.close(fig)

    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("Lab 7 pipeline completed successfully.")


if __name__ == "__main__":
    main()