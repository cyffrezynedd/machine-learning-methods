# Laboratory Work 7: Unsupervised Clustering, Dimensionality Reduction, and Cluster Evaluation

**Variant:** 24  
**Dataset:** `Mall_Customers.csv` (200 customer records, 5 attributes)

## Objective

Apply unsupervised clustering algorithms to segment mall customers without a target label, preprocess and standardize features, project high-dimensional representations into 2D via PCA and t-SNE, determine the optimal number of clusters, and compare clustering quality using internal validation metrics.

## Files Overview

- `Mall_Customers.csv` — Customer demographics and spending behavior dataset (`CustomerID`, `Genre`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`).
- `main.py` — Complete clustering, dimensionality reduction, hyperparameter selection, and evaluation pipeline.
- `requirements.txt` — Python dependencies.
- `plots/` — Generated visualizations:
  - `01_eda_boxplots.png`
  - `02_optimal_k_and_dendrogram.png`
  - `03_clustering_pca_comparison.png`
  - `04_tsne_and_segments.png`

---

## Methodology & Workflow

### 1. Data Cleaning & Standardization
- Dropped the identifier `CustomerID` and verified `0` missing values and `0` duplicates.
- Inspected numeric attributes (`Age`, `Annual Income (k$)`, `Spending Score (1-100)`) via BoxPlots and clipped 2 high-income IQR outliers (`01_eda_boxplots.png`).
- Standardized features using `StandardScaler` so Euclidean distance metrics are not dominated by income scale. Retained `Genre` for post-clustering segment profiling.

### 2. Dimensionality Reduction (PCA & t-SNE)
- Applied **PCA (`n_components=2`)** to project the 3D standardized space into two principal components while reporting explained variance ratios.
- Applied **t-SNE (`n_components=2`, `perplexity=30`)** to inspect non-linear local neighborhood structure (`04_tsne_and_segments.png`).

### 3. Optimal Number of Clusters
- Evaluated $k \in [2, 10]$ using the **Elbow Method (WCSS)** and **Silhouette Score**, alongside a **Ward Hierarchical Dendrogram** (`02_optimal_k_and_dendrogram.png`).
- Selected $k = 6$ (peak Silhouette Score on the 3D standardized space), separating customers into distinct age, income, and spending cohorts.

### 4. Clustering Algorithms & Evaluation
Trained and compared four clustering algorithms (`03_clustering_pca_comparison.png`):
1. **K-Means** (`n_init=20`)
2. **Agglomerative Hierarchical Clustering** (`linkage="ward"`)
3. **Gaussian Mixture Model (GMM)** (`n_init=10`)
4. **DBSCAN** (grid-tuned `eps` and `min_samples` for non-noise Silhouette maximization)

Evaluated cluster compactness and separation using **Silhouette Score** (higher is better), **Calinski-Harabasz Index** (higher is better), and **Davies-Bouldin Index** (lower is better), followed by demographic profiling of each cluster.

---

## How to Run

```bash
cd lab7
pip install -r requirements.txt
python main.py
```