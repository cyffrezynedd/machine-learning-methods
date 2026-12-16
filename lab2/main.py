import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import Binarizer, MinMaxScaler, StandardScaler

sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "scrap price.csv"
PLOTS_DIR = BASE_DIR / "plots"
OUTPUT_DIR = BASE_DIR / "output"


def extract_clean_brand(car_name: str) -> str:
    """Extract and normalize manufacturer brand from vehicle name."""
    raw_brand = str(car_name).strip().split()[0].lower()
    typo_map = {
        "maxda": "mazda",
        "porcshce": "porsche",
        "toyouta": "toyota",
        "vokswagen": "volkswagen",
        "vw": "volkswagen",
        "alfa-romero": "alfa-romeo",
    }
    return typo_map.get(raw_brand, raw_brand)


def plot_missing_heatmap(df: pd.DataFrame, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
    ax.set_title(title, fontsize=13, pad=10)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, cols: list[str], title: str, save_path: Path) -> None:
    n_cols = 4
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.2 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, col in enumerate(cols):
        sns.histplot(df[col], kde=True, ax=axes[idx], bins=20, color="#2B5B84")
        axes[idx].set_title(col, fontsize=10)
        axes[idx].set_xlabel("")

    for idx in range(len(cols), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, cols: list[str], title: str, save_path: Path) -> None:
    n_cols = 4
    n_rows = math.ceil(len(cols) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2.8 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, col in enumerate(cols):
        sns.boxplot(x=df[col], ax=axes[idx], color="#4C72B0", fliersize=4)
        axes[idx].set_title(col, fontsize=10)
        axes[idx].set_xlabel("")

    for idx in range(len(cols), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, title: str, save_path: Path) -> None:
    corr = df.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.4,
        annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def count_iqr_outliers(df: pd.DataFrame, cols: list[str]) -> dict[str, dict]:
    report = {}
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers_count = int(((df[col] < lower) | (df[col] > upper)).sum())
        report[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower": lower,
            "upper": upper,
            "outliers": outliers_count,
        }
    return report


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: Import Dataset
    # =========================================================================
    print("=" * 70)
    print("STEP 1: Importing Dataset")
    print("=" * 70)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Duplicate rows:", df.duplicated().sum())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types summary:")
    print(df.dtypes.value_counts())

    # Drop non-informative ID column
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # =========================================================================
    # STEP 2: Missing Values & Outlier Analysis + Treatment + Verification
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Missing Values & Anomaly/Outlier Analysis (Before)")
    print("=" * 70)
    missing_before = df.isna().sum()
    print(f"Total missing values before treatment: {int(missing_before.sum())}")
    print("\nDescriptive statistics (numeric):")
    print(df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]])

    outliers_before = count_iqr_outliers(df, numeric_cols)
    print("\nIQR Outlier counts BEFORE treatment:")
    for col, stats in outliers_before.items():
        if stats["outliers"] > 0:
            print(
                f"  {col:18s}: {stats['outliers']:2d} outliers "
                f"(bounds: [{stats['lower']:.2f}, {stats['upper']:.2f}])"
            )

    # Generate BEFORE visualizations
    plot_missing_heatmap(
        df, "Missing Values Heatmap (Before Treatment)", PLOTS_DIR / "01_missing_before.png"
    )
    plot_distributions(
        df, numeric_cols, "Numeric Feature Distributions (Before Treatment)", PLOTS_DIR / "02_distributions_before.png"
    )
    plot_boxplots(
        df, numeric_cols, "Numeric Feature BoxPlots (Before Treatment)", PLOTS_DIR / "03_boxplots_before.png"
    )
    plot_correlation_heatmap(
        df, "Feature Correlation Heatmap (Before Treatment)", PLOTS_DIR / "04_correlation_heatmap.png"
    )

    # Imputation pipeline (safeguard for missing values)
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
    df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

    # Outlier treatment via IQR Winsorization (capping to [Q1 - 1.5*IQR, Q3 + 1.5*IQR])
    for col, stats in outliers_before.items():
        if stats["outliers"] > 0:
            df[col] = df[col].clip(lower=stats["lower"], upper=stats["upper"])

    # Verify AFTER treatment
    missing_after = int(df.isna().sum().sum())
    outliers_after = count_iqr_outliers(df, numeric_cols)
    total_outliers_after = sum(s["outliers"] for s in outliers_after.values())

    print("\nVerification AFTER treatment:")
    print(f"  Total missing values: {missing_after}")
    print(f"  Total IQR outliers:   {total_outliers_after}")

    plot_missing_heatmap(
        df, "Missing Values Heatmap (After Treatment)", PLOTS_DIR / "05_missing_after.png"
    )
    plot_boxplots(
        df, numeric_cols, "Numeric Feature BoxPlots (After Outlier Treatment)", PLOTS_DIR / "06_boxplots_after.png"
    )
    plot_distributions(
        df, numeric_cols, "Numeric Feature Distributions (After Treatment)", PLOTS_DIR / "07_distributions_after.png"
    )

    # =========================================================================
    # STEP 3: Feature Engineering & Categorical Encoding
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Feature Engineering & Categorical Encoding")
    print("=" * 70)

    # 3.1 Generate new domain features (>= 2 required; creating 4 meaningful features)
    df["brand"] = df["name"].apply(extract_clean_brand)
    df["power_to_weight"] = df["horsepower"] / df["curbweight"]
    df["avg_mpg"] = (df["citympg"] + df["highwaympg"]) / 2.0
    df["car_volume"] = df["carlength"] * df["carwidth"] * df["carheight"]
    df["hp_per_liter"] = df["horsepower"] / df["enginesize"]

    # Threshold binarization using sklearn Binarizer on horsepower (e.g., > 110 HP -> 1)
    hp_binarizer = Binarizer(threshold=110.0)
    df["is_high_horsepower"] = hp_binarizer.fit_transform(df[["horsepower"]]).astype(int)

    # Drop raw free-text model name after extracting normalized brand
    df = df.drop(columns=["name"])

    print("Engineered features added: brand, power_to_weight, avg_mpg, car_volume, hp_per_liter, is_high_horsepower")
    print(f"Unique normalized brands: {df['brand'].nunique()}")

    # 3.2 Binary encoding (0/1) for binary categorical columns
    df["fueltypes"] = df["fueltypes"].map({"diesel": 0, "gas": 1})
    df["aspiration"] = df["aspiration"].map({"std": 0, "turbo": 1})
    df["doornumbers"] = df["doornumbers"].map({"two": 0, "four": 1})
    df["enginelocation"] = df["enginelocation"].map({"front": 0, "rear": 1})

    # 3.3 Ordinal encoding for cylinder count (preserving natural numerical order)
    cylinder_map = {
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "eight": 8,
        "twelve": 12,
    }
    df["cylindernumber"] = df["cylindernumber"].map(cylinder_map)

    # 3.4 One-Hot Encoding (OHE) for nominal multi-class categorical features
    ohe_cols = ["carbody", "drivewheels", "enginetype", "fuelsystem", "brand"]
    df_encoded = pd.get_dummies(df, columns=ohe_cols, drop_first=False, dtype=int)

    print(f"Encoded dataset shape: {df_encoded.shape[0]} rows x {df_encoded.shape[1]} columns")

    # =========================================================================
    # STEP 4: Standardization and Normalization
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Standardization (Z-score) & Normalization (Min-Max [0, 1])")
    print("=" * 70)

    target_col = "price"
    feature_cols = [c for c in df_encoded.columns if c != target_col]

    # Identify continuous / non-binary features to scale (or scale all feature columns consistently)
    binary_or_ohe_cols = [
        c for c in feature_cols
        if set(df_encoded[c].unique()).issubset({0, 1})
    ]
    continuous_cols = [c for c in feature_cols if c not in binary_or_ohe_cols]

    # 4.1 Standardization (StandardScaler: mean = 0, std = 1)
    std_scaler = StandardScaler()
    df_standardized = df_encoded.copy()
    df_standardized[continuous_cols] = std_scaler.fit_transform(df_encoded[continuous_cols])

    # 4.2 Normalization (MinMaxScaler: range [0, 1])
    minmax_scaler = MinMaxScaler()
    df_normalized = df_encoded.copy()
    df_normalized[continuous_cols] = minmax_scaler.fit_transform(df_encoded[continuous_cols])

    print("Standardized continuous features (sample mean / std):")
    print(df_standardized[continuous_cols[:5]].agg(["mean", "std"]).round(4))

    print("\nNormalized continuous features (sample min / max):")
    print(df_normalized[continuous_cols[:5]].agg(["min", "max"]).round(4))

    # Plot scaling comparison for key numeric features
    sample_cols = ["curbweight", "enginesize", "horsepower", "power_to_weight"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for col in sample_cols:
        sns.kdeplot(df_encoded[col], ax=axes[0], label=col)
        sns.kdeplot(df_standardized[col], ax=axes[1], label=col)
        sns.kdeplot(df_normalized[col], ax=axes[2], label=col)

    axes[0].set_title("Original Continuous Features")
    axes[1].set_title("Standardized (StandardScaler)")
    axes[2].set_title("Normalized (MinMaxScaler [0, 1])")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "08_scaling_comparison.png", dpi=150)
    plt.close(fig)

    # Save processed datasets
    df_standardized.to_csv(OUTPUT_DIR / "car_price_standardized.csv", index=False)
    df_normalized.to_csv(OUTPUT_DIR / "car_price_normalized.csv", index=False)

    print(f"\nAll plots saved to:   {PLOTS_DIR}")
    print(f"Processed CSVs saved: {OUTPUT_DIR}")
    print("Lab 2 pipeline completed successfully.")


if __name__ == "__main__":
    main()