from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "healthy_meal_plans.csv"
PLOTS_DIR = BASE_DIR / "plots"


def count_iqr_outliers(df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float, int]]:
    report = {}
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        report[col] = (lower, upper, count)
    return report


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: Import Dataset
    # =========================================================================
    print("=" * 75)
    print("STEP 1: Importing Dataset (healthy_meal_plans.csv)")
    print("=" * 75)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nFirst 5 rows:")
    print(df.head())

    target_col = "is_healthy"
    continuous_cols = ["num_ingredients", "calories", "prep_time", "protein", "fat", "carbs"]
    binary_cols = ["vegan", "vegetarian", "keto", "paleo", "gluten_free", "mediterranean"]
    categorical_cols = ["meal_name"]

    # =========================================================================
    # STEP 2: Missing Values, Outliers & EDA
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 2: Data Cleaning (Missing Values & Outliers Check)")
    print("=" * 75)

    missing_total = int(df.isna().sum().sum())
    print(f"Total missing values: {missing_total}")

    if df.duplicated().sum() > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Duplicates removed. New shape: {df.shape}")

    outlier_report = count_iqr_outliers(df, continuous_cols)
    print("\nIQR Outlier analysis for continuous features:")
    for col, (lo, hi, cnt) in outlier_report.items():
        print(f"  {col:16s}: {cnt:2d} outliers (IQR bounds: [{lo:.3f}, {hi:.3f}])")
        if cnt > 0:
            df[col] = df[col].clip(lower=lo, upper=hi)

    # Plot 1: Continuous feature distributions and boxplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for idx, col in enumerate(continuous_cols):
        sns.boxplot(x=df[col], ax=axes[idx], color="#4C72B0")
        axes[idx].set_title(f"{col} (min={df[col].min():.2f}, max={df[col].max():.2f})", fontsize=10)
        axes[idx].set_xlabel("")
    fig.suptitle("Continuous Features BoxPlots (Outlier Verification)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Target class distribution & correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 2.2]})
    class_counts = df[target_col].value_counts().sort_index()
    sns.barplot(
        x=["Not Healthy (0)", "Healthy (1)"],
        y=class_counts.values,
        hue=["Not Healthy (0)", "Healthy (1)"],
        palette=["#d62728", "#2ca02c"],
        legend=False,
        ax=axes[0],
    )
    for p in axes[0].patches:
        axes[0].annotate(
            f"{int(p.get_height())} ({p.get_height() / len(df) * 100:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[0].set_title("Target Distribution (is_healthy)", fontsize=12)
    axes[0].set_ylabel("Count")

    corr = df[continuous_cols + binary_cols + [target_col]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}, ax=axes[1])
    axes[1].set_title("Feature Correlation Heatmap", fontsize=12)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_class_balance_and_corr.png", dpi=150)
    plt.close(fig)

    print(f"\nClass distribution:\n{class_counts.to_string()}")

    # =========================================================================
    # STEP 3: Target Variable, Feature Matrix & Train/Test Split
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 3: Forming Feature Matrix, Target & Stratified Train/Test Split")
    print("=" * 75)

    X = df[continuous_cols + binary_cols + categorical_cols]
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(f"Train size: {X_train.shape[0]} samples (positives: {y_train.sum()})")
    print(f"Test size:  {X_test.shape[0]} samples (positives: {y_test.sum()})")

    # Preprocessing pipeline (fitted strictly on train folds to prevent data leakage)
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    binary_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, continuous_cols),
            ("bin", binary_transformer, binary_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    # =========================================================================
    # STEP 4: Build Binary Classification Models (LogReg, SVM, CART)
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 4: Training Logistic Regression, SVM (RBF), and CART")
    print("=" * 75)

    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=42
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=1.5, gamma="scale", probability=True, class_weight="balanced", random_state=42
        ),
        "CART (Decision Tree)": DecisionTreeClassifier(
            criterion="gini", max_depth=5, min_samples_leaf=4, class_weight="balanced", random_state=42
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    roc_data = {}
    pr_data = {}
    conf_matrices = {}

    # =========================================================================
    # STEP 5: Evaluate Model Quality (Test Metrics + 5-Fold Stratified CV)
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 5: Model Evaluation & Comparison")
    print("=" * 75)

    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ])

        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"]
        )

        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "CV ROC-AUC (mean)": cv_scores["test_roc_auc"].mean(),
            "CV F1 (mean)": cv_scores["test_f1"].mean(),
        })

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc)

        p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
        pr_data[name] = (r_curve, p_curve, pr_auc)

        conf_matrices[name] = confusion_matrix(y_test, y_pred)

        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred, target_names=["Not Healthy (0)", "Healthy (1)"], zero_division=0))

    results_df = pd.DataFrame(results).set_index("Model")
    print("\nSummary Comparison Table (Test Set + 5-Fold CV):")
    print(results_df.round(4).to_string())

    # Plot 3: Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, cm) in zip(axes, conf_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax,
        )
        ax.set_title(name, fontsize=11)
    fig.suptitle("Confusion Matrices on Test Set", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), colors):
        axes[0].plot(fpr, tpr, linewidth=2.2, color=color, label=f"{name} (AUC = {auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline (AUC = 0.500)")
    axes[0].set_title("ROC Curves", fontsize=12)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=9)

    baseline_pr = y_test.mean()
    for (name, (rec_c, prec_c, ap_val)), color in zip(pr_data.items(), colors):
        axes[1].plot(rec_c, prec_c, linewidth=2.2, color=color, label=f"{name} (AP = {ap_val:.3f})")
    axes[1].axhline(baseline_pr, color="black", linestyle="--", linewidth=1, label=f"Baseline (AP = {baseline_pr:.3f})")
    axes[1].set_title("Precision-Recall Curves", fontsize=12)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_roc_and_pr_curves.png", dpi=150)
    plt.close(fig)

    # Plot 5: Metrics Comparison Bar Chart
    plot_metrics = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    ax = results_df[plot_metrics].plot(kind="bar", figsize=(12, 5.5), width=0.75)
    ax.set_title("Binary Classification Models Comparison (Test Set)", fontsize=13)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    plt.xticks(rotation=0)
    ax.legend(loc="upper right", ncol=5, fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_metrics_comparison.png", dpi=150)
    plt.close()

    # Plot 6: CART Decision Tree Visualization (top 3 levels for readability)
    cart_pipe = pipelines["CART (Decision Tree)"]
    ohe_feature_names = cart_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(categorical_cols)
    all_feature_names = continuous_cols + binary_cols + list(ohe_feature_names)

    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        cart_pipe.named_steps["classifier"],
        feature_names=all_feature_names,
        class_names=["Not Healthy", "Healthy"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("CART Decision Tree Structure (Gini Criterion, Top 3 Levels)", fontsize=14)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "06_cart_decision_tree.png", dpi=150)
    plt.close(fig)

    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("Lab 4 pipeline completed successfully.")


if __name__ == "__main__":
    main()