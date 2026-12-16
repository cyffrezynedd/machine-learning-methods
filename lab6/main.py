from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", palette="muted")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "scrap price.csv"
if not DATA_PATH.exists():
    DATA_PATH = BASE_DIR.parent / "lab2" / "scrap price.csv"
PLOTS_DIR = BASE_DIR / "plots"


def extract_clean_brand(car_name: str) -> str:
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


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)

    # =========================================================================
    # STEP 1: Data Preparation, Cleaning & Feature Engineering
    # =========================================================================
    print("=" * 75)
    print("STEP 1: Loading & Preprocessing Dataset (scrap price.csv)")
    print("=" * 75)

    df = pd.read_csv(DATA_PATH)
    print(f"Raw dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values:    {int(df.isna().sum().sum())}")
    print(f"Duplicate rows:    {int(df.duplicated().sum())}")

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # Clean manufacturer brand & engineer domain features
    df["brand"] = df["name"].apply(extract_clean_brand)
    df["power_to_weight"] = df["horsepower"] / df["curbweight"]
    df["avg_mpg"] = (df["citympg"] + df["highwaympg"]) / 2.0
    df["car_volume"] = df["carlength"] * df["carwidth"] * df["carheight"]
    df = df.drop(columns=["name"])

    # Binary and ordinal mappings
    df["fueltypes"] = df["fueltypes"].map({"diesel": 0, "gas": 1})
    df["aspiration"] = df["aspiration"].map({"std": 0, "turbo": 1})
    df["doornumbers"] = df["doornumbers"].map({"two": 0, "four": 1})
    df["enginelocation"] = df["enginelocation"].map({"front": 0, "rear": 1})
    cylinder_map = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}
    df["cylindernumber"] = df["cylindernumber"].map(cylinder_map)

    target_col = "price"
    categorical_cols = ["carbody", "drivewheels", "enginetype", "fuelsystem", "brand"]
    numeric_cols = [c for c in df.columns if c not in categorical_cols + [target_col]]

    # Plot 1: Target distribution & top numeric correlations
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.histplot(df[target_col], kde=True, bins=25, color="#2B5B84", ax=axes[0])
    axes[0].set_title("Target Variable Distribution (price)", fontsize=12)
    axes[0].set_xlabel("Price")

    top_corr_cols = (
        df[numeric_cols + [target_col]]
        .corr()[target_col]
        .abs()
        .sort_values(ascending=False)
        .head(10)
        .index
    )
    sns.heatmap(df[top_corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
    axes[1].set_title("Top-10 Price Correlated Numeric Features", fontsize=12)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_price_and_correlations.png", dpi=150)
    plt.close(fig)

    X = df[numeric_cols + categorical_cols]
    y = df[target_col].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    # =========================================================================
    # STEP 2 & 3: Baseline Random Forest Training & Evaluation
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 2 & 3: Baseline Random Forest Regressor (Default Parameters)")
    print("=" * 75)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    baseline_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])
    baseline_cv_r2 = cross_val_score(baseline_pipe, X_train, y_train, cv=cv, scoring="r2").mean()
    baseline_pipe.fit(X_train, y_train)

    y_train_pred_base = baseline_pipe.predict(X_train)
    y_test_pred_base = baseline_pipe.predict(X_test)

    base_train_metrics = evaluate_regression(y_train, y_train_pred_base)
    base_test_metrics = evaluate_regression(y_test, y_test_pred_base)

    print(f"Baseline Train -> MSE: {base_train_metrics['MSE']:.2f}, RMSE: {base_train_metrics['RMSE']:.2f}, "
          f"MAE: {base_train_metrics['MAE']:.2f}, R2: {base_train_metrics['R2']:.4f}")
    print(f"Baseline Test  -> MSE: {base_test_metrics['MSE']:.2f}, RMSE: {base_test_metrics['RMSE']:.2f}, "
          f"MAE: {base_test_metrics['MAE']:.2f}, R2: {base_test_metrics['R2']:.4f}")
    print(f"Baseline 5-Fold CV R2: {baseline_cv_r2:.4f}")

    # =========================================================================
    # STEP 5: Hyperparameter Sensitivity Analysis (n_estimators & max_depth)
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 5: Hyperparameter Sensitivity Analysis")
    print("=" * 75)

    n_trees_list = [10, 25, 50, 100, 150, 200, 300]
    train_r2_trees, test_r2_trees = [], []
    for n_est in n_trees_list:
        p = Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=n_est, random_state=42, n_jobs=-1)),
        ])
        p.fit(X_train, y_train)
        train_r2_trees.append(r2_score(y_train, p.predict(X_train)))
        test_r2_trees.append(r2_score(y_test, p.predict(X_test)))

    depths_list = [2, 4, 6, 8, 10, 14, 20]
    train_r2_depth, test_r2_depth = [], []
    for d in depths_list:
        p = Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=100, max_depth=d, random_state=42, n_jobs=-1)),
        ])
        p.fit(X_train, y_train)
        train_r2_depth.append(r2_score(y_train, p.predict(X_train)))
        test_r2_depth.append(r2_score(y_test, p.predict(X_test)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(n_trees_list, train_r2_trees, marker="o", label="Train R2")
    axes[0].plot(n_trees_list, test_r2_trees, marker="s", label="Test R2")
    axes[0].set_title("Effect of n_estimators on R2")
    axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("R2 Score")
    axes[0].legend()

    axes[1].plot(depths_list, train_r2_depth, marker="o", label="Train R2")
    axes[1].plot(depths_list, test_r2_depth, marker="s", label="Test R2")
    axes[1].set_title("Effect of max_depth on R2")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("R2 Score")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_hyperparameter_sensitivity.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # STEP 6 & 7: GridSearchCV Optimization & Re-evaluation
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 6 & 7: Hyperparameter Tuning via GridSearchCV (5-Fold CV)")
    print("=" * 75)

    param_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 8, 12],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt", 0.7],
    }

    search_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])

    grid_search = GridSearchCV(
        estimator=search_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)

    print("Best hyperparameters found:")
    for k, v in grid_search.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Best 5-Fold CV R2: {grid_search.best_score_:.4f}")

    best_pipe = grid_search.best_estimator_
    y_train_pred_tuned = best_pipe.predict(X_train)
    y_test_pred_tuned = best_pipe.predict(X_test)

    tuned_train_metrics = evaluate_regression(y_train, y_train_pred_tuned)
    tuned_test_metrics = evaluate_regression(y_test, y_test_pred_tuned)

    comparison_df = pd.DataFrame([
        {"Model": "Baseline RF (Train)", **base_train_metrics},
        {"Model": "Tuned RF (Train)", **tuned_train_metrics},
        {"Model": "Baseline RF (Test)", **base_test_metrics},
        {"Model": "Tuned RF (Test)", **tuned_test_metrics},
    ]).set_index("Model")
    print("\nPerformance Comparison (Baseline vs. GridSearchCV Tuned):")
    print(comparison_df.round(4).to_string())

    # =========================================================================
    # STEP 4: Visualize Predictions & Residuals (Baseline vs Tuned)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    min_p, max_p = y_test.min(), y_test.max()
    axes[0].scatter(y_test, y_test_pred_base, alpha=0.7, label=f"Baseline (R2={base_test_metrics['R2']:.3f})")
    axes[0].scatter(y_test, y_test_pred_tuned, alpha=0.7, marker="^", label=f"Tuned (R2={tuned_test_metrics['R2']:.3f})")
    axes[0].plot([min_p, max_p], [min_p, max_p], "k--", linewidth=1.2, label="Ideal Prediction")
    axes[0].set_title("Actual vs. Predicted Car Price (Test Set)")
    axes[0].set_xlabel("Actual Price")
    axes[0].set_ylabel("Predicted Price")
    axes[0].legend()

    res_base = y_test - y_test_pred_base
    res_tuned = y_test - y_test_pred_tuned
    axes[1].scatter(y_test_pred_base, res_base, alpha=0.7, label=f"Baseline (RMSE={base_test_metrics['RMSE']:.0f})")
    axes[1].scatter(y_test_pred_tuned, res_tuned, alpha=0.7, marker="^", label=f"Tuned (RMSE={tuned_test_metrics['RMSE']:.0f})")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals Plot (Actual - Predicted)")
    axes[1].set_xlabel("Predicted Price")
    axes[1].set_ylabel("Residual")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_predictions_and_residuals.png", dpi=150)
    plt.close(fig)

    # =========================================================================
    # STEP 8 & 9: Feature Importance Interpretation & Visualization
    # =========================================================================
    print("\n" + "=" * 75)
    print("STEP 8 & 9: Feature Importance Analysis (MDI & Permutation Importance)")
    print("=" * 75)

    ohe_names = list(
        best_pipe.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["ohe"]
        .get_feature_names_out(categorical_cols)
    )
    transformed_feature_names = numeric_cols + ohe_names
    mdi_importances = pd.Series(
        best_pipe.named_steps["model"].feature_importances_,
        index=transformed_feature_names,
    ).sort_values(ascending=False)

    perm_result = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=15, random_state=42, scoring="r2", n_jobs=-1
    )
    perm_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": perm_result.importances_mean,
        "importance_std": perm_result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    print("Top-10 Features by MDI (Impurity Reduction):")
    print(mdi_importances.head(10).round(4).to_string())

    print("\nTop-10 Features by Permutation Importance on Test Set (R2 drop):")
    print(perm_df.head(10).round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    top_mdi = mdi_importances.head(12).iloc[::-1]
    axes[0].barh(top_mdi.index, top_mdi.values, color="#2B5B84")
    axes[0].set_title("Top-12 Features: MDI Importance (Transformed Features)")
    axes[0].set_xlabel("Mean Decrease in Impurity")

    top_perm = perm_df.head(12).iloc[::-1]
    axes[1].barh(
        top_perm["feature"],
        top_perm["importance_mean"],
        xerr=top_perm["importance_std"],
        color="#2E8B57",
        capsize=3,
    )
    axes[1].set_title("Top-12 Features: Permutation Importance (Test R2 Drop)")
    axes[1].set_xlabel("Mean R2 Decrease on Permutation")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_feature_importance.png", dpi=150)
    plt.close(fig)

    print(f"\nAll plots saved to: {PLOTS_DIR}")
    print("Lab 6 pipeline completed successfully.")


if __name__ == "__main__":
    main()