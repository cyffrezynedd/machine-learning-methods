# Laboratory Work 6: Random Forest Regression and Hyperparameter Tuning

**Variant:** 24 (Even — Random Forest)  
**Dataset:** `scrap price.csv` (205 vehicle records, target variable: `price`)

## Objective

Build, evaluate, and tune a Random Forest regression model on a real-world tabular dataset, optimize hyperparameters systematically using `GridSearchCV`, compare baseline and tuned model quality, and interpret feature contributions using both impurity-based and permutation importance methods.

## Files Overview

- `main.py` — Complete data preprocessing, baseline Random Forest training, hyperparameter sensitivity analysis, `GridSearchCV` optimization, and feature importance interpretation script.
- `requirements.txt` — Python dependencies.
- `plots/` — Generated evaluation and diagnostic charts:
  - `01_eda_price_and_correlations.png`
  - `02_hyperparameter_sensitivity.png`
  - `03_predictions_and_residuals.png`
  - `04_feature_importance.png`

---

## Methodology & Workflow

### 1. Data Preparation & Feature Engineering
- Loaded `scrap price.csv` (`205 x 26`), verified `0` missing values and `0` duplicates, and removed `ID`.
- Extracted and normalized manufacturer `brand` from `name` (correcting spelling inconsistencies such as `maxda`, `porcshce`, `toyouta`, `vokswagen`, `vw`).
- Engineered domain features: `power_to_weight`, `avg_mpg`, and `car_volume`.
- Built a `ColumnTransformer` pipeline (median imputation + `StandardScaler` for numeric features; mode imputation + `OneHotEncoder` for nominal categories) fitted exclusively on `X_train` to prevent data leakage.

### 2. Baseline Model & Evaluation
- Trained a default `RandomForestRegressor(random_state=42)` on an 80/20 train-test split.
- Evaluated model quality via **MSE**, **RMSE**, **MAE**, **$R^2$**, and 5-fold cross-validated $R^2$.

### 3. Hyperparameter Sensitivity & `GridSearchCV`
- Analyzed the impact of `n_estimators` and `max_depth` on Train vs. Test $R^2$ (`02_hyperparameter_sensitivity.png`).
- Executed 5-fold `GridSearchCV` across `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `max_features`.
- Re-evaluated the optimal model and visualized actual vs. predicted prices alongside residual distributions (`03_predictions_and_residuals.png`).

### 4. Feature Importance Interpretation (`04_feature_importance.png`)
- **MDI (Mean Decrease in Impurity):** Measures total variance reduction across tree splits on transformed features.
- **Permutation Importance:** Measures the actual drop in Test $R^2$ when each original column is randomly shuffled, providing an unbiased estimate free from high-cardinality bias.
- **Key Findings:** Physical size and engine performance metrics (`enginesize`, `curbweight`, `horsepower`, `car_volume`, `carwidth`) together with fuel economy (`highwaympg`, `avg_mpg`) contribute the largest predictive power toward vehicle pricing.

---

## How to Run

```bash
cd lab6
pip install -r requirements.txt
python main.py
```