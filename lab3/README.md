# Laboratory Work 2: Data Collection, Exploratory Analysis, and Preprocessing

**Variant:** 24  
**Dataset:** `scrap price.csv` (205 vehicle records, 26 attributes)

## Objective

Master practical tools and workflows for tabular data ingestion, exploratory data analysis (EDA), anomaly and outlier remediation, feature engineering, categorical encoding, and feature scaling (standardization and normalization).

## Files Overview

- `scrap price.csv` — Raw vehicle specifications and pricing dataset (205 rows, 26 columns).
- `main.py` — End-to-end preprocessing and visualization pipeline implementing all 4 steps of the assignment.
- `requirements.txt` — Python dependencies required to run the pipeline.
- `plots/` — Generated diagnostic charts (before and after cleaning, correlation heatmap, scaling comparison).
- `output/` — Exported ML-ready datasets (`car_price_standardized.csv`, `car_price_normalized.csv`).

---

## Pipeline Walkthrough

### 1. Data Import & Initial Inspection
- Loaded `scrap price.csv` using `pandas.read_csv`.
- Verified dataset dimensions (`205 x 26`), data types, and checked for duplicate rows (`0` duplicates).
- Dropped the non-informative identifier column `ID`.

### 2. Missing Values & Outlier Detection / Treatment
- **Missing Values Check:** Inspected via `df.isna().sum()` and visualized with a missingness heatmap (`01_missing_before.png`). Confirmed `0` explicit missing values; applied `SimpleImputer` (median for numeric, most frequent for categorical) as a pipeline safeguard and verified post-treatment completeness (`05_missing_after.png`).
- **Outlier Detection:** Analyzed numeric distributions (`02_distributions_before.png`), BoxPlots (`03_boxplots_before.png`), and pairwise correlations (`04_correlation_heatmap.png`). Identified statistical IQR outliers across features such as `compressionratio` (caused by diesel vs. gasoline engines), `enginesize`, `horsepower`, `citympg`, `highwaympg`, `wheelbase`, `carwidth`, `stroke`, `peakrpm`, and `price`.
- **Outlier Treatment & Verification:** Applied IQR Winsorization (clipping extreme values to `[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]`) to preserve all 205 samples without row loss. Re-plotted BoxPlots (`06_boxplots_after.png`) and distributions (`07_distributions_after.png`), confirming **0 remaining IQR outliers**.

### 3. Feature Engineering & Categorical Encoding
- **New Features Generated:**
  - `brand` — Extracted from `name` with typo normalization (`maxda` -> `mazda`, `porcshce` -> `porsche`, `toyouta` -> `toyota`, `vokswagen`/`vw` -> `volkswagen`, `alfa-romero` -> `alfa-romeo`).
  - `power_to_weight` — Ratio `horsepower / curbweight`.
  - `avg_mpg` — Combined fuel efficiency `(citympg + highwaympg) / 2`.
  - `car_volume` — Vehicle spatial proxy `carlength * carwidth * carheight`.
  - `hp_per_liter` — Specific output `horsepower / enginesize`.
  - `is_high_horsepower` — Threshold binarization via `sklearn.preprocessing.Binarizer(threshold=110.0)`.
- **Categorical Encoding:**
  - **Binary Encoding (`0/1`):** `fueltypes`, `aspiration`, `doornumbers`, `enginelocation`.
  - **Ordinal Encoding:** `cylindernumber` (`two` -> `2`, ..., `twelve` -> `12`).
  - **One-Hot Encoding (OHE):** Applied to nominal multi-class features (`carbody`, `drivewheels`, `enginetype`, `fuelsystem`, `brand`).

### 4. Standardization & Normalization
- Separated the target variable `price` and scaled continuous features while preserving binary/OHE indicators:
  - **Standardization (`StandardScaler`):** Transformed features to zero mean and unit variance (`mean = 0, std = 1`).
  - **Normalization (`MinMaxScaler`):** Rescaled features to the `[0, 1]` range.
- Generated a comparative KDE plot (`08_scaling_comparison.png`) and exported both processed datasets to `output/`.

---

## How to Run

```bash
cd lab2
pip install -r requirements.txt
python main.py
```

After execution, inspect the generated charts in `lab2/plots/` and processed datasets in `lab2/output/`.