# NS Train Punctuality Forecast

MSc thesis — Applied Data Science, Utrecht University  
Forecasting daily NS train punctuality (% travelers within 3 min) using Random Forest, XGBoost, and Ridge Regression.

* Data is excluded in this repo for data privacy *

---

## Run order

Scripts must be run in order. Each step depends on the output of the previous one.

### Step 1 — Build training data
```
python scripts/data_prep_1.py
```
Reads BAO files from `data/raw/`, computes the daily punctuality target and all features.

**Output:**
- `data/processed/punctuality_daily.csv`
- `data/processed/xgb_training_data.csv`
- `data/processed/xgb_val_features.csv`

---

### Step 2 — Build material type features
```
python scripts/data_prep_2.py
```
Extracts daily rolling stock and service type shares from BAO files and joins them to the training data.

**Output:**
- `data/processed/material_type_features.csv`

---

### Step 3 — Train models
Run each model independently (order does not matter):

```
python scripts/rf_model.py
python scripts/xgb_model.py
python scripts/ridge_model.py
```

Each script trains a model, evaluates it on the validation set (Jan–Mar 2026) and test set (Apr–May 2026), generates a recursive forecast for May–Dec 2026, and saves results.

**Output per model:**
- `data/processed/models/<model>_model.pkl`
- `data/processed/<model>_validation_predictions.csv`
- `data/processed/<model>_predictions_2026.csv`
- `plots/<model>_validation_performance.png`
- `plots/<model>_forecast_may_dec_2026.png`

---

### Step 4 — Diebold-Mariano significance test
```
python scripts/diebold_mariano.py
```
Runs pairwise DM tests (RF vs Ridge, XGBoost vs Ridge, RF vs XGBoost) on the validation set.

**Output:** `plots/diebold_mariano.png`

---

### Step 5 — SHAP analysis
```
python scripts/shap_analysis.py
```
Computes SHAP values for RF and XGBoost and generates feature importance plots.

**Output:**
- `plots/shap_rf_beeswarm.png`
- `plots/shap_xgb_beeswarm.png`
- `plots/shap_importance_compare.png`

---

## Data

Raw BAO files go in `data/raw/`. These are not included in this repository (too large).  
Processed files are saved to `data/processed/` and model files to `data/processed/models/`.

---

## Project structure

```
scripts/        Model and analysis scripts (run in order above)
data/raw/       Raw BAO input files (not in repo)
data/processed/ Processed CSVs and trained model .pkl files
plots/          All generated figures
```
