#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Material type features — extraction, enrichment & RF comparison
===============================================================
Steps:
  1. Load all BAO files (Jan 2024 - May 2026), filter on ISBELADENREIZIGERSTREIN == 1
  2. Compute per-day share (%) of each base material type and RIJKARAKTERISTIEKCODE
  3. Fill forecast period (Apr 2026 onwards) with historical median per (month, day-of-week)
  4. Join to daily training/validation data
  5. Compare RF baseline (no material features) vs RF enriched (with material features)
     on the validation set Feb-Mar 2026

Output files:
  data/processed/material_type_features.csv  — daily material feature table (full range)
  plots/material_type_rf_comparison.png       — bar chart comparing baseline vs enriched
"""

import warnings
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

ROOT       = Path(__file__).resolve().parents[1]
DATA_RAW   = ROOT / "data" / "raw"
DATA_PROC  = ROOT / "data" / "processed"
MODELS_DIR = DATA_PROC / "models"
PLOTS_DIR  = ROOT / "plots"

for d in [MODELS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("\n" + "="*80)
print("MATERIAL TYPE FEATURES — EXTRACTION & RF COMPARISON")
print("="*80)

# ============================================================================
# 1. CONFIGURATION
# ============================================================================

# Base material type: first word of the first unit (before the first semicolon).
# ICNG25 (2024 naming) and ICNG (2026 naming) are the same train — normalise to ICNG.
# Any type outside KEEP_TYPES is grouped as 'overig'.
KEEP_TYPES = ['VIRM', 'SLT', 'SNG', 'ICM', 'FLIRT', 'DDZ', 'ICNG', 'NEO', 'MS75']

# RIJKARAKTERISTIEKCODE: keep the four main domestic service types; rest → 'overig'.
KEEP_CODES = ['SPR', 'IC', 'ST', 'HSN']

# BAO columns we actually need
BAO_COLS = ['VERKEERSDATUM', 'MATERIEELTYPE_GEPLAND',
            'RIJKARAKTERISTIEKCODE', 'ISBELADENREIZIGERSTREIN',
            'ISHRNCONCESSIEKPI']

# All BAO files — sorted by name so processing is chronological
BAO_FILES = sorted(DATA_RAW.glob("BAO_*.csv"))

print(f"\nFound {len(BAO_FILES)} BAO files:")
for f in BAO_FILES:
    print(f"  {f.name}")

# ============================================================================
# 2. LOAD AND AGGREGATE ALL BAO FILES  (with disk cache)
# ============================================================================

# Processing ~286M rows takes ~15 minutes. The daily aggregate is cached so
# subsequent runs skip straight to step 3.
# Delete material_daily_counts_cache.csv to force a full rebuild.
CACHE_PATH = DATA_PROC / "material_daily_counts_cache.csv"

print("\n" + "-"*80)
print("STEP 1 — Loading and aggregating BAO files")
print("-"*80)

if CACHE_PATH.exists():
    print(f"  Cache found — loading {CACHE_PATH.name} (delete to rebuild).")
    mat_features = pd.read_csv(CACHE_PATH, parse_dates=['datum'])

else:
    print(f"  No cache — processing {len(BAO_FILES)} BAO files.")
    print(f"  Result will be saved to {CACHE_PATH.name} for future runs.\n")

    # Aggregate each 500k-row chunk immediately so we never hold 286M rows in
    # memory at once.  Per chunk we get a tiny Series (~days × types), which
    # we collect and sum at the end.
    mat_aggs   = []   # (datum, mat_base) → count
    rk_aggs    = []   # (datum, rk_code)  → count
    total_aggs = []   # datum             → count
    total_rows = 0

    for bao_path in BAO_FILES:
        print(f"  Processing {bao_path.name}...", end=" ", flush=True)
        file_rows = 0

        # Pass raw column names to usecols: some files have trailing semicolons
        # on column names (e.g. 'MATERIEELTYPE_GEPLAND;'), so we must match the
        # raw name exactly and strip inside the loop.
        header        = pd.read_csv(bao_path, nrows=0, low_memory=False)
        raw_cols      = list(header.columns)
        available_raw = [c for c in raw_cols if c.rstrip(';').strip() in BAO_COLS]

        for chunk in pd.read_csv(bao_path, usecols=available_raw,
                                  low_memory=False, chunksize=500_000):
            chunk.columns = [c.rstrip(';').strip() for c in chunk.columns]

            if 'ISBELADENREIZIGERSTREIN' in chunk.columns:
                chunk = chunk[chunk['ISBELADENREIZIGERSTREIN'] == 1].copy()
            if chunk.empty:
                continue

            chunk['datum'] = pd.to_datetime(chunk['VERKEERSDATUM'],
                                            errors='coerce').dt.normalize()
            chunk = chunk.dropna(subset=['datum'])

            # Base material type: first word of the first coupled unit
            raw_mat    = chunk['MATERIEELTYPE_GEPLAND'].astype(str)
            first_unit = raw_mat.str.split(';').str[0].str.strip()
            base_type  = first_unit.str.split().str[0].str.upper()
            base_type  = base_type.replace({'ICNG25': 'ICNG'})
            chunk['mat_base'] = base_type.where(base_type.isin(KEEP_TYPES),
                                                other='overig')

            rk = chunk['RIJKARAKTERISTIEKCODE'].astype(str).str.strip().str.upper()
            chunk['rk_code'] = rk.where(rk.isin([c.upper() for c in KEEP_CODES]),
                                        other='overig')

            # Aggregate this chunk immediately (result: ~30 rows, not 500k)
            mat_aggs.append(chunk.groupby(['datum', 'mat_base']).size())
            rk_aggs.append(chunk.groupby(['datum', 'rk_code']).size())
            total_aggs.append(chunk.groupby('datum').size())

            file_rows += len(chunk)

        total_rows += file_rows
        print(f"{file_rows:,} rows")

    print(f"\nTotal passenger movements processed: {total_rows:,}")

    # Sum all per-chunk aggregates
    print("Merging per-chunk aggregates...", end=" ", flush=True)

    daily_total = pd.concat(total_aggs).groupby(level=0).sum().rename('n_total')

    mat_counts = (
        pd.concat(mat_aggs).groupby(level=[0, 1]).sum()
        .unstack(fill_value=0)
    )
    for t in KEEP_TYPES + ['overig']:
        if t not in mat_counts.columns:
            mat_counts[t] = 0
    mat_shares = mat_counts.div(daily_total, axis=0) * 100
    mat_shares.columns = [f'mat_share_{c.lower()}' for c in mat_shares.columns]

    rk_counts = (
        pd.concat(rk_aggs).groupby(level=[0, 1]).sum()
        .unstack(fill_value=0)
    )
    for c in KEEP_CODES + ['overig']:
        if c not in rk_counts.columns:
            rk_counts[c] = 0
    rk_shares = rk_counts.div(daily_total, axis=0) * 100
    rk_shares.columns = [f'rk_share_{c.lower()}' for c in rk_shares.columns]

    mat_features = pd.concat([mat_shares, rk_shares], axis=1).reset_index()
    mat_features['datum'] = pd.to_datetime(mat_features['datum'])
    print("done.")

    mat_features.to_csv(CACHE_PATH, index=False)
    print(f"  Cache saved → {CACHE_PATH.name}")

print(f"\nDaily feature table: {len(mat_features)} days "
      f"({mat_features['datum'].min().date()} – {mat_features['datum'].max().date()})")
print(f"Material type columns: {[c for c in mat_features.columns if c.startswith('mat_')]}")
print(f"Service code columns:  {[c for c in mat_features.columns if c.startswith('rk_')]}")

# ============================================================================
# 3. COMPUTE DAILY SHARES  (done in step 1 — placeholder kept for numbering)
# ============================================================================

print("\n" + "-"*80)
print("STEP 2 — Daily shares ready (computed / loaded in step 1)")
print("-"*80)

# ============================================================================
# 4. FILL FORECAST PERIOD (Apr 2026 +) WITH HISTORICAL MEDIAN
# ============================================================================

print("\n" + "-"*80)
print("STEP 3 — Filling forecast period with historical medians")
print("-"*80)

MAT_COLS = [c for c in mat_features.columns if c.startswith('mat_') or c.startswith('rk_')]

# Add helper columns for the fill-key
mat_features['maand']       = mat_features['datum'].dt.month
mat_features['dag_van_week'] = mat_features['datum'].dt.dayofweek

# Compute median per (month, day-of-week) from observed data only
fill_medians = (
    mat_features.groupby(['maand', 'dag_van_week'])[MAT_COLS]
    .median()
)

# Build a full calendar from Jan 2024 to Dec 2026 and attach features
full_range = pd.DataFrame({
    'datum': pd.date_range('2024-01-01', '2026-12-31', freq='D')
})
full_range['maand']        = full_range['datum'].dt.month
full_range['dag_van_week'] = full_range['datum'].dt.dayofweek

full_range = full_range.merge(mat_features[['datum'] + MAT_COLS],
                               on='datum', how='left')

# For dates with no observed data, fill from the (month, day-of-week) median
missing_mask = full_range[MAT_COLS[0]].isna()
print(f"  Dates with no BAO data (filled by median): {missing_mask.sum()}")

fill_lookup = fill_medians.reset_index()
full_range = full_range.merge(fill_lookup, on=['maand', 'dag_van_week'],
                               how='left', suffixes=('', '_fill'))

for col in MAT_COLS:
    fill_col = col + '_fill'
    if fill_col in full_range.columns:
        full_range[col] = full_range[col].fillna(full_range[fill_col])
        full_range.drop(columns=[fill_col], inplace=True)

# Drop helper columns
full_range.drop(columns=['maand', 'dag_van_week'], inplace=True)

# Save to disk for reuse by other scripts (forecast pipeline etc.)
out_path = DATA_PROC / "material_type_features.csv"
full_range.to_csv(out_path, index=False)
print(f"\nOK: {out_path.name} saved ({len(full_range)} rows, {len(MAT_COLS)} feature columns)")

# ============================================================================
# 5. LOAD MAIN DAILY DATASET AND JOIN MATERIAL FEATURES
# ============================================================================

print("\n" + "-"*80)
print("STEP 4 — Joining material features to daily dataset")
print("-"*80)

train_df = pd.read_csv(DATA_PROC / "xgb_training_data.csv", parse_dates=['datum'])
val_df   = pd.read_csv(DATA_PROC / "xgb_val_features.csv",  parse_dates=['datum'])

TARGET = 'punct_pct'

# Compute lag_3 via date-lookup (consistent with model scripts)
_punct_all = (
    pd.concat([train_df[['datum', TARGET]], val_df[['datum', TARGET]]])
    .dropna(subset=[TARGET])
    .set_index('datum')[TARGET]
)
train_df['punct_lag_3'] = train_df['datum'].apply(
    lambda d: _punct_all.get(pd.Timestamp(d) - pd.Timedelta(days=3), np.nan))
val_df['punct_lag_3'] = val_df['datum'].apply(
    lambda d: _punct_all.get(pd.Timestamp(d) - pd.Timedelta(days=3), np.nan))

# Baseline feature set (identical to rf_model.py)
TEGELCODE_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
DISRUPT_COLS = (
    ['hindermins_totaal', 'opheffingen_totaal', 'zware_vertragingen']
    + [f'n_{l.lower()}_storingen' for l in TEGELCODE_LETTERS]
)
LAG_FILL_COLS = ['punct_lag_3', 'punct_lag_14', 'punct_lag_28', 'punct_lag_365',
                 'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg']

FEATURES_BASE = [
    'maand', 'dag_van_week', 'is_werkdag', 'is_weekend', 'is_feestdag',
    'is_schoolvakantie', 'seizoen',
    'dag_Ma', 'dag_Di', 'dag_Wo', 'dag_Do', 'dag_Vr', 'dag_Za',
    'seizoen_winter', 'seizoen_lente', 'seizoen_zomer',
    'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer',
    'punct_lag_3', 'punct_lag_7', 'punct_lag_14', 'punct_lag_28', 'punct_lag_365',
    'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg',
    'dienstregeling',
] + DISRUPT_COLS

# Fill NaN lag features with training mean (same logic as model scripts)
train_fill_means = {}
for col in LAG_FILL_COLS:
    m = train_df[col].mean()
    train_fill_means[col] = m
    train_df[col] = train_df[col].fillna(m)
for col in LAG_FILL_COLS:
    val_df[col] = val_df[col].fillna(train_fill_means.get(col, 0))

# Join material type features
mat_join = full_range[['datum'] + MAT_COLS]
train_enriched = train_df.merge(mat_join, on='datum', how='left')
val_enriched   = val_df.merge(mat_join, on='datum', how='left')

# Any remaining NaN in material columns → fill with training median
for col in MAT_COLS:
    fill_val = train_enriched[col].median()
    train_enriched[col] = train_enriched[col].fillna(fill_val)
    val_enriched[col]   = val_enriched[col].fillna(fill_val)

FEATURES_ENRICHED = FEATURES_BASE + MAT_COLS

print(f"  Baseline features:  {len(FEATURES_BASE)}")
print(f"  Enriched features:  {len(FEATURES_ENRICHED)}")
print(f"  New material cols:  {MAT_COLS}")

# ============================================================================
# 5b. EXPORT TRAIN / VAL / TEST SETS TO data/processed
# ============================================================================

print("\n" + "-"*80)
print("STEP 4b — Exporting enriched datasets to data/processed")
print("-"*80)

# Train: Jan 2024 – Dec 2025 (full xgb_training_data.csv + material features)
train_out = train_enriched.copy()
train_out.to_csv(DATA_PROC / "material_train_data.csv", index=False)
print(f"  OK: material_train_data.csv  "
      f"({len(train_out)} days, "
      f"{train_out['datum'].min().date()} – {train_out['datum'].max().date()})")

# Val: Feb-Mar 2026 (rows with non-NaN target and month in [2, 3])
val_out = val_enriched[val_enriched['datum'].dt.month.isin([2, 3])].copy()
val_out.to_csv(DATA_PROC / "material_val_data.csv", index=False)
print(f"  OK: material_val_data.csv    "
      f"({len(val_out)} days, "
      f"{val_out['datum'].min().date()} – {val_out['datum'].max().date()})")

# Test: April 2026 (month 4 from val_features — model was not trained on this)
test_out = val_enriched[val_enriched['datum'].dt.month == 4].copy()
test_out.to_csv(DATA_PROC / "material_test_data.csv", index=False)
print(f"  OK: material_test_data.csv   "
      f"({len(test_out)} days, "
      f"{test_out['datum'].min().date()} – {test_out['datum'].max().date()})")

# ============================================================================
# 6. TRAIN AND EVALUATE BOTH RANDOM FOREST MODELS
# ============================================================================

print("\n" + "-"*80)
print("STEP 5 — Training and evaluating RF models")
print("-"*80)

# Validation mask: Feb-Mar 2026 with non-NaN target (consistent with main scripts)
_val_jm = val_df['datum'].dt.month.isin([2, 3]).values
y_val   = val_df[TARGET].values
mask_v  = ~np.isnan(y_val) & _val_jm

y_train = train_df[TARGET].values
w_train = train_df['sample_weight'].values

# Re-use RF hyperparameters from the saved model bundle if available
RF_PARAMS = dict(n_estimators=300, max_depth=None, min_samples_leaf=2,
                 random_state=42, n_jobs=-1)
_rf_pkl = MODELS_DIR / "rf_model.pkl"
if _rf_pkl.exists():
    _bundle = pickle.load(open(str(_rf_pkl), "rb"))
    # Extract hyperparameters that were tuned (if stored)
    stored = _bundle.get('params', {})
    if stored:
        RF_PARAMS.update({k: v for k, v in stored.items()
                          if k in ('n_estimators', 'max_depth', 'min_samples_leaf',
                                   'max_features', 'min_samples_split')})
    print(f"  Using RF params from rf_model.pkl: {RF_PARAMS}")
else:
    print(f"  rf_model.pkl not found — using default params: {RF_PARAMS}")

results = {}

for label, features in [("Baseline RF", FEATURES_BASE),
                         ("Enriched RF", FEATURES_ENRICHED)]:
    print(f"\n  [{label}] Training on {len(train_df)} days...")

    X_tr = train_df[features].values if label == "Baseline RF" \
        else train_enriched[features].values
    X_v  = val_df[features].values if label == "Baseline RF" \
        else val_enriched[features].values

    # Fill any remaining NaN in val features (lag features near dataset edges)
    for j, col in enumerate(features):
        nan_mask = np.isnan(X_v[:, j])
        if nan_mask.any():
            X_v[nan_mask, j] = np.nanmean(X_tr[:, j])

    rf = RandomForestRegressor(**RF_PARAMS)
    rf.fit(X_tr, y_train, sample_weight=w_train)

    y_pred = np.clip(rf.predict(X_v), 0, 100)

    mae  = mean_absolute_error(y_val[mask_v], y_pred[mask_v])
    rmse = np.sqrt(mean_squared_error(y_val[mask_v], y_pred[mask_v]))
    r2   = r2_score(y_val[mask_v], y_pred[mask_v])

    results[label] = {
        'mae': mae, 'rmse': rmse, 'r2': r2,
        'model': rf, 'features': features, 'y_pred': y_pred,
    }
    print(f"    MAE={mae:.3f}%  RMSE={rmse:.3f}%  R²={r2:.3f}")

# ============================================================================
# 7. PRINT COMPARISON TABLE
# ============================================================================

print("\n" + "="*80)
print("VALIDATION RESULTS — Feb-Mar 2026")
print("="*80)
print(f"\n{'Model':<16} | {'MAE':>8} | {'RMSE':>8} | {'R²':>8}")
print("-" * 48)
for model_name in ["Baseline RF", "Enriched RF"]:
    r = results[model_name]
    print(f"{model_name:<16} | {r['mae']:>7.3f}% | {r['rmse']:>7.3f}% | {r['r2']:>8.3f}")

# Delta row (positive = enriched is better / lower error)
delta_mae  = results['Baseline RF']['mae']  - results['Enriched RF']['mae']
delta_rmse = results['Baseline RF']['rmse'] - results['Enriched RF']['rmse']
delta_r2   = results['Enriched RF']['r2']   - results['Baseline RF']['r2']
print("-" * 48)
print(f"{'Delta (+ = better)':<16} | {delta_mae:>+7.3f}% | {delta_rmse:>+7.3f}% | {delta_r2:>+8.3f}")

# ============================================================================
# 8. TOP 10 FEATURE IMPORTANCES — ENRICHED MODEL
# ============================================================================

print("\n" + "-"*80)
print("TOP 10 FEATURES — Enriched RF (by MDI importance)")
print("-"*80)

fi = pd.Series(
    results['Enriched RF']['model'].feature_importances_,
    index=results['Enriched RF']['features'],
).sort_values(ascending=False)

mat_in_top10 = [f for f in fi.head(10).index if f in MAT_COLS]

print(f"\n{'Rank':<5} {'Feature':<35} {'Importance':>10}  {'Category'}")
print("-" * 65)
for rank, (feat, imp) in enumerate(fi.head(10).items(), 1):
    if feat in MAT_COLS:
        cat = "*** MATERIAL TYPE ***"
    elif feat in DISRUPT_COLS:
        cat = "Disruption"
    elif feat.startswith('punct_'):
        cat = "Lag / history"
    else:
        cat = "Calendar / infra"
    print(f"{rank:<5} {feat:<35} {imp:>10.4f}  {cat}")

if mat_in_top10:
    print(f"\n  Material type features in top 10: {mat_in_top10}")
else:
    print(f"\n  No material type features in top 10. "
          f"Highest-ranked material feature:")
    mat_fi = fi[fi.index.isin(MAT_COLS)]
    if not mat_fi.empty:
        best = mat_fi.index[0]
        rank = list(fi.index).index(best) + 1
        print(f"    #{rank}: {best} = {mat_fi.iloc[0]:.4f}")

# Also print full material feature importances for reference
print("\n  All material type feature importances:")
print(f"  {'Feature':<35} {'Importance':>10}  {'Rank'}")
for feat in MAT_COLS:
    if feat in fi.index:
        rank = list(fi.index).index(feat) + 1
        print(f"  {feat:<35} {fi[feat]:>10.4f}  #{rank} / {len(fi)}")

# ============================================================================
# 9. VISUALISATION
# ============================================================================

print("\n" + "-"*80)
print("STEP 6 — Saving plots")
print("-"*80)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Material type features — RF baseline vs enriched (val Feb-Mar 2026)',
             fontsize=12, fontweight='bold')

# --- Left: MAE/RMSE comparison bar chart ------------------------------------
ax = axes[0]
models   = ["Baseline RF", "Enriched RF"]
maes     = [results[m]['mae']  for m in models]
rmses    = [results[m]['rmse'] for m in models]
x        = np.arange(len(models))
width    = 0.35
c_mae    = ['#4878d0', '#ee854a']
c_rmse   = ['#6acc65', '#d65f5f']

bars_mae  = ax.bar(x - width/2, maes,  width, color=c_mae,  alpha=0.85, label='MAE')
bars_rmse = ax.bar(x + width/2, rmses, width, color=c_rmse, alpha=0.85, label='RMSE')

for bars, vals in [(bars_mae, maes), (bars_rmse, rmses)]:
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f'{val:.3f}%', ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel('Error (%)')
ax.set_ylim(0, max(rmses) * 1.35)
ax.set_title('MAE and RMSE comparison', fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# --- Right: top-20 feature importances enriched model -----------------------
ax = axes[1]
fi_top20 = fi.head(20)

cal_feats  = {'maand','dag_van_week','is_werkdag','is_weekend','is_feestdag',
              'is_schoolvakantie','seizoen','dag_Ma','dag_Di','dag_Wo','dag_Do',
              'dag_Vr','dag_Za','seizoen_winter','seizoen_lente','seizoen_zomer'}
lag_feats  = {'punct_lag_3','punct_lag_7','punct_lag_14','punct_lag_28','punct_lag_365',
              'punct_7d_ma','punct_14d_ma','prev_year_month_avg'}
dist_feats = set(DISRUPT_COLS)
sd_feats   = {'n_baanvakken','is_hinderlijk','is_io_busvervoer','dienstregeling'}
mat_feats  = set(MAT_COLS)

def feat_color(name):
    if name in mat_feats:  return '#9467bd'  # purple for material features
    if name in lag_feats:  return '#2ca02c'
    if name in dist_feats: return '#d62728'
    if name in sd_feats:   return '#ff7f0e'
    if name in cal_feats:  return '#1f77b4'
    return '#8c564b'

colors = [feat_color(f) for f in fi_top20.index[::-1]]
bars   = ax.barh(fi_top20.index[::-1], fi_top20.values[::-1],
                 color=colors, alpha=0.85, edgecolor='white')
for bar, val in zip(bars, fi_top20.values[::-1]):
    ax.text(val + fi_top20.values.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=7)
ax.set_title('Feature importance — Enriched RF (top 20)', fontweight='bold')
ax.set_xlabel('MDI importance')
ax.grid(True, alpha=0.3, axis='x')
ax.legend(handles=[
    mpatches.Patch(facecolor='#9467bd', alpha=0.85, label='Material type'),
    mpatches.Patch(facecolor='#2ca02c', alpha=0.85, label='Lag / history'),
    mpatches.Patch(facecolor='#d62728', alpha=0.85, label='Disruptions'),
    mpatches.Patch(facecolor='#ff7f0e', alpha=0.85, label='Maintenance / infra'),
    mpatches.Patch(facecolor='#1f77b4', alpha=0.85, label='Calendar'),
], fontsize=7, loc='lower right')

plt.tight_layout()
out_plot = PLOTS_DIR / "material_type_rf_comparison.png"
plt.savefig(out_plot, dpi=150, bbox_inches='tight')
plt.close()
print(f"OK: {out_plot.name}")

print("\n" + "="*80)
print("KLAAR")
print("="*80 + "\n")
