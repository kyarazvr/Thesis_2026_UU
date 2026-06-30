#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ridge Regression model: training + validatie + forecast
========================================================
Dezelfde opzet als xgb_model.py maar met Ridge Regression.
Features worden gestandaardiseerd via StandardScaler (fit op trainset).
Feature importance = |coef_| in geschaalde ruimte.
"""

import numpy as np
import pandas as pd
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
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
print("RIDGE REGRESSION — TRAINING + VALIDATIE")
print("="*80)

# ============================================================================
# DATA INLADEN
# ============================================================================

train_df = pd.read_csv(DATA_PROC / "xgb_training_data.csv", parse_dates=['datum'])
val_df   = pd.read_csv(DATA_PROC / "xgb_val_features.csv",  parse_dates=['datum'])

TARGET = 'punct_pct'

# ── Materiaaltype-features joinen ──────────────────────────────────────────
# Gegenereerd door material_type_features.py (dekt Jan 2024 – Dec 2026,
# inclusief historische mediaan voor de forecastperiode).
_mat_path = DATA_PROC / "material_type_features.csv"
if not _mat_path.exists():
    raise FileNotFoundError(
        f"{_mat_path.name} niet gevonden. "
        "Draai eerst scripts/material_type_features.py."
    )
_mat_df  = pd.read_csv(_mat_path, parse_dates=['datum'])
MAT_COLS = [c for c in _mat_df.columns if c.startswith('mat_') or c.startswith('rk_')]

train_df = train_df.merge(_mat_df[['datum'] + MAT_COLS], on='datum', how='left')
val_df   = val_df.merge(_mat_df[['datum'] + MAT_COLS],   on='datum', how='left')

# Resterende NaN (datums buiten het BAO-bereik) vullen met trainingsmediane
_mat_medians = {col: train_df[col].median() for col in MAT_COLS}
for col in MAT_COLS:
    train_df[col] = train_df[col].fillna(_mat_medians[col])
    val_df[col]   = val_df[col].fillna(_mat_medians[col])

# Bereken lag_3 via datum-lookup (correct bij eventuele gaten in data)
_punct_all = (pd.concat([train_df[['datum','punct_pct']], val_df[['datum','punct_pct']]])
              .dropna(subset=['punct_pct'])
              .set_index('datum')['punct_pct'])
train_df['punct_lag_3'] = train_df['datum'].apply(
    lambda d: _punct_all.get(pd.Timestamp(d) - pd.Timedelta(days=3), np.nan))
val_df['punct_lag_3'] = val_df['datum'].apply(
    lambda d: _punct_all.get(pd.Timestamp(d) - pd.Timedelta(days=3), np.nan))

LAG_FILL_COLS = ['punct_lag_3', 'punct_lag_14', 'punct_lag_28', 'punct_lag_365',
                 'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg']

TEGELCODE_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
DISRUPT_COLS = (
    ['hindermins_totaal', 'opheffingen_totaal', 'zware_vertragingen']
    + [f'n_{l.lower()}_storingen' for l in TEGELCODE_LETTERS]
)

FEATURES = [
    'maand', 'dag_van_week', 'is_werkdag', 'is_weekend', 'is_feestdag',
    'is_schoolvakantie', 'seizoen',
    'dag_Ma','dag_Di','dag_Wo','dag_Do','dag_Vr','dag_Za',
    'seizoen_winter','seizoen_lente','seizoen_zomer',
    'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer',
    'punct_lag_3', 'punct_lag_7', 'punct_lag_14', 'punct_lag_28', 'punct_lag_365',
    'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg',
    'dienstregeling',
] + DISRUPT_COLS + MAT_COLS

# Vul NaN lag-features in trainset met kolom-gemiddelde
train_fill_means = {}
for col in LAG_FILL_COLS:
    col_mean = train_df[col].mean()
    train_fill_means[col] = col_mean
    train_df[col] = train_df[col].fillna(col_mean)

for col in LAG_FILL_COLS:
    val_df[col] = val_df[col].fillna(train_fill_means.get(col, 0))

X_train = train_df[FEATURES].values
y_train = train_df[TARGET].values
w_train = train_df['sample_weight'].values
X_val   = val_df[FEATURES].values
y_val   = val_df[TARGET].values

n_2024 = (train_df['datum'].dt.year == 2024).sum()
n_2025 = (train_df['datum'].dt.year == 2025).sum()
print(f"Trainingsset:  {len(train_df)} dagen  (2024: {n_2024}×w=0.3 | 2025: {n_2025}×w=0.7)")
print(f"Validatieset:  {len(val_df)} dagen  ({val_df['datum'].min().date()} t/m {val_df['datum'].max().date()})")
print(f"Features:      {len(FEATURES)}  (incl. {len(MAT_COLS)} materiaaltype-features)")

# ============================================================================
# ROLLING WINDOW CROSS-VALIDATIE (5 folds over 2025)
# ============================================================================

print("\n" + "-"*80)
print("ROLLING WINDOW CROSS-VALIDATIE (5 folds over 2025)")
print("-"*80)

FOLD_WINDOWS = [
    ('2025-07-01', '2025-07-31'),
    ('2025-08-01', '2025-08-31'),
    ('2025-09-01', '2025-09-30'),
    ('2025-10-01', '2025-10-31'),
    ('2025-11-01', '2025-11-30'),
]

param_grid = [{'alpha': a} for a in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]]

print(f"Folds: {len(FOLD_WINDOWS)} | Grid: {len(param_grid)} alpha-waarden "
      f"| Totaal fits: {len(FOLD_WINDOWS) * len(param_grid)}")

cv_results = []

for params in param_grid:
    fold_maes = []

    for val_start, val_end in FOLD_WINDOWS:
        fold_train = train_df[train_df['datum'] < val_start].copy()
        fold_val   = train_df[
            (train_df['datum'] >= val_start) & (train_df['datum'] <= val_end)
        ].copy()

        if len(fold_train) == 0 or len(fold_val) == 0:
            continue

        for col in LAG_FILL_COLS:
            fm = fold_train[col].mean()
            fold_train[col] = fold_train[col].fillna(fm)
            fold_val[col]   = fold_val[col].fillna(fm)

        X_ft = fold_train[FEATURES].values
        y_ft = fold_train[TARGET].values
        w_ft = fold_train['sample_weight'].values
        X_fv = fold_val[FEATURES].values
        y_fv = fold_val[TARGET].values

        for j, col in enumerate(FEATURES):
            if col.startswith('punct_') or col in LAG_FILL_COLS:
                nan_mask = np.isnan(X_fv[:, j])
                if nan_mask.any():
                    X_fv[nan_mask, j] = np.nanmean(X_ft[:, j])

        fold_mask = ~np.isnan(y_fv)
        if fold_mask.sum() == 0:
            continue

        # Schaal per fold (fit op fold_train)
        scaler_fold = StandardScaler()
        X_ft_s = scaler_fold.fit_transform(X_ft)
        X_fv_s = scaler_fold.transform(X_fv)

        m = Ridge(alpha=params['alpha'])
        m.fit(X_ft_s, y_ft, sample_weight=w_ft)
        y_pred = np.clip(m.predict(X_fv_s), 0, 100)
        fold_maes.append(mean_absolute_error(y_fv[fold_mask], y_pred[fold_mask]))

    avg_mae = float(np.mean(fold_maes)) if fold_maes else float('inf')
    cv_results.append({'params': params, 'cv_mae': avg_mae, 'fold_maes': fold_maes})

cv_results.sort(key=lambda x: x['cv_mae'])

print(f"\nTop-5 alpha-waarden (gesorteerd op gem. CV-MAE):")
for rank, r in enumerate(cv_results[:5], 1):
    fold_str = '  '.join(f"F{k+1}={mae:.2f}" for k, mae in enumerate(r['fold_maes']))
    print(f"  #{rank}: alpha={r['params']['alpha']:>8} | CV-MAE={r['cv_mae']:.3f}%  [{fold_str}]")

best_params = cv_results[0]['params']
print(f"\nBeste params: alpha={best_params['alpha']}")

# ============================================================================
# FINALE TRAINING OP VOLLEDIGE TRAINSET
# ============================================================================

print(f"\nHertrainen op volledige trainset ({len(train_df)} dagen)...")

# Schaal features op volledige trainset
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)

model = Ridge(alpha=best_params['alpha'])
model.fit(X_train_s, y_train, sample_weight=w_train)

# ============================================================================
# EVALUATIE OP VALIDATIESET (feb-mrt 2026)
# ============================================================================

print("\n" + "-"*80)
print("EVALUATIE VALIDATIESET (feb-mrt 2026)")
print("-"*80)

X_val_filled = X_val.copy()
for j, col in enumerate(FEATURES):
    if col.startswith('punct_') or col in LAG_FILL_COLS:
        col_nan = np.isnan(X_val_filled[:, j])
        if col_nan.any():
            X_val_filled[col_nan, j] = np.nanmean(X_train[:, j])

X_val_s = scaler.transform(X_val_filled)

_val_jm    = pd.to_datetime(val_df['datum']).dt.month.isin([2, 3]).values
mask_v     = ~np.isnan(y_val) & _val_jm
y_val_pred = np.clip(model.predict(X_val_s), 0, 100)

val_mae  = mean_absolute_error(y_val[mask_v], y_val_pred[mask_v])
val_rmse = np.sqrt(mean_squared_error(y_val[mask_v], y_val_pred[mask_v]))
val_r2   = r2_score(y_val[mask_v], y_val_pred[mask_v])

print(f"  MAE  : {val_mae:.3f}%")
print(f"  RMSE : {val_rmse:.3f}%")
print(f"  R²   : {val_r2:.3f}")

# Feature importance = |coef_| in geschaalde ruimte (vergelijkbaar over features)
fi = pd.Series(np.abs(model.coef_), index=FEATURES).sort_values(ascending=False)
print(f"\nTop-10 features (|coef_| na standaardisatie):")
print(fi.head(10).to_string())

# ============================================================================
# OPSLAAN
# ============================================================================

model_bundle = {
    'model':              model,
    'scaler':             scaler,
    'features':           FEATURES,
    'params':             best_params,
    'cv_mae':             cv_results[0]['cv_mae'],
    'val_mae':            val_mae,
    'val_rmse':           val_rmse,
    'val_r2':             val_r2,
    'feature_importance': fi.to_dict(),
}
pickle.dump(model_bundle, open(MODELS_DIR / "ridge_model.pkl", "wb"))
print(f"\nOK: ridge_model.pkl opgeslagen")

val_pred_df = pd.DataFrame({
    'datum':        val_df['datum'].values,
    'punct_actual': y_val,
    'punct_pred':   y_val_pred,
})
val_pred_df.to_csv(DATA_PROC / "ridge_validation_predictions.csv", index=False)
print(f"OK: ridge_validation_predictions.csv  ({len(val_pred_df)} dagen)")

# ============================================================================
# TESTSET AANMAKEN (mei-dec 2026)
# ============================================================================

print("\n" + "-"*80)
print("TESTSET AANMAKEN (mei-dec 2026)")
print("-"*80)

FORECAST_START = pd.Timestamp('2026-05-01')
FORECAST_END   = pd.Timestamp('2026-12-31')

cal_raw = pd.read_csv(
    DATA_RAW / "Datums_en_Bijzondere_Dagen.csv",
    usecols=['DATUM', 'WERKDAG_IND', 'FEESTDAG_IND', 'WEEKEND_IND', 'MAAND_NR'],
    low_memory=False
)
cal_raw['datum'] = pd.to_datetime(cal_raw['DATUM']).dt.normalize()
cal_raw = cal_raw[cal_raw['datum'].between(FORECAST_START, FORECAST_END)].copy()

cal_raw['is_werkdag']   = (cal_raw['WERKDAG_IND'] == 'J').astype(int)
cal_raw['is_weekend']   = (cal_raw['WEEKEND_IND'] == 'J').astype(int)
cal_raw['is_feestdag']  = (cal_raw['FEESTDAG_IND'] == 'J').astype(int)
cal_raw['maand']        = cal_raw['MAAND_NR'].astype(int)
cal_raw['dag_van_week'] = cal_raw['datum'].dt.dayofweek
cal_raw['seizoen']      = cal_raw['maand'].map(
    lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3
)

for i, naam in enumerate(['Ma','Di','Wo','Do','Vr','Za']):
    cal_raw[f'dag_{naam}'] = (cal_raw['dag_van_week'] == i).astype(int)
cal_raw['seizoen_winter'] = (cal_raw['seizoen'] == 0).astype(int)
cal_raw['seizoen_lente']  = (cal_raw['seizoen'] == 1).astype(int)
cal_raw['seizoen_zomer']  = (cal_raw['seizoen'] == 2).astype(int)

school_2026 = [
    ('2026-04-27', '2026-05-08'),
    ('2026-07-06', '2026-08-28'),
    ('2026-10-19', '2026-10-23'),
    ('2026-12-21', '2026-12-31'),
]
cal_raw['is_schoolvakantie'] = 0
for s, e in school_2026:
    cal_raw.loc[cal_raw['datum'].between(s, e), 'is_schoolvakantie'] = 1

cal_raw['dienstregeling'] = 1

test_df = cal_raw[['datum','maand','dag_van_week','is_werkdag','is_weekend','is_feestdag',
                   'is_schoolvakantie','seizoen',
                   'dag_Ma','dag_Di','dag_Wo','dag_Do','dag_Vr','dag_Za',
                   'seizoen_winter','seizoen_lente','seizoen_zomer',
                   'dienstregeling']].copy().reset_index(drop=True)

# Materiaaltype-features voor de forecastperiode (al gevuld met historische
# mediaan per maand×weekdag door material_type_features.py)
test_df = test_df.merge(_mat_df[['datum'] + MAT_COLS], on='datum', how='left')
for col in MAT_COLS:
    test_df[col] = test_df[col].fillna(_mat_medians[col])

for col in ['n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer']:
    med_map = (
        train_df.assign(mnd=train_df['datum'].dt.month, wd=train_df['datum'].dt.dayofweek)
        .groupby(['mnd','wd'])[col].median()
    )
    fallback = train_df[col].median()
    test_df[col] = test_df.apply(
        lambda r: med_map.get((r['maand'], r['dag_van_week']), fallback), axis=1
    )

_train_disrupt = train_df[['datum'] + DISRUPT_COLS].copy()
_train_disrupt['month_day'] = list(zip(_train_disrupt['datum'].dt.month, _train_disrupt['datum'].dt.day))

def lookup_disrupt(datum, col):
    window = {
        ((datum + pd.Timedelta(days=o)).month, (datum + pd.Timedelta(days=o)).day)
        for o in [-14, -7, 7, 14]
    }
    sub = _train_disrupt[_train_disrupt['month_day'].isin(window)]
    return float(sub[col].median()) if not sub.empty else float(train_df[col].mean())

for col in DISRUPT_COLS:
    test_df[col] = test_df['datum'].apply(lambda d: lookup_disrupt(d, col))

prev_monthly_2025 = (
    train_df[train_df['datum'].dt.year == 2025]
    .groupby(train_df['datum'].dt.month)['punct_pct'].median()
)
test_df['prev_year_month_avg'] = test_df['maand'].map(prev_monthly_2025)

print(f"OK: testset aangemaakt ({len(test_df)} dagen, "
      f"{test_df['datum'].min().date()} t/m {test_df['datum'].max().date()})")

# ============================================================================
# RECURSIEVE FORECAST MEI-DEC 2026
# ============================================================================

print("\n" + "-"*80)
print("RECURSIEVE FORECAST MEI-DEC 2026")
print("-"*80)

known_punct = {}
for _, r in train_df[['datum','punct_pct']].dropna().iterrows():
    known_punct[r['datum']] = r['punct_pct']
for _, r in val_df[['datum','punct_pct']].dropna().iterrows():
    known_punct[pd.Timestamp(r['datum'])] = r['punct_pct']

train_mean = float(np.mean(y_train))
LAG_COLS = ['punct_lag_3','punct_lag_7','punct_lag_14','punct_lag_28','punct_lag_365',
            'punct_7d_ma','punct_14d_ma','prev_year_month_avg']

forecast_results = []

for _, row in test_df.iterrows():
    d = row['datum']

    lag3   = known_punct.get(d - pd.Timedelta(days=3),   np.nan)
    lag7   = known_punct.get(d - pd.Timedelta(days=7),   np.nan)
    lag14  = known_punct.get(d - pd.Timedelta(days=14),  np.nan)
    lag28  = known_punct.get(d - pd.Timedelta(days=28),  np.nan)
    lag365 = known_punct.get(d - pd.Timedelta(days=365), np.nan)

    window7  = [known_punct.get(d - pd.Timedelta(days=i), np.nan) for i in range(1, 8)]
    window14 = [known_punct.get(d - pd.Timedelta(days=i), np.nan) for i in range(1, 15)]
    ma7  = float(np.nanmean(window7))  if any(not np.isnan(v) for v in window7)  else train_mean
    ma14 = float(np.nanmean(window14)) if any(not np.isnan(v) for v in window14) else train_mean

    lag3   = lag3   if not np.isnan(lag3)   else train_mean
    lag7   = lag7   if not np.isnan(lag7)   else train_mean
    lag14  = lag14  if not np.isnan(lag14)  else train_mean
    lag28  = lag28  if not np.isnan(lag28)  else train_mean
    lag365 = lag365 if not np.isnan(lag365) else train_mean
    prev_month = row['prev_year_month_avg'] if not np.isnan(row['prev_year_month_avg']) else train_mean

    feat_dict = {col: row[col] for col in FEATURES if col not in LAG_COLS}
    feat_dict.update({
        'punct_lag_3':         lag3,
        'punct_lag_7':         lag7,
        'punct_lag_14':        lag14,
        'punct_lag_28':        lag28,
        'punct_lag_365':       lag365,
        'punct_7d_ma':         ma7,
        'punct_14d_ma':        ma14,
        'prev_year_month_avg': prev_month,
    })

    X_row = np.array([feat_dict[col] for col in FEATURES]).reshape(1, -1)
    X_row_s = scaler.transform(X_row)
    y_hat = float(np.clip(model.predict(X_row_s)[0], 0, 100))

    forecast_results.append({'datum': d, 'punct_pred': y_hat, 'maand': d.month, 'jaar': d.year})
    known_punct[d] = y_hat

forecast_df = pd.DataFrame(forecast_results)
forecast_df['datum'] = pd.to_datetime(forecast_df['datum'])

monthly = (
    forecast_df.groupby(['jaar','maand'])['punct_pred']
    .agg(['mean','std','min','max','count']).reset_index()
)
monthly.columns = ['jaar','maand','gem_punct','std_punct','min_punct','max_punct','n_dagen']
maand_namen = {5:'May',6:'Jun',7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
monthly['maand_naam'] = monthly['maand'].map(maand_namen)

print("\nVOORSPELLING PER MAAND (Mei-Dec 2026):")
print("=" * 55)
for _, r in monthly.iterrows():
    print(f"  {r['maand_naam']:>3} 2026: {r['gem_punct']:5.2f}% "
          f"(±{r['std_punct']:.2f}, min={r['min_punct']:.1f}, max={r['max_punct']:.1f})")

forecast_df.to_csv(DATA_PROC / "ridge_predictions_2026.csv", index=False)
monthly.to_csv(DATA_PROC / "ridge_monthly_summary_2026.csv", index=False)
print(f"\nOK: ridge_predictions_2026.csv  ({len(forecast_df)} dagen)")
print(f"OK: ridge_monthly_summary_2026.csv")

# ============================================================================
# EVALUATIE OP TESTSET (APR-MEI 2026)
# ============================================================================

print("\n" + "-"*80)
print("EVALUATIE TESTSET (APR-MEI 2026)")
print("-"*80)

# ── April 2026 (uit val_df, model niet op getraind) ──────────────────────────
apr_mask     = pd.to_datetime(val_df['datum']).dt.month == 4
apr_actual   = y_val[apr_mask]
apr_pred_arr = y_val_pred[apr_mask]
apr_valid    = ~np.isnan(apr_actual)
n_apr        = int(apr_valid.sum())
test_mae_apr = None
apr_ci_lo    = apr_ci_hi = None

if n_apr > 0:
    test_mae_apr  = mean_absolute_error(apr_actual[apr_valid], apr_pred_arr[apr_valid])
    test_rmse_apr = np.sqrt(mean_squared_error(apr_actual[apr_valid], apr_pred_arr[apr_valid]))
    test_r2_apr   = r2_score(apr_actual[apr_valid], apr_pred_arr[apr_valid])
    rng_apr  = np.random.default_rng(42)
    boot_apr = [
        mean_absolute_error(
            apr_actual[apr_valid][idx := rng_apr.integers(0, n_apr, n_apr)],
            apr_pred_arr[apr_valid][idx],
        )
        for _ in range(1000)
    ]
    apr_ci_lo, apr_ci_hi = np.percentile(boot_apr, [2.5, 97.5])
    print(f"\n  April 2026 ({n_apr} dagen):")
    print(f"  Gem. werkelijk : {apr_actual[apr_valid].mean():.2f}%  |  gem. voorspeld: {apr_pred_arr[apr_valid].mean():.2f}%")
    print(f"  MAE  : {test_mae_apr:.3f}%  (95%-CI: {apr_ci_lo:.3f}%–{apr_ci_hi:.3f}%)")
    print(f"  RMSE : {test_rmse_apr:.3f}%")
    print(f"  R²   : {test_r2_apr:.3f}")

# ── Mei 2026 (BAO actuals) ────────────────────────────────────────────────────
KPI_COLS = ['VERKEERSDATUM', 'ISHRNCONCESSIEKPI', 'OPERATIEFASE',
            'BEWEGINGSACTIVITEITSOORTCODE', 'VERSCHILTIJD']

mei_bao_path  = DATA_RAW / "BAO_Mat_Gepland_Uitgevoerd_Mei2026.csv"
mei_actual_df = None
mei_forecast  = pd.DataFrame()
test_mae_mei  = None
ci_lo = ci_hi = None

if mei_bao_path.exists():
    chunks = []
    for chunk in pd.read_csv(mei_bao_path, usecols=KPI_COLS, low_memory=False, chunksize=500_000):
        chunk.columns = [c.rstrip(';').strip() for c in chunk.columns]
        chunk['VERSCHILTIJD'] = pd.to_numeric(chunk['VERSCHILTIJD'], errors='coerce')
        mask = (
            (chunk['ISHRNCONCESSIEKPI'] == 1) &
            (chunk['OPERATIEFASE'] == 'OPLAN') &
            (chunk['BEWEGINGSACTIVITEITSOORTCODE'].isin(['A', 'K_A']))
        )
        kpi = chunk.loc[mask, ['VERKEERSDATUM', 'VERSCHILTIJD']].copy()
        if not kpi.empty:
            kpi['on_time'] = (kpi['VERSCHILTIJD'] < 180).astype(int)
            kpi['datum']   = pd.to_datetime(kpi['VERKEERSDATUM']).dt.normalize()
            chunks.append(kpi[['datum', 'on_time']])

    if chunks:
        mei_actual_df = (
            pd.concat(chunks, ignore_index=True)
            .groupby('datum')['on_time'].mean()
            .reset_index()
            .rename(columns={'on_time': 'punct_actual'})
        )
        mei_actual_df['punct_actual'] *= 100
        mei_actual_df['datum'] = pd.to_datetime(mei_actual_df['datum'])

        mei_forecast = forecast_df[forecast_df['maand'] == 5].merge(mei_actual_df, on='datum', how='inner')
        if not mei_forecast.empty:
            n_mei         = len(mei_forecast)
            test_mae_mei  = mean_absolute_error(mei_forecast['punct_actual'], mei_forecast['punct_pred'])
            test_rmse_mei = np.sqrt(mean_squared_error(mei_forecast['punct_actual'], mei_forecast['punct_pred']))
            test_r2_mei   = r2_score(mei_forecast['punct_actual'], mei_forecast['punct_pred'])
            rng = np.random.default_rng(42)
            boot_maes = [
                mean_absolute_error(
                    mei_forecast['punct_actual'].iloc[idx := rng.integers(0, n_mei, n_mei)].values,
                    mei_forecast['punct_pred'].iloc[idx].values,
                )
                for _ in range(1000)
            ]
            ci_lo, ci_hi = np.percentile(boot_maes, [2.5, 97.5])
            print(f"\n  Mei 2026 — recursieve forecast ({n_mei} dagen):")
            print(f"  Gem. werkelijk : {mei_actual_df['punct_actual'].mean():.2f}%  |  gem. voorspeld: {mei_forecast['punct_pred'].mean():.2f}%")
            print(f"  MAE  : {test_mae_mei:.3f}%  (95%-CI: {ci_lo:.3f}%–{ci_hi:.3f}%)")
            print(f"  RMSE : {test_rmse_mei:.3f}%")
            print(f"  R²   : {test_r2_mei:.3f}")

            # Gecorrigeerde forecast: werkelijke lags i.p.v. voorspeld
            known_corr = {}
            for _, _r in train_df[['datum','punct_pct']].dropna().iterrows():
                known_corr[_r['datum']] = _r['punct_pct']
            for _, _r in val_df[['datum','punct_pct']].dropna().iterrows():
                known_corr[pd.Timestamp(_r['datum'])] = _r['punct_pct']
            for _, _r in mei_actual_df.iterrows():
                known_corr[_r['datum']] = _r['punct_actual']

            _mei_rows  = test_df[test_df['datum'].isin(mei_forecast['datum'])].copy()
            _corr_pred = []
            for _, _row in _mei_rows.iterrows():
                _d      = _row['datum']
                _lag3   = known_corr.get(_d - pd.Timedelta(days=3),   np.nan)
                _lag7   = known_corr.get(_d - pd.Timedelta(days=7),   np.nan)
                _lag14  = known_corr.get(_d - pd.Timedelta(days=14),  np.nan)
                _lag28  = known_corr.get(_d - pd.Timedelta(days=28),  np.nan)
                _lag365 = known_corr.get(_d - pd.Timedelta(days=365), np.nan)
                _w7     = [known_corr.get(_d - pd.Timedelta(days=i), np.nan) for i in range(1, 8)]
                _w14    = [known_corr.get(_d - pd.Timedelta(days=i), np.nan) for i in range(1, 15)]
                _ma7    = float(np.nanmean(_w7))  if any(not np.isnan(v) for v in _w7)  else train_mean
                _ma14   = float(np.nanmean(_w14)) if any(not np.isnan(v) for v in _w14) else train_mean
                _lag3   = _lag3   if not np.isnan(_lag3)   else train_mean
                _lag7   = _lag7   if not np.isnan(_lag7)   else train_mean
                _lag14  = _lag14  if not np.isnan(_lag14)  else train_mean
                _lag28  = _lag28  if not np.isnan(_lag28)  else train_mean
                _lag365 = _lag365 if not np.isnan(_lag365) else train_mean
                _pm     = _row['prev_year_month_avg'] if not np.isnan(_row['prev_year_month_avg']) else train_mean
                _fd     = {col: _row[col] for col in FEATURES if col not in LAG_COLS}
                _fd.update({'punct_lag_3': _lag3, 'punct_lag_7': _lag7, 'punct_lag_14': _lag14,
                            'punct_lag_28': _lag28, 'punct_lag_365': _lag365,
                            'punct_7d_ma': _ma7, 'punct_14d_ma': _ma14, 'prev_year_month_avg': _pm})
                _X   = np.array([_fd[col] for col in FEATURES]).reshape(1, -1)
                _X_s = scaler.transform(_X)
                _corr_pred.append(float(np.clip(model.predict(_X_s)[0], 0, 100)))

            _corr_pred = np.array(_corr_pred)
            _corr_act  = mei_forecast['punct_actual'].values
            _corr_mae  = mean_absolute_error(_corr_act, _corr_pred)
            _corr_rmse = np.sqrt(mean_squared_error(_corr_act, _corr_pred))
            _corr_r2   = r2_score(_corr_act, _corr_pred)
            print(f"\n  Mei 2026 — gecorrigeerde forecast (werkelijke lags):")
            print(f"  Gem. voorspeld: {_corr_pred.mean():.2f}%")
            print(f"  MAE  : {_corr_mae:.3f}%")
            print(f"  RMSE : {_corr_rmse:.3f}%")
            print(f"  R²   : {_corr_r2:.3f}")
else:
    print(f"  SKIP mei: {mei_bao_path.name} niet gevonden")

# ── Gecombineerd Apr+Mei ──────────────────────────────────────────────────────
if n_apr > 0:
    test_act = apr_actual[apr_valid].copy()
    test_prd = apr_pred_arr[apr_valid].copy()
    if not mei_forecast.empty:
        test_act = np.concatenate([test_act, mei_forecast['punct_actual'].values])
        test_prd = np.concatenate([test_prd, mei_forecast['punct_pred'].values])
    n_test    = len(test_act)
    test_mae  = mean_absolute_error(test_act, test_prd)
    test_rmse = np.sqrt(mean_squared_error(test_act, test_prd))
    test_r2   = r2_score(test_act, test_prd)
    label_t   = "Apr+Mei" if not mei_forecast.empty else "Apr"
    print(f"\n  Gecombineerd ({label_t} 2026, {n_test} dagen):")
    print(f"  MAE  : {test_mae:.3f}%")
    print(f"  RMSE : {test_rmse:.3f}%")
    print(f"  R²   : {test_r2:.3f}")

# ============================================================================
# VISUALISATIES
# ============================================================================

print("\n" + "-"*80)
print("VISUALISATIES")
print("-"*80)

val_dates = val_df['datum'].values[_val_jm]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Ridge Regression — Validation Feb-Mar 2026', fontsize=13, fontweight='bold')

# Tijdreeks: actual vs predicted
ax = axes[0, 0]
ax.plot(val_dates, y_val[_val_jm], 'o-', label='Actual', linewidth=1.5, markersize=3, color='tab:blue')
ax.plot(val_dates, y_val_pred[_val_jm], '--', label='Predicted', linewidth=1.5, color='tab:purple')
ax.set_title('Time Series — Validation Set', fontweight='bold')
ax.set_ylabel('Punctuality %')
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.tick_params(axis='x', rotation=30)

# MAE per maand
ax = axes[0, 1]
val_plot_df = pd.DataFrame({
    'datum':     pd.to_datetime(val_df['datum'].values),
    'actual':    y_val,
    'predicted': y_val_pred,
})
val_plot_df = val_plot_df[mask_v].copy()
val_plot_df['abs_error'] = (val_plot_df['actual'] - val_plot_df['predicted']).abs()
monthly_mae = val_plot_df.groupby(val_plot_df['datum'].dt.month)['abs_error'].mean()
maand_namen_val = {2: 'Feb', 3: 'Mar'}
x_pos = np.arange(len(monthly_mae))
bars = ax.bar(x_pos, monthly_mae.values, color='tab:purple', alpha=0.8)
ax.axhline(val_mae, color='black', lw=1.5, ls='--', label=f'Mean MAE={val_mae:.2f}%')
ax.set_xticks(x_pos)
ax.set_xticklabels([maand_namen_val.get(m, str(m)) for m in monthly_mae.index])
ax.set_title('MAE per Month (Validation)', fontweight='bold')
ax.set_ylabel('MAE (%)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, monthly_mae.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.05, f'{val:.2f}%',
            ha='center', va='bottom', fontsize=9)

# Residuelen
ax = axes[1, 0]
resid = y_val[mask_v] - y_val_pred[mask_v]
ax.bar(range(len(resid)), resid, color=np.where(resid >= 0, 'tab:green', 'tab:red'), alpha=0.7)
ax.axhline(0, color='black', lw=1)
ax.set_title('Residuals (actual − predicted)', fontweight='bold')
ax.set_xlabel('Day index (Feb-Mar 2026)')
ax.set_ylabel('Error (%)')
ax.grid(True, alpha=0.3, axis='y')

# Feature importance top 15 (|coef_| na standaardisatie)
ax = axes[1, 1]
fi_top = fi.drop(index=['mat_share_overig', 'mat_share_ms75', 'rk_share_st', 'rk_share_overig'], errors='ignore').head(15)

cal_feats  = {'maand','dag_van_week','is_werkdag','is_weekend','is_feestdag',
              'is_schoolvakantie','seizoen','dag_Ma','dag_Di','dag_Wo','dag_Do',
              'dag_Vr','dag_Za','seizoen_winter','seizoen_lente','seizoen_zomer'}
lag_feats  = {'punct_lag_3','punct_lag_7','punct_lag_14','punct_lag_28',
              'punct_7d_ma','punct_14d_ma','prev_year_month_avg'}
dist_feats = set(DISRUPT_COLS)
sd_feats   = {'n_baanvakken','is_hinderlijk','is_io_busvervoer','dienstregeling'}

mat_feats  = set(MAT_COLS)

def feat_color(name):
    if name in mat_feats:  return '#9467bd'
    if name in lag_feats:  return '#2ca02c'
    if name in dist_feats: return '#d62728'
    if name in sd_feats:   return '#ff7f0e'
    if name in cal_feats:  return '#1f77b4'
    return '#8c564b'

colors = [feat_color(f) for f in fi_top.index[::-1]]
bars = ax.barh(fi_top.index[::-1], fi_top.values[::-1], color=colors, alpha=0.85)
for bar, val in zip(bars, fi_top.values[::-1]):
    ax.text(val + fi_top.values.max() * 0.01, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', fontsize=7)
ax.set_title('Feature Importance (top 15, |coef_|)', fontweight='bold')
ax.set_xlabel('|Coefficient| (standardised)')
ax.grid(True, alpha=0.3, axis='x')
ax.legend(handles=[
    Patch(facecolor='#9467bd', alpha=0.85, label='Material type'),
    Patch(facecolor='#2ca02c', alpha=0.85, label='Lag / history'),
    Patch(facecolor='#d62728', alpha=0.85, label='Disruptions'),
    Patch(facecolor='#ff7f0e', alpha=0.85, label='Maintenance weeks'),
    Patch(facecolor='#1f77b4', alpha=0.85, label='Calendar'),
], fontsize=7, loc='lower right')

plt.tight_layout()
plt.savefig(PLOTS_DIR / "ridge_validation_performance.png", dpi=150, bbox_inches='tight')
print(f"OK: ridge_validation_performance.png")
plt.close()

# --- Plot 2: Forecast mei-dec 2026 -------------------------------------------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))
fig.suptitle('Ridge Regression Forecast — May-Dec 2026', fontsize=13, fontweight='bold')

ax = axes[0]
hist_val = val_df[['datum','punct_pct']].dropna()
hist_val['datum'] = pd.to_datetime(hist_val['datum'])
ax.plot(hist_val['datum'], hist_val['punct_pct'], '-', color='tab:blue', lw=1.5, label='Actual (Jan-Apr 2026)')
ax.plot(forecast_df['datum'], forecast_df['punct_pred'], '-', color='tab:purple', lw=1.5, label='Forecast (May-Dec 2026)')
if mei_actual_df is not None:
    ax.plot(mei_actual_df['datum'], mei_actual_df['punct_actual'], 'o-',
            color='tab:green', lw=1.5, markersize=3, label='Actual May 2026')
ax.axvline(FORECAST_START, color='gray', lw=1.5, ls='--', label='Forecast start')
mae_lines = []
if test_mae_apr is not None:
    mae_lines.append(f'MAE Apr 2026: {test_mae_apr:.2f}%  (95%-CI: {apr_ci_lo:.2f}%–{apr_ci_hi:.2f}%)')
if test_mae_mei is not None:
    mae_lines.append(f'MAE May 2026: {test_mae_mei:.2f}%  (95%-CI: {ci_lo:.2f}%–{ci_hi:.2f}%)')
if mae_lines:
    ax.text(0.02, 0.05, '\n'.join(mae_lines),
            transform=ax.transAxes, fontsize=9, color='tab:green',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='tab:green', alpha=0.8))
ax.set_title('Daily punctuality — historical + forecast', fontweight='bold')
ax.set_ylabel('Punctuality %')
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.tick_params(axis='x', rotation=30)
ax.set_ylim([70, 100])

ax = axes[1]
x = np.arange(len(monthly))
bars = ax.bar(x, monthly['gem_punct'], color='tab:purple', alpha=0.8, label='Mean forecast')
ax.errorbar(x, monthly['gem_punct'], yerr=monthly['std_punct'],
            fmt='none', ecolor='black', capsize=4, linewidth=1.5)
if mei_actual_df is not None:
    mei_pos = monthly['maand'].tolist().index(5)
    mei_gem = mei_actual_df['punct_actual'].mean()
    ax.scatter([mei_pos], [mei_gem], color='tab:green', zorder=5, s=80, marker='D',
               label=f'Actual May ({mei_gem:.1f}%)')
    if test_mae_mei is not None:
        ax.text(mei_pos, mei_gem - 1.2, f'MAE={test_mae_mei:.2f}%',
                ha='center', va='top', fontsize=8, color='tab:green')
ax.set_xticks(x)
ax.set_xticklabels(monthly['maand_naam'])
ax.set_title('Average monthly punctuality forecast (May-Dec 2026)', fontweight='bold')
ax.set_ylabel('Punctuality %')
ax.set_ylim([70, 100])
ax.grid(True, alpha=0.3, axis='y')
ax.legend()
for bar, val in zip(bars, monthly['gem_punct']):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "ridge_forecast_may_dec_2026.png", dpi=150, bbox_inches='tight')
print(f"OK: ridge_forecast_may_dec_2026.png")
plt.close()

print("\n" + "="*80)
print("KLAAR")
print("="*80 + "\n")
