#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAP-analyse — Random Forest & XGBoost
========================================
Berekent SHAP-waarden voor beide modellen op de validatieset (jan-apr 2026)
en maakt drie plots:
  1. shap_rf_beeswarm.png       — beeswarm RF (richting + grootte per feature)
  2. shap_xgb_beeswarm.png      — beeswarm XGBoost
  3. shap_importance_compare.png — vergelijking gem. |SHAP| RF vs XGBoost
"""

import numpy as np
import pandas as pd
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap

warnings.filterwarnings('ignore')

ROOT       = Path(__file__).resolve().parents[1]
DATA_PROC  = ROOT / "data" / "processed"
MODELS_DIR = DATA_PROC / "models"
PLOTS_DIR  = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "="*80)
print("SHAP-ANALYSE — RF & XGBOOST")
print("="*80)

# ============================================================================
# DATA EN MODELLEN INLADEN
# ============================================================================

train_df = pd.read_csv(DATA_PROC / "xgb_training_data.csv", parse_dates=['datum'])
val_df   = pd.read_csv(DATA_PROC / "xgb_val_features.csv",  parse_dates=['datum'])

rf_bundle  = pickle.load(open(MODELS_DIR / "rf_model.pkl",       "rb"))
xgb_bundle = pickle.load(open(MODELS_DIR / "xgb_nowx_model.pkl", "rb"))

rf_model    = rf_bundle['model']
xgb_model   = xgb_bundle['model']
FEATURES    = rf_bundle['features']   # beide modellen gebruiken dezelfde features

MAT_COLS = [c for c in FEATURES if c.startswith('mat_') or c.startswith('rk_')]

# Materiaaltype-features joinen (gegenereerd door material_type_features.py)
if MAT_COLS:
    _mat_path = DATA_PROC / "material_type_features.csv"
    if not _mat_path.exists():
        raise FileNotFoundError(
            f"{_mat_path.name} niet gevonden. Draai eerst scripts/material_type_features.py."
        )
    _mat_df  = pd.read_csv(_mat_path, parse_dates=['datum'])
    train_df = train_df.merge(_mat_df[['datum'] + MAT_COLS], on='datum', how='left')
    val_df   = val_df.merge(_mat_df[['datum'] + MAT_COLS],   on='datum', how='left')
    _mat_medians = {col: train_df[col].median() for col in MAT_COLS}
    for col in MAT_COLS:
        train_df[col] = train_df[col].fillna(_mat_medians[col])
        val_df[col]   = val_df[col].fillna(_mat_medians[col])

LAG_FILL_COLS = ['punct_lag_14', 'punct_lag_28', 'punct_lag_365',
                 'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg']

# NaN-opvulling identiek aan model-scripts
train_fill_means = {col: train_df[col].mean() for col in LAG_FILL_COLS}
for col in LAG_FILL_COLS:
    val_df[col] = val_df[col].fillna(train_fill_means.get(col, 0))

# Feature matrix (DataFrame behouden voor feature-namen in plots)
X_val = val_df[FEATURES].copy()
for col in FEATURES:
    if col.startswith('punct_') or col in LAG_FILL_COLS:
        X_val[col] = X_val[col].fillna(X_val[col].mean())

print(f"Validatieset: {len(X_val)} dagen  ({val_df['datum'].min().date()} – {val_df['datum'].max().date()})")
print(f"Features:     {len(FEATURES)}")

# ============================================================================
# LEESBARE FEATURE-NAMEN
# ============================================================================

FEATURE_LABELS = {
    'punct_lag_7':          'Lag 7 days',
    'punct_lag_14':         'Lag 14 days',
    'punct_lag_28':         'Lag 28 days',
    'punct_lag_365':        'Lag 365 days',
    'punct_7d_ma':          'MA 7 days',
    'punct_14d_ma':         'MA 14 days',
    'prev_year_month_avg':  'Prev. year monthly avg.',
    'maand':                'Month',
    'dag_van_week':         'Day of week',
    'is_werkdag':           'Workday',
    'is_weekend':           'Weekend',
    'is_feestdag':          'Public holiday',
    'is_schoolvakantie':    'School holiday',
    'seizoen':              'Season',
    'seizoen_winter':       'Season: winter',
    'seizoen_lente':        'Season: spring',
    'seizoen_zomer':        'Season: summer',
    'dag_Ma':               'Monday',
    'dag_Di':               'Tuesday',
    'dag_Wo':               'Wednesday',
    'dag_Do':               'Thursday',
    'dag_Vr':               'Friday',
    'dag_Za':               'Saturday',
    'hindermins_totaal':    'Hindrance mins total',
    'opheffingen_totaal':   'Cancellations total',
    'zware_vertragingen':   'Severe delays',
    'n_baanvakken':         'Track sections',
    'is_hinderlijk':        'Is obstructive',
    'is_io_busvervoer':     'IO bus transport',
    'dienstregeling':       'Maintenance weeks',
    **{f'n_{l}_storingen': f'Disruption type {l.upper()}' for l in 'abcdefghij'},
    # Materiaaltype-features
    **{f'mat_share_{t}': f'Stock: {t.upper() if t != "overig" else "other"}'
       for t in ['virm', 'slt', 'sng', 'icm', 'flirt', 'ddz', 'icng', 'neo', 'ms75', 'overig']},
    'rk_share_spr':    'Service: Sprinter',
    'rk_share_ic':     'Service: IC',
    'rk_share_st':     'Service: ST',
    'rk_share_hsn':    'Service: HST',
    'rk_share_overig': 'Service: other',
}

X_val_labeled = X_val.rename(columns=FEATURE_LABELS)

# Kolommen uitsluiten van plots (niet van het model)
PLOT_EXCLUDE  = {'Stock: other', 'Stock: MS75', 'Service: ST', 'Service: other'}
_plot_cols    = [c for c in X_val_labeled.columns if c not in PLOT_EXCLUDE]
_plot_idx     = [i for i, c in enumerate(X_val_labeled.columns) if c not in PLOT_EXCLUDE]
X_val_plot    = X_val_labeled[_plot_cols]

# ============================================================================
# SHAP WAARDEN BEREKENEN
# ============================================================================

print("\nSHAP berekenen voor Random Forest...")
rf_explainer   = shap.TreeExplainer(rf_model)
rf_shap        = rf_explainer.shap_values(X_val)

print("SHAP berekenen voor XGBoost...")
xgb_explainer  = shap.TreeExplainer(xgb_model)
xgb_shap       = xgb_explainer.shap_values(X_val)

# Gefilterde SHAP arrays voor plots
rf_shap_plot  = rf_shap[:, _plot_idx]
xgb_shap_plot = xgb_shap[:, _plot_idx]

# Labeled arrays voor plots
rf_shap_df  = pd.DataFrame(rf_shap,  columns=X_val_labeled.columns)
xgb_shap_df = pd.DataFrame(xgb_shap, columns=X_val_labeled.columns)

print("Klaar.")

# ============================================================================
# PLOT 1: BEESWARM RANDOM FOREST
# ============================================================================

print("\nPlot 1: SHAP beeswarm Random Forest...")

plt.figure(figsize=(10, 8))
shap.summary_plot(
    rf_shap_plot,
    X_val_plot,
    max_display=15,
    show=False,
    plot_size=None,
)
plt.title('Random Forest — SHAP beeswarm (top 15 features)', fontsize=12, fontweight='bold', pad=12)
plt.xlabel('SHAP value (impact on prediction)')
plt.tight_layout()
plt.savefig(PLOTS_DIR / "shap_rf_beeswarm.png", dpi=150, bbox_inches='tight')
plt.close()
print("OK: plots/shap_rf_beeswarm.png")

# ============================================================================
# PLOT 2: BEESWARM XGBOOST
# ============================================================================

print("Plot 2: SHAP beeswarm XGBoost...")

plt.figure(figsize=(10, 8))
shap.summary_plot(
    xgb_shap_plot,
    X_val_plot,
    max_display=15,
    show=False,
    plot_size=None,
)
plt.title('XGBoost — SHAP beeswarm (top 15 features)', fontsize=12, fontweight='bold', pad=12)
plt.xlabel('SHAP value (impact on prediction)')
plt.tight_layout()
plt.savefig(PLOTS_DIR / "shap_xgb_beeswarm.png", dpi=150, bbox_inches='tight')
plt.close()
print("OK: plots/shap_xgb_beeswarm.png")

# ============================================================================
# PLOT 3: VERGELIJKING GEM. |SHAP| — RF VS XGBOOST
# ============================================================================

print("Plot 3: SHAP importance vergelijking...")

# Gem. |SHAP| per feature voor beide modellen (excl. uitgesloten features)
rf_importance  = pd.Series(np.abs(rf_shap_plot).mean(axis=0),  index=X_val_plot.columns)
xgb_importance = pd.Series(np.abs(xgb_shap_plot).mean(axis=0), index=X_val_plot.columns)

# Top 15 features op basis van het maximum van de twee modellen
top_features = (rf_importance + xgb_importance).nlargest(15).index[::-1]

# Kleur per feature-categorie
LAG_F  = {'Lag 7 days','Lag 14 days','Lag 28 days','Lag 365 days',
           'MA 7 days','MA 14 days','Prev. year monthly avg.'}
DIST_F = {'Hindrance mins total','Cancellations total','Severe delays',
          *[f'Disruption type {l.upper()}' for l in 'abcdefghij']}
SD_F   = {'Track sections','Is obstructive','IO bus transport','Maintenance weeks'}
MAT_F  = {FEATURE_LABELS.get(c, c) for c in MAT_COLS}

def feat_color(name):
    if name in LAG_F:  return '#2ca02c'
    if name in DIST_F: return '#d62728'
    if name in SD_F:   return '#ff7f0e'
    if name in MAT_F:  return '#9467bd'
    return '#1f77b4'

colors = [feat_color(f) for f in top_features]

fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
fig.suptitle('Mean |SHAP| value per feature — RF vs XGBoost (top 15)',
             fontsize=13, fontweight='bold')

xmax = max(rf_importance[top_features].max(), xgb_importance[top_features].max()) * 1.2

for ax, (model_name, importance) in zip(axes, [
    ('Random Forest', rf_importance),
    ('XGBoost',       xgb_importance),
]):
    vals = importance[top_features]
    bars = ax.barh(top_features, vals, color=colors, alpha=0.85, edgecolor='white')
    for bar, val in zip(bars, vals):
        ax.text(val + xmax * 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.3f}', va='center', fontsize=8)
    ax.set_xlim(0, xmax)
    ax.set_title(model_name, fontweight='bold', fontsize=11)
    ax.set_xlabel('Mean |SHAP| value (%)')
    ax.grid(True, alpha=0.3, axis='x')

legend_patches = [
    mpatches.Patch(facecolor='#2ca02c', alpha=0.85, label='Lag / historical'),
    mpatches.Patch(facecolor='#d62728', alpha=0.85, label='Disruptions'),
    mpatches.Patch(facecolor='#ff7f0e', alpha=0.85, label='Infra / Maintenance weeks'),
    mpatches.Patch(facecolor='#9467bd', alpha=0.85, label='Material type'),
    mpatches.Patch(facecolor='#1f77b4', alpha=0.85, label='Calendar'),
]
axes[1].legend(handles=legend_patches, fontsize=9, loc='lower right')

plt.tight_layout()
plt.savefig(PLOTS_DIR / "shap_importance_compare.png", dpi=150, bbox_inches='tight')
plt.close()
print("OK: plots/shap_importance_compare.png")

# ============================================================================
# SAMENVATTING IN TERMINAL
# ============================================================================

print("\n" + "-"*80)
print("TOP 10 FEATURES — GEM. |SHAP|")
print(f"{'Feature':<28} {'RF':>8} {'XGBoost':>10}")
print("-"*48)
top10 = (rf_importance + xgb_importance).nlargest(10).index
for feat in top10:
    print(f"  {feat:<26} {rf_importance[feat]:>8.3f} {xgb_importance[feat]:>10.3f}")

print("\n" + "="*80)
print("KLAAR")
print("="*80 + "\n")
