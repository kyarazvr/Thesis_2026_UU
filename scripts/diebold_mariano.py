#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diebold-Mariano toets — vergelijking voorspelnauwkeurigheid
=============================================================
Toetst of het verschil in MAE tussen twee modellen statistisch significant is.

  H0 : beide modellen zijn even nauwkeurig (gem. foutverschil = 0)
  H1 : één model is significant nauwkeuriger

Vergelijkingen:
  - Ridge Regression vs Random Forest
  - Ridge Regression vs XGBoost
  - Random Forest    vs XGBoost

Validatieset: feb-mrt 2026
"""

import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from itertools import combinations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

warnings.filterwarnings('ignore')

ROOT      = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
DATA_RAW  = ROOT / "data" / "raw"
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "="*80)
print("DIEBOLD-MARIANO TOETS — VALIDATIESET FEB-MRT 2026")
print("="*80)

# ============================================================================
# DIEBOLD-MARIANO FUNCTIE
# ============================================================================

def diebold_mariano(e1, e2, h=1):
    """
    Diebold-Mariano toets met Harvey-Leybourne-Newbold (1997) kleine-steekproef
    correctie.

    Parameters
    ----------
    e1, e2 : array-like
        Voorspelfouten van model 1 en 2  (werkelijk − voorspeld).
        Alleen paren waar beide niet-NaN zijn worden gebruikt.
    h : int
        Forecast horizon (1 = één stap vooruit).

    Returns
    -------
    dm_stat  : DM-statistiek (gecorrigeerd)
    p_value  : tweezijdige p-waarde (t-verdeling, df=T-1)
    d_bar    : gemiddeld foutverschil  (>0 → model 1 slechter)
    n        : aantal bruikbare observaties
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    valid = ~np.isnan(e1) & ~np.isnan(e2)
    e1, e2 = e1[valid], e2[valid]
    n = len(e1)

    # Verliesverschil: MAE loss
    d = np.abs(e1) - np.abs(e2)
    d_bar = d.mean()

    # Long-run variantie (Newey-West, h-1 lags)
    gamma = np.var(d, ddof=1)
    for tau in range(1, h):
        cov = np.mean((d[tau:] - d_bar) * (d[:-tau] - d_bar))
        gamma += 2 * (1 - tau / h) * cov

    # Basisstatistiek
    dm_raw = d_bar / np.sqrt(gamma / n)

    # HLN kleine-steekproef correctie → t(n-1) verdeling
    correction = np.sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    dm_stat    = correction * dm_raw
    p_value    = 2 * stats.t.sf(abs(dm_stat), df=n-1)

    return dm_stat, p_value, d_bar, n

# ============================================================================
# VALIDATIESET OPBOUWEN (FEB-MRT 2026)
# ============================================================================

val_df = pd.read_csv(DATA_PROC / "xgb_val_features.csv", parse_dates=['datum'])

TARGET = 'punct_pct'

rf_val_df    = pd.read_csv(DATA_PROC / "rf_validation_predictions.csv",       parse_dates=['datum'])
xgb_val_df   = pd.read_csv(DATA_PROC / "xgb_nowx_validation_predictions.csv", parse_dates=['datum'])
ridge_val_df = pd.read_csv(DATA_PROC / "ridge_validation_predictions.csv",    parse_dates=['datum'])

# Alleen feb-mrt 2026 (de validatieset)
test_df = val_df[val_df['datum'].dt.month.isin([2, 3])].copy().reset_index(drop=True)
test_df = test_df.merge(rf_val_df[['datum','punct_pred']].rename(
    columns={'punct_pred':'rf_pred'}), on='datum', how='left')
test_df = test_df.merge(xgb_val_df[['datum','punct_pred']].rename(
    columns={'punct_pred':'xgb_pred'}), on='datum', how='left')
test_df = test_df.merge(ridge_val_df[['datum','punct_pred']].rename(
    columns={'punct_pred':'ridge_pred'}), on='datum', how='left')
test_df['actual'] = test_df[TARGET]
test_df = test_df[['datum', 'actual', 'ridge_pred', 'rf_pred', 'xgb_pred']].sort_values('datum').reset_index(drop=True)

print(f"\nValidatieset: {len(test_df)} dagen  "
      f"({test_df['datum'].min().date()} – {test_df['datum'].max().date()})")

# Voorspelfouten: werkelijk − voorspeld
test_df['e_ridge'] = test_df['actual'] - test_df['ridge_pred']
test_df['e_rf']    = test_df['actual'] - test_df['rf_pred']
test_df['e_xgb']   = test_df['actual'] - test_df['xgb_pred']

# ============================================================================
# DM TOETSEN UITVOEREN
# ============================================================================

MODELS = {
    'Ridge Regression': 'e_ridge',
    'Random Forest':    'e_rf',
    'XGBoost':          'e_xgb',
}

pairs = list(combinations(MODELS.keys(), 2))

print("\n" + "-"*80)
print("DIEBOLD-MARIANO RESULTATEN")
print(f"{'Model 1':<20} {'Model 2':<20} {'DM-stat':>8} {'p-waarde':>10} {'Sig.':>6} {'Conclusie'}")
print("-"*80)

dm_results = {}
for m1, m2 in pairs:
    e1 = test_df[MODELS[m1]].values
    e2 = test_df[MODELS[m2]].values
    dm, pval, d_bar, n = diebold_mariano(e1, e2)

    sig = ('***' if pval < 0.01 else
           '**'  if pval < 0.05 else
           '*'   if pval < 0.10 else 'n.s.')

    if pval < 0.10:
        winner = m2 if d_bar > 0 else m1
        concl  = f"{winner} significantly better"
    else:
        concl = "no significant difference"

    dm_results[(m1, m2)] = {'dm': dm, 'pval': pval, 'd_bar': d_bar,
                             'sig': sig, 'conclusie': concl, 'n': n}
    print(f"{m1:<20} {m2:<20} {dm:>8.3f} {pval:>10.4f} {sig:>6}  {concl}")

print("\nSignificantieniveaus: *** p<0.01  ** p<0.05  * p<0.10  n.s. niet significant")
print(f"Steekproefgrootte: n={n} dagen — bij kleine n heeft de toets weinig power")

# ============================================================================
# VISUALISATIE
# ============================================================================

MODEL_COLORS = {
    'Ridge Regression': '#9467bd',
    'Random Forest':    '#2ca02c',
    'XGBoost':          '#d62728',
}
SIG_COLORS = {
    '***': '#1a6e1a',
    '**':  '#2ca02c',
    '*':   '#90c090',
    'n.s.': '#cccccc',
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Diebold-Mariano test — validation set Feb-Mar 2026', fontsize=13, fontweight='bold')

# ── Links: dagelijkse absolute fouten per model ───────────────────────────────
ax = axes[0]
dates = test_df['datum'].values
for name, col in [('Ridge Regression', 'e_ridge'), ('Random Forest', 'e_rf'), ('XGBoost', 'e_xgb')]:
    abs_err = test_df[col].abs()
    ax.plot(dates, abs_err, '-o', color=MODEL_COLORS[name], lw=1.4,
            ms=3, alpha=0.85, label=name)

ax.axvline(pd.Timestamp('2026-03-01'), color='gray', lw=1.2, ls='--', alpha=0.6)
ax.text(pd.Timestamp('2026-02-02'), ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 5,
        'feb', fontsize=8, color='gray')
ax.text(pd.Timestamp('2026-03-02'), ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 5,
        'mar', fontsize=8, color='gray')
ax.set_ylabel('Absolute error (%)')
ax.set_title('Daily absolute error per model', fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%d %b'))
ax.tick_params(axis='x', rotation=30)

# ── Rechts: DM-resultaten als annotatietabel ──────────────────────────────────
ax = axes[1]
ax.axis('off')

col_labels = ['Model 1', 'Model 2', 'DM-stat', 'p-value', 'Sig.', 'Conclusion']
rows = []
cell_colors = []
for (m1, m2), r in dm_results.items():
    rows.append([m1, m2, f"{r['dm']:.3f}", f"{r['pval']:.4f}", r['sig'], r['conclusie']])
    bg = SIG_COLORS[r['sig']]
    cell_colors.append(['#f5f5f5', '#f5f5f5', '#f5f5f5', '#f5f5f5', bg, '#f5f5f5'])

tbl = ax.table(
    cellText=rows,
    colLabels=col_labels,
    cellColours=cell_colors,
    cellLoc='center',
    loc='center',
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 2.2)

for (row, col), cell in tbl.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2c2c2c')
        cell.set_text_props(color='white', fontweight='bold')
    cell.set_edgecolor('#dddddd')

# Legenda significantie
legend_patches = [
    mpatches.Patch(color=SIG_COLORS['***'],  label='*** p < 0.01'),
    mpatches.Patch(color=SIG_COLORS['**'],   label='**  p < 0.05'),
    mpatches.Patch(color=SIG_COLORS['*'],    label='*   p < 0.10'),
    mpatches.Patch(color=SIG_COLORS['n.s.'], label='n.s. not sign.'),
]
ax.legend(handles=legend_patches, loc='lower center', fontsize=8,
          ncol=2, framealpha=0.9, bbox_to_anchor=(0.5, -0.05))
ax.set_title('DM test results (validation set)', fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "diebold_mariano.png", dpi=150, bbox_inches='tight')
print(f"\nOK: plots/diebold_mariano.png")
plt.close()

print("\n" + "="*80)
print("KLAAR")
print("="*80 + "\n")
