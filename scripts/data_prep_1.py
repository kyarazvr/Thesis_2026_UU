#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XGBoost Punctuality Forecast Pipeline: Mei-Dec 2026
=====================================================
Time-series forecasting van dagelijkse treinpunctualiteit met:
  - Target: % ritten op tijd (VERSCHILTIJD < 180 sec, NS KPI-definitie)
  - Features: kalender (ex-ante) + SD weken (gepland onderhoud) + lag-variabelen
  - Train: heel 2025 | Validatie: jan-apr 2026 | Forecast: mei-dec 2026
  - Model: XGBoost Regressor met tijdsreeks-bewuste hyperparameter-selectie

Output:
  - data/processed/punctuality_daily.csv       (historische target)
  - data/processed/xgb_predictions_2026.csv    (dagelijkse + maandelijkse voorspellingen)
  - plots/xgb_validation_performance.png       (val-set evaluatie)
  - plots/xgb_forecast_may_dec_2026.png        (forecast visualisatie)
  - data/processed/models/xgb_model.pkl        (opgeslagen model)
"""

import pandas as pd
import numpy as np
import warnings
from pathlib import Path


warnings.filterwarnings('ignore')

ROOT          = Path(__file__).resolve().parents[1]
DATA_RAW      = ROOT / "data" / "raw"
DATA_PROC     = ROOT / "data" / "processed"
MODELS_DIR    = DATA_PROC / "models"
PLOTS_DIR     = ROOT / "plots"

for d in [DATA_PROC, MODELS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print("\n" + "="*80)
print("XGB PUNCTUALITY FORECAST — MEI-DEC 2026")
print("="*80)

# ============================================================================
# DEEL 1: TARGET ENGINEERING — Dagelijkse punctualiteit uit BAO bestanden
# ============================================================================
# Definitie: een rit is 'op tijd' als VERSCHILTIJD < 180 seconden (<3 min) — NS KPI
# Scope: ISHRNCONCESSIEKPI==1, OPERATIEFASE=='OPLAN', aankomsten (A of K_A)
# Aggregatie: dagelijks % op tijd over alle relevante meetmomenten

print("\n" + "-"*80)
print("DEEL 1: TARGET ENGINEERING (BAO -> dagelijkse punctualiteit)")
print("-"*80)

BAO_2024_FILES = {
    'Q1': DATA_RAW / "BAO_Mat_Gepland_Uitgevoerd_Q12024.csv",
    'Q2': DATA_RAW / "BAO_Mat_Gepland_Uitgevoerd_Q22024.csv",
    'Q3': DATA_RAW / "BAO_Mat_Gepland_Uitgevoerd_Q32024.csv",
    'Q4': DATA_RAW / "BAO_Mat_Gepland_Uitgevoerd_Q42024.csv",
}

BAO_2025_FILES = {
    month: DATA_RAW / f"BAO_Mat_Gepland_Uitgevoerd_{month}2025.csv"
    for month in ['Jan','Feb','Mrt','Apr','Mei','Jun','Jul','Aug','Sep','Okt','Nov','Dec']
}

BAO_2026_FILES = {
    'Jan': DATA_RAW / "BAO_MAT_UITV_EN_PLAN_Jan_2026.csv",
    'Feb': DATA_RAW / "BAO_MAT_UIT_EN_PLAN_Feb_2026.csv",
    'Mrt': DATA_RAW / "BAO_MAT_UITV_EN_PLAN_Mrt_2026.csv",
    'Apr': DATA_RAW / "BAO_MAT_UITV_EN_PLAN_Apr_2026.csv",
}

KPI_COLS = ['VERKEERSDATUM', 'ISHRNCONCESSIEKPI', 'OPERATIEFASE',
            'BEWEGINGSACTIVITEITSOORTCODE', 'VERSCHILTIJD']


def load_bao_kpi(filepath: Path) -> pd.DataFrame:
    """Laad BAO-bestand, filter op KPI-scope en bereken dagelijkse punctualiteit.
    Leest in chunks zodat grote bestanden (>1 GB) ook werken."""
    chunks = []
    for chunk in pd.read_csv(filepath, usecols=KPI_COLS, low_memory=False,
                             chunksize=500_000):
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
            kpi['datum']   = pd.to_datetime(kpi['VERKEERSDATUM']).dt.date
            chunks.append(kpi[['datum', 'on_time']])

    if not chunks:
        return pd.DataFrame(columns=['datum', 'punct_pct'])

    combined = pd.concat(chunks, ignore_index=True)
    daily = combined.groupby('datum')['on_time'].mean().reset_index()
    daily.columns = ['datum', 'punct_pct']
    daily['punct_pct'] *= 100
    return daily


print("Laad BAO 2024 (kwartaalbestanden)...")
frames = []
for quarter, fp in BAO_2024_FILES.items():
    if fp.exists():
        frames.append(load_bao_kpi(fp))
        print(f"  OK: {quarter}2024")
    else:
        print(f"  SKIP: {fp.name} niet gevonden")

print("Laad BAO 2025...")
for month, fp in BAO_2025_FILES.items():
    if fp.exists():
        frames.append(load_bao_kpi(fp))
        print(f"  OK: {month}2025")
    else:
        print(f"  SKIP: {fp.name} niet gevonden")

print("Laad BAO Jan-Apr 2026...")
for month, fp in BAO_2026_FILES.items():
    if fp.exists():
        frames.append(load_bao_kpi(fp))
        print(f"  OK: {month}2026")
    else:
        print(f"  SKIP: {fp.name} niet gevonden")

punct_raw = pd.concat(frames, ignore_index=True)
punct_raw = (
    punct_raw
    .groupby('datum')['punct_pct'].mean()
    .reset_index()
    .sort_values('datum')
    .reset_index(drop=True)
)
punct_raw['datum'] = pd.to_datetime(punct_raw['datum'])

punct_raw.to_csv(DATA_PROC / "punctuality_daily.csv", index=False)
print(f"\nOK: {len(punct_raw)} dagen | gem. {punct_raw['punct_pct'].mean():.1f}% op tijd")
print(f"    Periode: {punct_raw['datum'].min().date()} t/m {punct_raw['datum'].max().date()}")

# ============================================================================
# DEEL 2A: KALENDER-FEATURES (ex-ante — volledig bekend vóór de voorspeldatum)
# ============================================================================

print("\n" + "-"*80)
print("DEEL 2A: KALENDER-FEATURES")
print("-"*80)

cal = pd.read_csv(
    DATA_RAW / "Datums_en_Bijzondere_Dagen.csv",
    usecols=['DATUM', 'WERKDAG_IND', 'FEESTDAG_IND', 'WEEKEND_IND',
             'DAG_NAAM', 'MAAND_NR', 'ISO_WEEK_NR', 'JAAR_NR',
             'FEESTDAG_NAAM', 'PERIODE_AANGEPAST_OMSCHRIJVING'],
    low_memory=False
)
cal['datum'] = pd.to_datetime(cal['DATUM']).dt.normalize()

cal['is_werkdag']  = (cal['WERKDAG_IND'] == 'J').astype(int)
cal['is_weekend']  = (cal['WEEKEND_IND'] == 'J').astype(int)
cal['is_feestdag'] = (cal['FEESTDAG_IND'] == 'J').astype(int)
cal['maand']       = cal['MAAND_NR'].astype(int)
cal['week']        = cal['ISO_WEEK_NR'].astype(int)
cal['jaar']        = cal['JAAR_NR'].astype(int)

# Dag van de week (0=ma, 6=zo)
cal['dag_van_week'] = pd.to_datetime(cal['datum']).dt.dayofweek

# Seizoen (numeriek: 0=winter, 1=lente, 2=zomer, 3=herfst)
def seizoen(m):
    if m in [12, 1, 2]:  return 0   # winter
    if m in [3, 4, 5]:   return 1   # lente
    if m in [6, 7, 8]:   return 2   # zomer
    return 3                         # herfst

cal['seizoen'] = cal['maand'].apply(seizoen)

# One-hot dag van de week (drop Zondag als referentie)
dag_dummies = pd.get_dummies(cal['dag_van_week'], prefix='dag').astype(int)
# Rename numeriek naar namen
dag_namen = {0:'Ma', 1:'Di', 2:'Wo', 3:'Do', 4:'Vr', 5:'Za', 6:'Zo'}
dag_dummies.columns = [f"dag_{dag_namen.get(int(c.split('_')[1]), c.split('_')[1])}"
                       for c in dag_dummies.columns]

# One-hot seizoen
seizoen_dummies = pd.get_dummies(cal['seizoen'], prefix='seizoen').astype(int)
seizoen_dummies.columns = ['seizoen_winter', 'seizoen_lente', 'seizoen_zomer', 'seizoen_herfst']

cal = pd.concat([cal, dag_dummies, seizoen_dummies], axis=1)

# Schoolvakantie Noord-Holland (NL gemiddelde benadering)
# 2024
school_2024 = [
    ('2024-01-15', '2024-01-26'),
    ('2024-03-25', '2024-04-05'),
    ('2024-05-09', '2024-05-10'),
    ('2024-07-06', '2024-08-19'),
    ('2024-10-19', '2024-10-27'),
    ('2024-12-21', '2024-12-31'),
]
# 2025
school_2025 = [
    ('2025-01-13', '2025-01-24'),
    ('2025-04-14', '2025-04-28'),
    ('2025-07-07', '2025-08-29'),
    ('2025-10-27', '2025-10-31'),
    ('2025-12-22', '2025-12-31'),
]
# 2026
school_2026 = [
    ('2026-01-01', '2026-01-02'),
    ('2026-02-16', '2026-02-27'),
    ('2026-04-27', '2026-05-08'),
    ('2026-07-06', '2026-08-28'),
    ('2026-10-19', '2026-10-23'),
    ('2026-12-21', '2026-12-31'),
]

cal['is_schoolvakantie'] = 0
for start, end in school_2024 + school_2025 + school_2026:
    mask = (cal['datum'] >= start) & (cal['datum'] <= end)
    cal.loc[mask, 'is_schoolvakantie'] = 1

# Selecteer alleen benodigde kolommen
KALENDER_COLS = (
    ['datum', 'is_werkdag', 'is_weekend', 'is_feestdag', 'is_schoolvakantie',
     'maand', 'dag_van_week', 'seizoen']
    + list(dag_dummies.columns)
    + list(seizoen_dummies.columns)
)
cal = cal[KALENDER_COLS].copy()

print(f"OK: kalenderfeatures opgebouwd ({len(cal)} dagen)")

# ============================================================================
# DEEL 2B: SD WEKEN FEATURES (gepland onderhoud — volledig ex-ante)
# ============================================================================

print("\n" + "-"*80)
print("DEEL 2B: SD WEKEN FEATURES (gepland onderhoud)")
print("-"*80)


def parse_sd_weken(filepath: Path, jaar: int) -> pd.DataFrame:
    """
    Lees SD weken Excel (sheet '2025' of '2026') en produceer een rij per dag.

    Sheetstructuur:
      Rij 0 (header=1 → kolomnamen): sub-labels incl. 'Uitzonderlijk Hinderrijke IO'
      Rij 1 (data rij 0):            col-namen: wk / N / M / Z / dag / datum / baanvak ...
      Rij 2+ (data rij 1+):          dagelijkse data

    Features per dag:
      is_sd_dag        — is er die dag actief gepland onderhoud op >= 1 baanvak?
      n_baanvakken     — hoeveel baanvakken zijn die dag buiten dienst?
      is_hinderlijk    — staat de dag als 'Uitzonderlijk Hinderrijke IO' gemarkeerd?
      is_io_busvervoer — IO waarbij busvervoer is ingezet (grotere impact reizigers)?
    """
    sheet = str(jaar)
    sd = pd.read_excel(filepath, sheet_name=sheet, header=1)

    # Eerste data-rij bevat de interne kolomnamen (wk/N/M/Z/dag/datum/baanvak...)
    # → overslaan; echte data begint op rij 1
    sd = sd.iloc[1:].reset_index(drop=True)

    # Datum kolom zit in de 6e kolom (index 5 = 'Unnamed: 5')
    datum_col = sd.columns[5]
    sd['datum'] = pd.to_datetime(sd[datum_col], errors='coerce')
    sd = sd.dropna(subset=['datum'])

    # Filter op het gewenste jaar
    sd = sd[sd['datum'].dt.year == jaar].copy()

    # Baanvak-kolommen: alle kolommen vanaf index 6 zijn maintenance-inhoud
    baanvak_cols = list(sd.columns[6:])

    # Telling actieve baanvakken per dag (niet-NaN cellen)
    sd['n_baanvakken'] = sd[baanvak_cols].notna().sum(axis=1)
    sd['is_sd_dag']    = (sd['n_baanvakken'] > 0).astype(int)

    # Uitzonderlijk Hinderrijke IO (kolom is direct benoemd dankzij header=1)
    hinderlijk_col = 'Uitzonderlijk Hinderrijke IO'
    sd['is_hinderlijk'] = (
        sd[hinderlijk_col].notna().astype(int)
        if hinderlijk_col in sd.columns else 0
    )

    # IO met busvervoer (kolom heet 'IO met busvervoer' in 2026, 'weekend IO met busvervoer' in 2025)
    bus_col = next((c for c in sd.columns if 'IO met busvervoer' in str(c)), None)
    sd['is_io_busvervoer'] = sd[bus_col].notna().astype(int) if bus_col else 0

    return sd[['datum', 'is_sd_dag', 'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer']]


sd2024 = parse_sd_weken(DATA_RAW / "SD Weken 2024.xlsx", 2024)
sd2025 = parse_sd_weken(DATA_RAW / "SD weken  2025.xlsx", 2025)
sd2026 = parse_sd_weken(DATA_RAW / "SD weken  2026.xlsx", 2026)

sd_all = pd.concat([sd2024, sd2025, sd2026], ignore_index=True)

print(f"OK: SD-features: 2024 ({len(sd2024)} d) + 2025 ({len(sd2025)} d) + 2026 ({len(sd2026)} d)")
print(f"    2025 dagen met onderhoud : {sd2025['is_sd_dag'].sum()}")
print(f"    2026 dagen met onderhoud : {sd2026['is_sd_dag'].sum()}")
print(f"    2026 hinderlijke dagen   : {sd2026['is_hinderlijk'].sum()}")
print(f"    2026 IO met busvervoer   : {sd2026['is_io_busvervoer'].sum()}")

SD_COLS = ['datum', 'is_sd_dag', 'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer']

# ============================================================================
# DEEL 2C: VERSTORINGSFEATURES (alleen voor trainings- en validatieperiode)
# ============================================================================
# Verstoringen zijn NIET ex-ante voor de voorspelperiode mei-dec 2026.
# We gebruiken ze wel als feature voor train/val. Voor de testset: zet op 0
# (= gemiddelde dag zonder verstoringen). Dit is een conservatieve aanname.

print("\n" + "-"*80)
print("DEEL 2C: VERSTORINGSFEATURES (train/val only)")
print("-"*80)

VERS_COLS = ['DATUMTIJDAANVANG', 'KLANTHINDERINMINUTEN', 'AANTALOPHEFFINGEN',
             'TEGELCODE', 'AANTALVERTRAGINGSSPRONGEN_5_TOT_10',
             'AANTALVERTRAGINGSSPRONGEN_10_TOT_20', 'AANTALVERTRAGINGSSPRONGEN_20_MEER']

vers_frames = [pd.read_csv(DATA_RAW / "Verstoringen_Agg_2025_2026.csv",
                           usecols=VERS_COLS, low_memory=False)]
if (DATA_RAW / "Verstoringen_Agg_2024.csv").exists():
    vers_frames.append(pd.read_csv(DATA_RAW / "Verstoringen_Agg_2024.csv",
                                   usecols=VERS_COLS, low_memory=False))
vers = pd.concat(vers_frames, ignore_index=True)
vers['datum'] = pd.to_datetime(vers['DATUMTIJDAANVANG']).dt.normalize()
TEGELCODE_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
for _letter in TEGELCODE_LETTERS:
    vers[f'is_{_letter.lower()}'] = vers['TEGELCODE'].fillna('').str.startswith(_letter).astype(int)

# Zware vertragingen (>= 5 min vertragingssprong)
vers['zware_vertragingen'] = (
    vers['AANTALVERTRAGINGSSPRONGEN_5_TOT_10'].fillna(0) +
    vers['AANTALVERTRAGINGSSPRONGEN_10_TOT_20'].fillna(0) +
    vers['AANTALVERTRAGINGSSPRONGEN_20_MEER'].fillna(0)
)

_agg_spec = {
    'hindermins_totaal':  ('KLANTHINDERINMINUTEN', 'sum'),
    'opheffingen_totaal': ('AANTALOPHEFFINGEN', 'sum'),
    'zware_vertragingen': ('zware_vertragingen', 'sum'),
}
for _letter in TEGELCODE_LETTERS:
    _agg_spec[f'n_{_letter.lower()}_storingen'] = (f'is_{_letter.lower()}', 'sum')

vers_daily = vers.groupby('datum').agg(**_agg_spec).reset_index()

print(f"OK: verstoringen geaggregeerd ({len(vers_daily)} dagen met >= 1 storing)")

# ============================================================================
# DEEL 2D: WEERDATA (KNMI, station 260 De Bilt)
# ============================================================================
# Weer kan de punctualiteit beinvloeden: vorst (wissel- en bovenleidingstoringen),
# neerslag (langere remweg, bladval-gerelateerde gladheid in het najaar) en
# storm (snelheidsbeperkingen, omgevallen bomen op het spoor). Bron: KNMI
# daggegevens De Bilt (station 260), representatief voor het landelijke net.
#
# Train/val (t/m apr 2026): werkelijke KNMI-waarnemingen.
# Forecast (mei-dec 2026): weer is niet ex-ante bekend -> klimatologische
# proxy op basis van het historische gemiddelde rond dezelfde kalenderdag
# (zie lookup_weather in deel 4) -- analoog aan de verstoringsproxy.

print("\n" + "-"*80)
print("DEEL 2D: WEERDATA (KNMI, De Bilt)")
print("-"*80)

weer_daily = pd.read_csv(DATA_RAW / "KNMI_weer_De_Bilt_2024_2026.csv")
weer_daily['datum'] = pd.to_datetime(weer_daily['datum'])

# Afgeleide weer-indicatoren
weer_daily['is_vorst']    = (weer_daily['temp_min'] < 0).astype(int)
weer_daily['is_neerslag'] = (weer_daily['neerslag_mm'] > 0).astype(int)
weer_daily['is_storm']    = (weer_daily['windstoot_max'] >= 20).astype(int)  # windstoot >= 20 m/s ~ Beaufort 8+

WEATHER_COLS = [
    'temp_gem', 'temp_min', 'temp_max', 'neerslag_mm',
    'windsnelheid_gem', 'windstoot_max',
    'is_vorst', 'is_neerslag', 'is_storm',
]

print(f"OK: weerdata geladen ({len(weer_daily)} dagen, "
      f"{weer_daily['datum'].min().date()} t/m {weer_daily['datum'].max().date()})")
print(f"    Vorstdagen: {weer_daily['is_vorst'].sum()} | "
      f"Neerslagdagen: {weer_daily['is_neerslag'].sum()} | "
      f"Stormdagen: {weer_daily['is_storm'].sum()}")

# ============================================================================
# DEEL 3: COMBINEER DATASET + LAG FEATURES
# ============================================================================

print("\n" + "-"*80)
print("DEEL 3: DATASET SAMENSTELLEN + LAG FEATURES")
print("-"*80)

# Basis: alle kalenderdagen waarvoor we iets kunnen voorspellen (2024 erbij voor training)
all_dates = pd.date_range('2024-01-01', '2026-12-31', freq='D')
base = pd.DataFrame({'datum': all_dates})

# Merge alle feature-sets
df = (
    base
    .merge(cal[KALENDER_COLS], on='datum', how='left')
    .merge(sd_all[SD_COLS], on='datum', how='left')
    .merge(vers_daily, on='datum', how='left')
    .merge(weer_daily[['datum'] + WEATHER_COLS], on='datum', how='left')
    .merge(punct_raw[['datum', 'punct_pct']], on='datum', how='left')
)

# SD en verstoring NaN → 0 (geen actieve projecten/storingen die dag)
_disrupt_fill = (
    ['is_sd_dag', 'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer',
     'hindermins_totaal', 'opheffingen_totaal', 'zware_vertragingen']
    + [f'n_{l.lower()}_storingen' for l in TEGELCODE_LETTERS]
)
for col in _disrupt_fill:
    df[col] = df[col].fillna(0)

# ---- LAG FEATURES -----------------------------------------------------------
# t-7, t-14: vorige punctualiteitswaarden (zullen NaN zijn voor de testset!)
# t-365:     zelfde dag vorig jaar (altijd beschikbaar voor mei-dec 2026)
# 7d-gemiddelde: rolling mean op de historische data

df = df.sort_values('datum').reset_index(drop=True)

df['punct_lag_3']   = df['punct_pct'].shift(3)
df['punct_lag_7']   = df['punct_pct'].shift(7)
df['punct_lag_14']  = df['punct_pct'].shift(14)
df['punct_lag_28']  = df['punct_pct'].shift(28)
df['punct_lag_365'] = df['punct_pct'].shift(365)
df['punct_7d_ma']   = df['punct_pct'].shift(1).rolling(7, min_periods=3).mean()
df['punct_14d_ma']  = df['punct_pct'].shift(1).rolling(14, min_periods=7).mean()

# Maand-mediaan vorig jaar: mediaan is robuust tegen eenmalige uitbijters (bijv. stakingen).
# Gebruik per jaar de mediaan van het voorgaande jaar zodat 2024-rijen ook een valide waarde krijgen.
def monthly_median(year):
    return (
        df[df['datum'].dt.year == year]
        .assign(month=lambda x: x['datum'].dt.month)
        .groupby('month')['punct_pct']
        .median()
    )

prev_monthly_2024 = monthly_median(2024)  # → gebruikt voor 2025-rijen
prev_monthly_2025 = monthly_median(2025)  # → gebruikt voor 2026-rijen (forecast)

def map_prev_year_avg(row):
    m = row['datum'].month
    y = row['datum'].year
    if y == 2025: return prev_monthly_2024.get(m, np.nan)
    if y >= 2026: return prev_monthly_2025.get(m, np.nan)
    return np.nan  # 2024: geen 2023-data beschikbaar → wordt gevuld met col-mean

df['prev_year_month_avg'] = df.apply(map_prev_year_avg, axis=1)

# Dienstregeling-indicator: 0 = 2024 (andere DR), 1 = 2025/2026 (huidige DR)
# Bij forecast altijd 1 (zelfde DR als 2025)
df['dienstregeling'] = (df['datum'].dt.year >= 2025).astype(int)

print(f"OK: dataset gebouwd ({len(df)} dagen)")
print(f"    Kolonnen: {list(df.columns)}")

# ============================================================================
# DEEL 4: TRAIN / VALIDATIE / TEST SPLIT
# ============================================================================

print("\n" + "-"*80)
print("DEEL 4: TRAIN-VAL-TEST SPLIT")
print("-"*80)

# Verstoringsfeatures zijn NIET beschikbaar voor de toekomst (mei-dec 2026).
# Zet ze op 0 in de testset (conservative baseline).
DISRUPT_COLS = (
    ['hindermins_totaal', 'opheffingen_totaal', 'zware_vertragingen']
    + [f'n_{letter.lower()}_storingen' for letter in TEGELCODE_LETTERS]
)

FEATURES = [
    # Kalender (altijd ex-ante)
    'maand', 'dag_van_week', 'is_werkdag', 'is_weekend', 'is_feestdag',
    'is_schoolvakantie', 'seizoen',
    # One-hot dag / seizoen
    'dag_Ma','dag_Di','dag_Wo','dag_Do','dag_Vr','dag_Za',
    'seizoen_winter','seizoen_lente','seizoen_zomer',  # herfst is referentie
    # SD weken dag-niveau (ex-ante: gepland onderhoud is van tevoren bekend)
    # is_sd_dag weggelaten: altijd 1 door permanente achtergrondinfrastructuur
    'n_baanvakken', 'is_hinderlijk', 'is_io_busvervoer',
    # Lag features (ex-ante)
    'punct_lag_3', 'punct_lag_7', 'punct_lag_14', 'punct_lag_28', 'punct_lag_365',
    'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg',
    # Dienstregeling (0=2024, 1=2025/2026)
    'dienstregeling',
    # Verstoringen (alleen voor train/val; voor test: historisch gem. per maand x weekdag)
] + DISRUPT_COLS + WEATHER_COLS

TARGET = 'punct_pct'

train_mask = df['datum'].dt.year.isin([2024, 2025])
val_mask   = (df['datum'] >= '2026-01-15') & (df['datum'] <= '2026-04-30')
test_mask  = (df['datum'] >= '2026-05-01') & (df['datum'] <= '2026-12-31')

# Train: vereist target beschikbaar + minimaal lag_7 ingevuld (warmup: eerste 7 dagen skippen)
# Juni 2025 stakingsdagen uitgesloten: eenmalige uitbijters die het model structureel vertekenen
EXCLUDED_DATES = ['2025-06-06', '2025-06-10', '2025-06-17']
train_df = df[
    train_mask &
    df[TARGET].notna() &
    df['punct_lag_7'].notna() &
    ~df['datum'].isin(pd.to_datetime(EXCLUDED_DATES))
].copy()

# Sample weights: 2024 krijgt gewicht 0.3 (andere dienstregeling), 2025 gewicht 0.7
train_df['sample_weight'] = np.where(train_df['datum'].dt.year == 2024, 0.3, 0.7)

val_df  = df[val_mask].copy()
test_df = df[test_mask].copy()

# Vul resterende NaN lag-features in trainset met kolom-gemiddelde
# (lag_28 is NaN voor eerste 28 dagen; prev_year_month_avg kan NaN zijn)
LAG_FILL_COLS = ['punct_lag_14', 'punct_lag_28', 'punct_lag_365',
                 'punct_7d_ma', 'punct_14d_ma', 'prev_year_month_avg']
train_fill_means = {}
for col in LAG_FILL_COLS:
    col_mean = train_df[col].mean()
    train_fill_means[col] = col_mean
    train_df[col] = train_df[col].fillna(col_mean)

# Valset: vul ontbrekende lags met trainset-gemiddelde
for col in LAG_FILL_COLS:
    val_df[col] = val_df[col].fillna(train_fill_means.get(col, 0))

# ---- VERWACHTE VERSTORING (ex-ante proxy voor testset) ----------------------
# Verstoringsfeatures zijn niet beschikbaar voor mei-dec 2026.
# Proxy: mediaan van dezelfde weekdag, 1 en 2 weken voor én na de doeldatum
# (offsets -14, -7, +7, +14 dagen), opgezocht in historische data 2024/2025.

_train_disrupt = train_df[['datum'] + DISRUPT_COLS].copy()
_train_disrupt['month_day'] = list(
    zip(_train_disrupt['datum'].dt.month, _train_disrupt['datum'].dt.day)
)

def lookup_disrupt(datum, col):
    window_mds = {
        ((datum + pd.Timedelta(days=offset)).month,
         (datum + pd.Timedelta(days=offset)).day)
        for offset in [-14, -7, 7, 14]
    }
    subset = _train_disrupt[_train_disrupt['month_day'].isin(window_mds)]
    if not subset.empty:
        return float(subset[col].median())
    return float(train_df[col].mean())

for col in DISRUPT_COLS:
    test_df[col] = test_df['datum'].apply(lambda d: lookup_disrupt(d, col))

# ---- WEERPROXY (ex-ante proxy voor testset) ---------------------------------
# Voor mei-dec 2026 is het werkelijke weer niet bekend. Proxy: mediaan van de
# KNMI-waarnemingen (2024+2025) rond dezelfde kalenderdag (datum zelf en
# offsets -14, -7, +7, +14 dagen) -- een klimatologische "logische" inschatting
# van temperatuur, neerslag en wind voor die tijd van het jaar.

_train_weather = train_df[['datum'] + WEATHER_COLS].copy()
_train_weather['month_day'] = list(
    zip(_train_weather['datum'].dt.month, _train_weather['datum'].dt.day)
)

def lookup_weather(datum, col):
    window_mds = {
        ((datum + pd.Timedelta(days=offset)).month,
         (datum + pd.Timedelta(days=offset)).day)
        for offset in [-14, -7, 0, 7, 14]
    }
    subset = _train_weather[_train_weather['month_day'].isin(window_mds)]
    if not subset.empty:
        return float(subset[col].median())
    return float(train_df[col].mean())

for col in WEATHER_COLS:
    test_df[col] = test_df['datum'].apply(lambda d: lookup_weather(d, col))

n_2024 = (train_df['datum'].dt.year == 2024).sum()
n_2025 = (train_df['datum'].dt.year == 2025).sum()
print(f"Trainingsset:  {len(train_df)} dagen  (2024: {n_2024}×w=0.3 | 2025: {n_2025}×w=0.7)")
print(f"Validatieset:  {len(val_df)} dagen  ({val_df['datum'].min().date()} t/m {val_df['datum'].max().date()})")
print(f"Testset:       {len(test_df)} dagen  (mei-dec 2026, geen target)")
print(f"Features:      {len(FEATURES)} (incl. dienstregeling + punct_lag_365)")
print(f"\nVerwachte verstoring testset (gem. per maand x weekdag, i.p.v. 0):")
for col in DISRUPT_COLS:
    print(f"  {col:25s}: gem.={test_df[col].mean():.2f}  (was: 0.00)")

print(f"\nKlimatologische weerproxy testset (mediaan rond zelfde kalenderdag):")
for col in WEATHER_COLS:
    print(f"  {col:25s}: gem.={test_df[col].mean():.2f}")

# ============================================================================
# DEEL 5: OPSLAAN
# ============================================================================

print("\n" + "-"*80)
print("DEEL 5: OPSLAAN")
print("-"*80)

# Trainingsdata
train_out = train_df[['datum', TARGET, 'sample_weight'] + FEATURES].copy()
train_out.to_csv(DATA_PROC / "xgb_training_data.csv", index=False)
n2024 = (train_df['datum'].dt.year == 2024).sum()
n2025 = (train_df['datum'].dt.year == 2025).sum()
print(f"OK: xgb_training_data.csv  ({len(train_out)} dagen | 2024: {n2024} | 2025: {n2025})")

# Validatiedata
val_out = val_df[['datum', TARGET] + FEATURES].copy()
val_out.to_csv(DATA_PROC / "xgb_val_features.csv", index=False)
print(f"OK: xgb_val_features.csv  ({len(val_out)} dagen)")

print("\n" + "="*80)
print("KLAAR — drie CSV-bestanden opgeslagen:")
print(f"  - data/processed/punctuality_daily.csv")
print(f"  - data/processed/xgb_training_data.csv")
print(f"  - data/processed/xgb_val_features.csv")
print("="*80 + "\n")

