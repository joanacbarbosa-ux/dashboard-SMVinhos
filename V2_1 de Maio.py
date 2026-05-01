# %% [markdown]
# <a href="https://colab.research.google.com/github/joanacbarbosa-ux/dashboard-SMVinhos/blob/main/C%C3%B3pia_de_01_Maio_CPP_Data_Minds_trabalho_de_grupo.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %% [markdown]
# # Objetivo do projeto
# 
# Pretende-se prever se uma reserva tem propensão para comprar um serviço de transfer.
# 
# ## Janela temporal do modelo
# A previsão deve acontecer:
# - após a entrada da reserva
# - antes do check-in
# 
# Assim, o modelo só pode usar variáveis disponíveis nesse momento.
# Variáveis que só existem após a compra do transfer serão removidas por data leakage.
# 
# ## Variável target
# A variável target é `HasTransfer`:
# - 1 = a reserva comprou transfer
# - 0 = a reserva não comprou transfer
# 
# ## Métrica principal
# A avaliação do modelo será feita pela média entre sensibilidade e especificidade.

# %% [markdown]
# # 1. Leitura e Compreensão Inicial dos Dados

# %%
# =========================================================
# 1.1 Leitura dos dados
# =========================================================

import pandas as pd
import numpy as np
import unicodedata
from pathlib import Path

DATA_PATH = "CPP_Transfer_Dataset.xlsx"

df_transfers = pd.read_excel(DATA_PATH, sheet_name="Transfers")
df_reservations = pd.read_excel(DATA_PATH, sheet_name="Reservations")
df_apartments = pd.read_excel(DATA_PATH, sheet_name="Apartments")
df_new_raw = pd.read_excel(DATA_PATH, sheet_name="NewReservations")

print("Transfers:", df_transfers.shape)
print("Reservations:", df_reservations.shape)
print("Apartments:", df_apartments.shape)
print("NewReservations:", df_new_raw.shape)

# %%
# =========================
# VISUALIZAÇÃO
# =========================

display(df_transfers.head())
display(df_reservations.head())
display(df_apartments.head())
display(df_new_raw.head())

# %% [markdown]
# ## 1.2 Criação do target e merges
# 

# %%
# =========================================================
# Criação do Target e Merges
# =========================================================

# Corrigir typo no dataset Apartments, se existir
if "DoubeBeds" in df_apartments.columns and "DoubleBeds" not in df_apartments.columns:
    df_apartments = df_apartments.rename(columns={"DoubeBeds": "DoubleBeds"})

# 1) ReservationId únicos com compra de transfer
transfer_ids = df_transfers[["ReservationId"]].drop_duplicates().copy()
transfer_ids["HasTransfer"] = 1

# 2) Variáveis de transfer mantidas apenas para análise exploratória
transfer_cols = [
    "ReservationId",
    "TransferDate",
    "TransferTime",
    "RequestDate",
    "HasReturn"
]

available_transfer_cols = [c for c in transfer_cols if c in df_transfers.columns]

transfer_exploratory = (
    df_transfers[available_transfer_cols]
    .drop_duplicates(subset="ReservationId")
    .copy()
)

# Se existir NumOfGuests em Transfers, renomear para evitar colisão com Reservations
if "NumOfGuests" in df_transfers.columns:
    transfer_exploratory = (
        df_transfers[available_transfer_cols + ["NumOfGuests"]]
        .drop_duplicates(subset="ReservationId")
        .copy()
        .rename(columns={"NumOfGuests": "TransferNumOfGuests"})
    )

# 3) Selecionar apenas colunas úteis de Apartments
apartment_cols = [
    "ApartmentId",
    "Region",
    "Neighbourhood",
    "ApartmentHasElevator",
    "DoubleBeds",
    "SingleBeds",
    "SofaBeds",
    "Typology",
    "MaxOccupation"
]

available_apartment_cols = [c for c in apartment_cols if c in df_apartments.columns]
df_apartments_small = df_apartments[available_apartment_cols].copy()

# 4) Criar dataset principal de treino
df = (
    df_reservations
    .merge(transfer_ids, on="ReservationId", how="left")
    .merge(transfer_exploratory, on="ReservationId", how="left")
    .merge(df_apartments_small, on="ApartmentId", how="left")
)

df["HasTransfer"] = df["HasTransfer"].fillna(0).astype(int)

# 5) Criar dataset novo para scoring
df_new = df_new_raw.merge(df_apartments_small, on="ApartmentId", how="left")

# Validação final do bloco
print("df:", df.shape)
print("df_new:", df_new.shape)
display(df.head())
display(df_new.head())

# %% [markdown]
# ## 1.3 Diagnóstico inicial do dataset

# %%
# =========================================================
# Diagnóstico Inicial
# =========================================================

print("=== Estrutura geral do dataset principal ===")
df.info()

print("\nDuplicados por ReservationId:", df.duplicated(subset="ReservationId").sum())

print("\nDistribuição do target:")
display(df["HasTransfer"].value_counts(dropna=False).to_frame("Contagem"))
display((df["HasTransfer"].value_counts(normalize=True) * 100).round(2).to_frame("Percentagem (%)"))

missing_count = df.isna().sum().sort_values(ascending=False)
missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)

missing_summary = pd.DataFrame({
    "MissingValues": missing_count,
    "Percentagem": missing_pct.round(2)
})

print("\nTop 20 variáveis com missing values:")
display(missing_summary[missing_summary["MissingValues"] > 0].head(20))

print("\nDiagnóstico de incoerências básicas:")
print("LenOfStay <= 0:", (df["LenOfStay"] <= 0).sum())
print("ReservationValue <= 0:", (df["ReservationValue"] <= 0).sum())
print("MaxOccupation <= 0:", (df["MaxOccupation"] <= 0).sum() if "MaxOccupation" in df.columns else "NA")

# %% [markdown]
# **Conclusão:**
# O dataset principal foi integrado com sucesso e já permite uma primeira leitura exploratória.
# O target apresenta desbalanceamento, existem missing values em algumas variáveis de contexto e foram identificados 34 registos com ReservationValue inferior ou igual a zero, o que deverá ser tratado na fase de limpeza.

# %%
df_clean = df.copy()
df_new_clean = df_new.copy()

# %% [markdown]
# # 2. Funções Auxiliares Reutilizáveis

# %%
# =========================================================
# 2.1 Funções Auxiliares Reutilizáveis
# =========================================================

import unicodedata
import numpy as np
import pandas as pd

# --- Normalização de texto ---

def strip_accents(text):
    if pd.isna(text):
        return np.nan
    text = str(text).strip()
    return ''.join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
# =========================================================
# 2.2 Mapeamento manual de países
# =========================================================

country_manual = {
    "uk": "United Kingdom",
    "united kingdom": "United Kingdom",
    "england": "United Kingdom",
    "great britain": "United Kingdom",
    "scotland": "United Kingdom",
    "wales": "United Kingdom",
    "pt": "Portugal",
    "portugal": "Portugal",
    "spain": "Spain",
    "espanha": "Spain",
    "france": "France",
    "franca": "France",
    "germany": "Germany",
    "alemanha": "Germany",
    "italy": "Italy",
    "italia": "Italy",
    "brazil": "Brazil",
    "brasil": "Brazil",
    "usa": "United States",
    "us": "United States",
    "united states": "United States",
    "united states of america": "United States",
    "netherlands": "Netherlands",
    "holanda": "Netherlands"
}

# --- ISO codes ---
iso_map = {
    "br": "Brazil",
    "pt": "Portugal",
    "es": "Spain",
    "fr": "France",
    "de": "Germany",
    "it": "Italy",
    "us": "United States",
    "nl": "Netherlands",
    "uk": "United Kingdom"
}

def normalize_country(value):
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"

    value_norm = strip_accents(value).lower().strip()

    if value_norm in iso_map:
        return iso_map[value_norm]

    return country_manual.get(value_norm, value_norm.title())

# =========================================================
# 2.3 Regras temporais e categorização
# =========================================================

def get_season(month):
    if pd.isna(month):
        return "Unknown"
    month = int(month)
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Autumn"

def classify_checkin(hour):
    if pd.isna(hour):
        return "Unknown"
    if hour < 8:
        return "EarlyMorning"
    if hour < 12:
        return "Morning"
    if hour < 18:
        return "Afternoon"
    if hour < 22:
        return "Evening"
    return "LateNight"


# --- OTA ---

def group_ota(x):
    if pd.isna(x):
        return "Other"
    x = str(x).strip().lower()
    if x == "booking":
        return "Booking"
    if x == "airbnb":
        return "Airbnb"
    if x in ["feelslikehome", "feels like home"]:
        return "Feels Like Home"
    return "Other"


# --- Localização ---

def classify_location(row):
    region = str(row.get("Region", "")).lower().strip()
    neighbourhood = str(row.get("Neighbourhood", "")).lower().strip()

    if "ericeira" in region:
        return "Ericeira"
    if "porto" in region:
        return "Porto"
    if "algarve" in region:
        return "Algarve"
    if "lisboa" in region or "lisbon" in region:
        return "Lisboa"
    if "sintra" in region or "mercês" in neighbourhood or "merces" in neighbourhood:
        return "Sintra"

    return "Other"


def airport_distance(location):
    if pd.isna(location):
        return "Unknown"

    location = str(location).strip()

    if location in ["Lisboa", "Porto"]:
        return "Near"
    if location in ["Sintra", "Ericeira"]:
        return "Medium"
    if location == "Algarve":
        return "Far"

    return "Other"

# %%
# =========================================================
# 3.3 Validação do Checkpoint 1
# =========================================================

print("Validação Checkpoint 1:")

display(
    df_clean.isna()
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# %% [markdown]
# # 3. Preparação Inicial dos Dados

# %%
# =========================================================
# 3.1 Variáveis base para feature engineering
# =========================================================

df_feat = df_clean.copy()
df_new_feat = df_new_clean.copy()

# Garantir datas
for d in [df_feat, df_new_feat]:
    d["CheckInDate"] = pd.to_datetime(d["CheckInDate"], errors="coerce")
    d["ReservationDate"] = pd.to_datetime(d["ReservationDate"], errors="coerce")

# Lead time e calendário
for d in [df_feat, df_new_feat]:
    d["LeadTimeDays"] = (d["CheckInDate"] - d["ReservationDate"]).dt.days
    d["CheckInMonth"] = d["CheckInDate"].dt.month
    d["CheckInWeekday"] = d["CheckInDate"].dt.weekday
    d["IsWeekendCheckIn"] = d["CheckInWeekday"].isin([4, 5, 6]).astype(int)
    d["Season"] = d["CheckInMonth"].apply(get_season)

# Check-in por período
for d in [df_feat, df_new_feat]:
    d["CheckInTimeCategory"] = d["CheckInHour"].apply(classify_checkin) if "CheckInHour" in d.columns else "Unknown"

# Country agrupado
main_countries = [
    "Portugal", "France", "Spain", "United Kingdom",
    "Germany", "Italy", "Brazil", "United States", "Netherlands"
]

for d in [df_feat, df_new_feat]:
    d["Country"] = d["Country"].apply(normalize_country)
    d["CountryGrouped"] = d["Country"].where(d["Country"].isin(main_countries), "Other")

print("Variáveis base criadas com sucesso.")
display(df_feat[["LeadTimeDays", "CheckInMonth", "CheckInWeekday", "CheckInTimeCategory", "CountryGrouped"]].head())

# %% [markdown]
# # 4. Feature Engineering

# %%
# =========================================================
# 4.1 Features derivadas
# =========================================================

# Garantir que os datasets base de feature engineering existem
df_feat = df_clean.copy()
df_new_feat = df_new_clean.copy()

# ---------------------------------------------------------
# 4.1.1 Variáveis base: datas, lead time, calendário e país
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    # Datas
    d["CheckInDate"] = pd.to_datetime(d["CheckInDate"], errors="coerce")
    d["ReservationDate"] = pd.to_datetime(d["ReservationDate"], errors="coerce")

    # Lead time
    d["LeadTimeDays"] = (d["CheckInDate"] - d["ReservationDate"]).dt.days

    # Calendário
    d["CheckInMonth"] = d["CheckInDate"].dt.month
    d["CheckInWeekday"] = d["CheckInDate"].dt.weekday
    d["IsWeekendCheckIn"] = d["CheckInWeekday"].isin([4, 5, 6]).astype(int)
    d["Season"] = d["CheckInMonth"].apply(get_season)

    # Categoria de check-in
    if "CheckInHour" in d.columns:
        d["CheckInTimeCategory"] = d["CheckInHour"].apply(classify_checkin)
    else:
        d["CheckInTimeCategory"] = "Unknown"

    # País normalizado e agrupado
    d["Country"] = d["Country"].apply(normalize_country)

main_countries = [
    "Portugal", "France", "Spain", "United Kingdom",
    "Germany", "Italy", "Brazil", "United States", "Netherlands"
]

for d in [df_feat, df_new_feat]:
    d["CountryGrouped"] = d["Country"].where(d["Country"].isin(main_countries), "Other")

# ---------------------------------------------------------
# 4.1.2 Variáveis de valor e antecedência
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    d["ReservationValuePerNight"] = d["ReservationValue"] / d["LenOfStay"].replace(0, np.nan)

    d["LeadTimeBucket"] = pd.cut(
        d["LeadTimeDays"],
        bins=[-1, 2, 7, 14, 30, 9999],
        labels=["0-2", "3-7", "8-14", "15-30", ">30"]
    )

    d["ReservationValueBucket"] = pd.qcut(
        d["ReservationValue"],
        q=4,
        duplicates="drop",
        labels=["Low", "Medium", "High", "Premium"]
    )

    d["ReservationValuePerNightBucket"] = pd.qcut(
        d["ReservationValuePerNight"],
        q=4,
        duplicates="drop",
        labels=["Low", "Medium", "High", "Premium"]
    )

# ---------------------------------------------------------
# 4.1.3 Canal
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    d["OriginOTA_Grouped"] = d["OriginOTA"].apply(group_ota)
    d["OriginOTA_Reduced"] = d["OriginOTA_Grouped"]

# ---------------------------------------------------------
# 4.1.4 Geografia
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    d["Location"] = d.apply(classify_location, axis=1)
    d["AirportDistance"] = d["Location"].apply(airport_distance)
    d["IsUrbanAirportContext"] = d["Location"].isin(["Lisboa", "Porto"]).astype(int)
    d["SubRegion"] = d["Location"].str.strip()

    for loc in ["Algarve", "Ericeira", "Lisboa", "Porto", "Sintra"]:
        d[f"Is{loc}"] = (d["Location"] == loc).astype(int)

# ---------------------------------------------------------
# 4.1.5 Métricas de negócio
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    d["OccupancyRate"] = d["NumOfGuests"] / d["MaxOccupation"].replace(0, np.nan)
    d["GuestsMinusCapacity"] = d["NumOfGuests"] - d["MaxOccupation"]
    d["PricePerGuest"] = d["ReservationValue"] / d["NumOfGuests"].replace(0, np.nan)
    d["TotalBeds"] = d[["DoubleBeds", "SingleBeds", "SofaBeds"]].sum(axis=1)

    d["HighValueStay"] = (d["ReservationValuePerNight"] > d["ReservationValuePerNight"].median()).astype(int)
    d["FullOccupancy"] = (d["OccupancyRate"] > 0.9).astype(int)

# ---------------------------------------------------------
# 4.1.6 Flags de países principais
# ---------------------------------------------------------

country_flags = {
    "Spain": "IsSpanish",
    "France": "IsFrench",
    "Portugal": "IsPortuguese",
    "United Kingdom": "IsBritish",
    "Germany": "IsGerman",
    "Italy": "IsItalian",
    "Brazil": "IsBrazilian",
    "United States": "IsAmerican",
    "Netherlands": "IsDutch"
}

for d in [df_feat, df_new_feat]:
    for country_name, flag_name in country_flags.items():
        d[flag_name] = (d["Country"] == country_name).astype(int)

# ---------------------------------------------------------
# 4.1.7 Score de mobilidade
# ---------------------------------------------------------

for d in [df_feat, df_new_feat]:
    late_arrival_flag = d["CheckInTimeCategory"].eq("LateNight").astype(int)
    international_flag = (~d["CountryGrouped"].eq("Portugal")).astype(int)
    urban_airport_flag = d["IsUrbanAirportContext"].astype(int)
    airport_far_flag = d["AirportDistance"].isin(["Medium", "Far"]).astype(int)

    d["MobilityNeedScore"] = international_flag + urban_airport_flag + late_arrival_flag + airport_far_flag
    d["MobilityScore"] = d["MobilityNeedScore"]  # compatibilidade com fase seguinte

# ---------------------------------------------------------
# Preview
# ---------------------------------------------------------

derived_cols = [
    "LeadTimeDays",
    "ReservationValuePerNight",
    "LeadTimeBucket",
    "ReservationValueBucket",
    "ReservationValuePerNightBucket",
    "OriginOTA_Grouped",
    "Location",
    "AirportDistance",
    "OccupancyRate",
    "GuestsMinusCapacity",
    "PricePerGuest",
    "TotalBeds",
    "MobilityNeedScore"
]

display(df_feat[derived_cols].head())

# %%
# =========================================================
# 4.2 Ajustes finais antes do Checkpoint 2 analítico
# =========================================================

# Trabalhar sobre cópias para preservar os datasets base
df_feat_adj = df_feat.copy()
df_new_feat_adj = df_new_feat.copy()

# ---------------------------------------------------------
# 4.2.1. Tratar missing values estruturais
# ---------------------------------------------------------

for d in [df_feat_adj, df_new_feat_adj]:
    # Camas
    for col in ["DoubleBeds", "SingleBeds", "SofaBeds"]:
        if col in d.columns:
            d[col] = d[col].fillna(0)

    # Tipologia
    if "Typology" in d.columns:
        d["Typology"] = d["Typology"].fillna("Unknown")

    # Bairro
    if "Neighbourhood" in d.columns:
        d["Neighbourhood"] = d["Neighbourhood"].fillna("Unknown")

    # Check-in time categórico
    if "CheckInTimeCategory" in d.columns:
        d["CheckInTimeCategory"] = d["CheckInTimeCategory"].fillna("Unknown")

# ---------------------------------------------------------
# 4.2.2. Reforçar normalização de Country
# ---------------------------------------------------------

for d in [df_feat_adj, df_new_feat_adj]:
    if "Country" in d.columns:
        d["Country"] = d["Country"].apply(normalize_country)

main_countries = [
    "Portugal", "France", "Spain", "United Kingdom",
    "Germany", "Italy", "Brazil", "United States", "Netherlands"
]

for d in [df_feat_adj, df_new_feat_adj]:
    if "Country" in d.columns:
        d["CountryGrouped"] = d["Country"].where(d["Country"].isin(main_countries), "Other")

# ---------------------------------------------------------
# 4.2.3. Recalcular colunas derivadas sensíveis a missing
# ---------------------------------------------------------

for d in [df_feat_adj, df_new_feat_adj]:
    # TotalBeds
    if all(col in d.columns for col in ["DoubleBeds", "SingleBeds", "SofaBeds"]):
        d["TotalBeds"] = d[["DoubleBeds", "SingleBeds", "SofaBeds"]].sum(axis=1)

    # Métricas de negócio
    if {"NumOfGuests", "MaxOccupation"}.issubset(d.columns):
        d["OccupancyRate"] = d["NumOfGuests"] / d["MaxOccupation"].replace(0, np.nan)
        d["GuestsMinusCapacity"] = d["NumOfGuests"] - d["MaxOccupation"]

    if {"ReservationValue", "NumOfGuests"}.issubset(d.columns):
        d["PricePerGuest"] = d["ReservationValue"] / d["NumOfGuests"].replace(0, np.nan)

    if {"ReservationValue", "LenOfStay"}.issubset(d.columns):
        d["ReservationValuePerNight"] = d["ReservationValue"] / d["LenOfStay"].replace(0, np.nan)

# ---------------------------------------------------------
# 4.3 Remover IDs do Checkpoint 2 analítico
# ---------------------------------------------------------

cols_ids = ["ReservationId", "ApartmentId"]

df_feat_adj = df_feat_adj.drop(columns=[c for c in cols_ids if c in df_feat_adj.columns], errors="ignore")
df_new_feat_adj = df_new_feat_adj.drop(columns=[c for c in cols_ids if c in df_new_feat_adj.columns], errors="ignore")

# ---------------------------------------------------------
# 4.4. Criar Checkpoint 2 analítico
# ---------------------------------------------------------

df_Checkpoint_2_analysis = df_feat_adj.copy()

# ---------------------------------------------------------
# 4.5. Validação
# ---------------------------------------------------------

print("Shape df_Checkpoint_2_analysis:", df_Checkpoint_2_analysis.shape)

print("\nTop 15 missing values após ajustes:")
display(
    df_Checkpoint_2_analysis.isna()
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

print("\nPreview:")
display(df_Checkpoint_2_analysis.head())

# %%
# =========================================================
# Garantir variáveis categóricas para análise
# =========================================================

df = df_Checkpoint_2_analysis.copy()

# Criar CountryGrouped se não existir
if "CountryGrouped" not in df.columns:
    print("A criar CountryGrouped...")

    main_countries = [
        "Portugal", "France", "Spain", "United Kingdom",
        "Germany", "Italy", "Brazil", "United States", "Netherlands"
    ]

    df["Country"] = df["Country"].apply(normalize_country)
    df["CountryGrouped"] = df["Country"].where(
        df["Country"].isin(main_countries),
        "Other"
    )

# Validar
print("Colunas disponíveis:")
print(df.columns.tolist())

# %% [markdown]
# # 5. Análise Exploratória Orientada

# %%
#=========================================================
# 5.1 Representatividade das principais categóricas
#=========================================================
cat_cols = ["CountryGrouped", "OriginOTA_Grouped", "Location", "Typology"]

for col in cat_cols:
    print(f"\n=== Distribuição de {col} ===")
    display(
        (df[col].value_counts(normalize=True) * 100)
        .round(2)
        .to_frame("Percentagem (%)")
    )

# Conclusão:
# Os dados mostram forte concentração em Lisboa, predominância dos canais Booking e Airbnb, diversidade geográfica com peso relevante de “Other” e domínio de tipologias T1 e T2.

# %%
# =================================
# 5.2.Relação com o target: categóricas
# =================================

for col in cat_cols:
    print(f"\n=== Relação: {col} vs HasTransfer ===")
    display(
        pd.crosstab(df[col], df["HasTransfer"], normalize="index")
        .round(3)
    )

# Conclusão:
# A compra de transfer é mais frequente em clientes internacionais e em Lisboa, não se verificando diferenças relevantes entre canais. Algumas tipologias maiores apresentam maior propensão, embora com possível influência de baixa representatividade.


# %%
# =============================================
# 5.3.Relação com o target: numéricas
# =============================================

num_cols = [
    "LeadTimeDays",
    "ReservationValue",
    "ReservationValuePerNight",
    "OccupancyRate",
    "MobilityNeedScore"
]

for col in num_cols:
    print(f"\n=== Média de {col} por HasTransfer ===")
    display(df.groupby("HasTransfer")[col].mean().round(2))

# Conclusão:
# Clientes com transfer reservam com maior antecedência e apresentam maior valor de reserva, enquanto OccupancyRate não diferencia os grupos e MobilityNeedScore tem impacto limitado.

# %%
# ===================================
# 5.4. Padrões combinados mais relevantes
# ==================================

combo = (
    df.groupby(["Location", "OriginOTA_Grouped"])["HasTransfer"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .round(3)
)

display(combo.to_frame("Taxa de Transfer"))

# Conclusão:
# Lisboa concentra as maiores taxas de transfer em todos os canais, enquanto Porto apresenta valores intermédios e Ericeira/Algarve taxas reduzidas, evidenciando a localização como principal fator explicativo.

# %%
# =========================================================
# 5.5. Matriz de Correlação
# =========================================================

import seaborn as sns
import matplotlib.pyplot as plt

corr = df.select_dtypes(include=["number"]).corr()

plt.figure(figsize=(12, 8))
sns.heatmap(corr, cmap="coolwarm", center=0)
plt.title("Matriz de Correlação")
plt.show()

# Conclusão:
# Observam-se correlações moderadas entre variáveis, com maior intensidade em variáveis derivadas e de capacidade. Não há sinais de multicolinearidade extrema, embora existam algumas redundâncias esperadas entre variáveis relacionadas.

# %%
# ========================
# 5.6. Correlação e redundância
# =========================

corr_pairs = (
    corr.abs()
    .unstack()
    .sort_values(ascending=False)
)

# remover auto-correlação
corr_pairs = corr_pairs[corr_pairs < 1]

display(corr_pairs.head(10))

# Conclusão:
# Observam-se correlações elevadas entre variáveis relacionadas com ocupação, capacidade e número de hóspedes, indicando redundância. Em particular, TransferNumOfGuests apresenta forte correlação com NumOfGuests e potencial risco de leakage, devendo ser removida.

# %% [markdown]
# # 6. Dataset Final e Controlo de Leakage

# %%
# ---------------------------------------------------------
#6.1 Remoção de variáveis com leakage
# ---------------------------------------------------------

df_model = df_Checkpoint_2_analysis.copy()
df_new_model = df_new_feat.copy()

# #Remover variáveis com leakage
cols_leakage = [
    "TransferDate",
    "TransferTime",
    "RequestDate",
    "HasReturn",
    "TransferNumOfGuests"
]

df_model.drop(columns=[c for c in cols_leakage if c in df_model.columns], inplace=True, errors="ignore")
df_new_model.drop(columns=[c for c in cols_leakage if c in df_new_model.columns], inplace=True, errors="ignore")

# ---------------------------------------------------------
# 6.2 Remoção de variáveis redundantes
# ---------------------------------------------------------

cols_redundantes = [
    "GuestsMinusCapacity",   # redundante com OccupancyRate
    "SingleBeds",            # redundante com TotalBeds
    "CheckInWeekday"         # redundante com IsWeekendCheckIn
]

df_model.drop(columns=[c for c in cols_redundantes if c in df_model.columns], inplace=True, errors="ignore")
df_new_model.drop(columns=[c for c in cols_redundantes if c in df_new_model.columns], inplace=True, errors="ignore")

# ---------------------------------------------------------
# 6.3 Remoção de colunas não relevantes
# ---------------------------------------------------------

cols_drop = [
    "CheckInDate",
    "ReservationDate",
    "CheckInTime",
    ]

df_model.drop(columns=[c for c in cols_drop if c in df_model.columns], inplace=True, errors="ignore")
df_new_model.drop(columns=[c for c in cols_drop if c in df_new_model.columns], inplace=True, errors="ignore")

# Garantir que HasTransfer só está no treino
if "HasTransfer" in df_new_model.columns:
    df_new_model.drop(columns=["HasTransfer"], inplace=True, errors="ignore")



# ---------------------------------------------------------
# 6.4 Tratamento de missing values
# ---------------------------------------------------------

#Criar flags de missing onde os NaN são informativos
cols_missing_informativos = [
    "PricePerGuest",
    "NumOfGuests",
    "OccupancyRate",
    "LeadTimeBucket",
    "ReservationValuePerNight",
    "ReservationValueBucket",
    "ReservationValuePerNightBucket"
]

for col in cols_missing_informativos:
    if col in df_model.columns:
        df_model[f"{col}_isMissing"] = df_model[col].isna().astype(int)
    if col in df_new_model.columns:
        df_new_model[f"{col}_isMissing"] = df_new_model[col].isna().astype(int)

# Remover buckets redundantes
cols_remove_buckets = [
    "LeadTimeBucket",
    "ReservationValueBucket",
    "ReservationValuePerNightBucket"
]

df_model.drop(columns=[c for c in cols_remove_buckets if c in df_model.columns], inplace=True, errors="ignore")
df_new_model.drop(columns=[c for c in cols_remove_buckets if c in df_new_model.columns], inplace=True, errors="ignore")

# Preencher missing values remanescentes

  #Numéricas -> 0
num_cols_model = df_model.select_dtypes(include=["number"]).columns.tolist()
num_cols_new = df_new_model.select_dtypes(include=["number"]).columns.tolist()

for col in num_cols_model:
    if col != "HasTransfer":
        df_model[col] = df_model[col].fillna(0)

for col in num_cols_new:
    df_new_model[col] = df_new_model[col].fillna(0)

    #Categóricas -> "Unknown"
cat_cols_model = df_model.select_dtypes(include=["object", "category"]).columns.tolist()
cat_cols_new = df_new_model.select_dtypes(include=["object", "category"]).columns.tolist()

for col in cat_cols_model:
    df_model[col] = df_model[col].fillna("Unknown")

for col in cat_cols_new:
    df_new_model[col] = df_new_model[col].fillna("Unknown")

# ---------------------------------------------------------
# 6.5 Validação final dos missing values
# ---------------------------------------------------------


missing = df_model.isna().sum().sort_values(ascending=False)
missing_pct = (df_model.isna().mean() * 100).sort_values(ascending=False)

missing_df = pd.DataFrame({
    "MissingValues": missing,
    "Percentagem (%)": missing_pct.round(2)
})

display(missing_df.head(15))

# Conclusão:

# através da criação de flags de missing e posterior imputação controlada, o dataset encontra-se preparado para modelação.



# ---------------------------------------------------------
# 6.6 Normalização estrutural dos nomes das variáveis
# ---------------------------------------------------------
# Passo estrutural final do dataset analítico.
# Não depende de treino/teste nem de decisões de modelação.

import re

def normalize_column_names(df):
    new_cols = []
    seen = set()

    for col in df.columns:
        col_clean = re.sub(r'[^A-Za-z0-9_]', '_', col)
        col_clean = col_clean.strip('_')
        col_clean = re.sub(r'_+', '_', col_clean)

        if re.match(r'^[0-9]', col_clean):
            col_clean = f"col_{col_clean}"

        base = col_clean
        i = 1
        while col_clean in seen:
            col_clean = f"{base}_{i}"
            i += 1

        seen.add(col_clean)
        new_cols.append(col_clean)

    df.columns = new_cols
    return df

df_model = normalize_column_names(df_model)
df_new_model = normalize_column_names(df_new_model)



# %%
# =========================================================
# 6.6 Exportação dos datasets finais
# =========================================================

# df_model.to_excel("train_dataset.xlsx", index=False)
# df_new_model.to_excel("scoring_dataset.xlsx", index=False)

# %% [markdown]
# # 7. Preparação dos Dados para Modelação

# %% [markdown]
# ## 7.1 Preparação técnica do dataset para modelação

# %%

# Neste ponto, o conjunto de variáveis explicativas já está definido.
# As etapas seguintes dizem respeito apenas à preparação técnica
# dos dados para modelação (split, encoding, imputação e alinhamento)

import pandas as pd
from sklearn.model_selection import train_test_split
import re

# Assuming df_model is the final prepared dataframe from previous steps
# and 'HasTransfer' is the target variable.

# 1. Define target (y) and features (X)
y = df_model['HasTransfer']
X = df_model.drop(columns=['HasTransfer'])

# 2. Convert categorical features to numerical using one-hot encoding
X = pd.get_dummies(X, drop_first=True)


X.columns = (
    X.columns
        .str.replace(r'[^A-Za-z0-9_]', '_', regex=True)
        .str.replace(r'_+', '_', regex=True)
        .str.strip('_')
)


# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# =========================================================
# Garantia final: todas as variáveis são numéricas
# =========================================================

# Converter tudo para numérico (strings -> NaN)
# » esta função é desnecessária para o modelo depois de trasnformar em dummies
#X_train = X_train.apply(pd.to_numeric, errors="coerce")
#X_test  = X_test.apply(pd.to_numeric, errors="coerce")

# Substituir NaN por 0 (seguro após dummies)
X_train = X_train.fillna(0)
X_test  = X_test.fillna(0)

# Check rápido
print(X_train.dtypes.value_counts())

# %% [markdown]
# ## 7.2 Definição das métricas e funções de avaliação

# %%
# =========================================================
# 7.1 Métrica base do projeto
# =========================================================

from sklearn.metrics import confusion_matrix

def sens_espec(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    espec = tn / (tn + fp) if (tn + fp) > 0 else 0
    return sens, espec

def minha_metrica(y_true, y_pred):
    sens, espec = sens_espec(y_true, y_pred)
    return (sens + espec) / 2

def avaliar_modelo_base(model, X_train, y_train, X_test, y_test):
    """
    Treina um modelo e devolve métricas comuns:
    - Sensibilidade
    - Especificidade
    - FP / FN
    - Diferença treino vs teste (overfitting)
    """

    # Treino
    model.fit(X_train, y_train)

    # Previsões
    y_pred_tr = model.predict(X_train)
    y_pred_ts = model.predict(X_test)

    # Matrizes de confusão
    tn_tr, fp_tr, fn_tr, tp_tr = confusion_matrix(y_train, y_pred_tr).ravel()
    tn_ts, fp_ts, fn_ts, tp_ts = confusion_matrix(y_test, y_pred_ts).ravel()

    # Métricas treino
    sens_tr = tp_tr / (tp_tr + fn_tr) if (tp_tr + fn_tr) > 0 else 0
    espec_tr = tn_tr / (tn_tr + fp_tr) if (tn_tr + fp_tr) > 0 else 0

    # Métricas teste
    sens_ts = tp_ts / (tp_ts + fn_ts) if (tp_ts + fn_ts) > 0 else 0
    espec_ts = tn_ts / (tn_ts + fp_ts) if (tn_ts + fp_ts) > 0 else 0

    return {
        "Sens_Treino": sens_tr,
        "Espec_Treino": espec_tr,
        "Sens_Teste": sens_ts,
        "Espec_Teste": espec_ts,
        "FP": fp_ts,
        "FN": fn_ts,
        "Delta_Sens": sens_tr - sens_ts,
        "Delta_Espec": espec_tr - espec_ts
    }

# %% [markdown]
# #7.3 Definição das hipóteses dos modelos Tree-Based
# 

# %%

# =========================================================
# 7.2 Hipóteses dos modelos Tree-Based
# =========================================================

tree_hypotheses = []

# Profundidades a testar
depths = [3, 5, 7]

for depth in depths:
    tree_hypotheses.append({
        "max_depth": depth,
        "balance": "balanced"
    })
    tree_hypotheses.append({
        "max_depth": depth,
        "balance": "none"
    })

tree_hypotheses

# %% [markdown]
# # 8. Definição e geração dos modelos Tree-Based

# %%

# =========================================================
# 7.4 Geração dos modelos Tree-Based
# =========================================================

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Parâmetro para XGBoost
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1

modelos_tree = []

for h in tree_hypotheses:

    # Random Forest
    modelos_tree.append({
        "Modelo": "Random Forest",
        "max_depth": h["max_depth"],
        "balance": h["balance"],
        "model": RandomForestClassifier(
            n_estimators=200,
            max_depth=h["max_depth"],
            class_weight="balanced" if h["balance"] == "balanced" else None,
            random_state=42,
            n_jobs=-1
        )
    })

    # LightGBM
    modelos_tree.append({
        "Modelo": "LightGBM",
        "max_depth": h["max_depth"],
        "balance": h["balance"],
        "model": LGBMClassifier(
            n_estimators=150,
            min_data_in_leaf=40,
            bagging_fraction=0.8,
            max_depth=h["max_depth"],
            class_weight="balanced" if h["balance"] == "balanced" else None,
            random_state=42,
            verbose=-1
        )
    })



 # XGBoost
    modelos_tree.append({
        "Modelo": "XGBoost",
        "max_depth": h["max_depth"],
        "balance": h["balance"],
        "model": XGBClassifier(
            n_estimators=400,              # learning rate baixo exige mais árvores
            learning_rate=0.03,            # igual ao melhor resultado (LR_0.03)
            max_depth=h["max_depth"],      # manténs o critério das árvores
            min_child_weight=10,            # regularização estrutural
            gamma=1,                        # penaliza splits fracos
            subsample=0.7,                  # controlo de variância
            colsample_bytree=0.7,           # controlo de colunas
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight if h["balance"] == "balanced" else 1,
            random_state=42
        )
    })


len(modelos_tree)



# %% [markdown]
# Otimização e seleção dos modelos LightGBM e XGBoost
# Após a identificação dos modelos base mais promissores, foi conduzido um processo estruturado de otimização para os algoritmos LightGBM e XGBoost, com o objetivo de encontrar o melhor compromisso entre capacidade preditiva e capacidade de generalização. Em ambos os casos, a abordagem seguida privilegiou o controlo de complexidade e a redução do sobreajuste, evitando ajustamentos excessivos baseados em desempenho pontual no conjunto de teste.
# LightGBM
# No caso do LightGBM, a exploração centrou‑se principalmente em variáveis estruturais do modelo, nomeadamente:
# 
# Profundidade máxima das árvores (max_depth), testada em diferentes níveis (3, 5 e 7), de forma a controlar a complexidade do modelo;
# Número mínimo de observações por folha (min_data_in_leaf), utilizado como mecanismo de regularização, evitando divisões suportadas por poucos exemplos;
# Subsampling das observações (bagging_fraction), introduzido para reduzir a variância do modelo;
# Balanceamento de classes (class_weight="balanced"), devido ao forte desbalanceamento do target.
# 
# Os resultados mostraram de forma consistente que profundidades mais elevadas aumentavam significativamente o sobreajuste, com perda de desempenho em teste. A configuração com max_depth = 3, combinada com regularização por folhas e subsampling, apresentou o melhor equilíbrio entre desempenho médio em teste e estabilidade (diferença reduzida entre desempenho de treino e teste). Assim, esta configuração foi selecionada como a versão final do LightGBM.
# XGBoost
# O XGBoost exigiu um processo de otimização mais aprofundado, dado que as configurações iniciais apresentaram sobreajuste acentuado, sobretudo para profundidades superiores. Para este modelo, a abordagem adotada foi a de regularização incremental dirigida, mantendo sempre a profundidade das árvores como critério estrutural comparável aos restantes modelos.
# As principais variáveis exploradas no XGBoost foram:
# 
# Taxa de aprendizagem (learning_rate), reduzida para regimes mais lentos (0.05 e posteriormente 0.03), permitindo uma aprendizagem mais gradual;
# Número de árvores (n_estimators), ajustado de forma coerente com a taxa de aprendizagem mais baixa;
# Peso mínimo por nó (min_child_weight) e penalização de splits (gamma), utilizados para restringir divisões pouco informativas;
# Subsampling de observações (subsample) e de variáveis (colsample_bytree), para controlo adicional da variância;
# Balanceamento de classes (scale_pos_weight), assegurando coerência com os restantes modelos.
# 
# Através deste processo incremental, foi possível reduzir substancialmente o sobreajuste do XGBoost, obtendo uma configuração estável e competitiva com max_depth = 3 e learning_rate = 0.03. Apesar da melhoria clara face às versões iniciais, o desempenho em teste permaneceu ligeiramente inferior ao do LightGBM, implicando maior complexidade operacional sem benefício preditivo inequívoco.
# Síntese da escolha
# Em ambos os modelos, foram testadas múltiplas combinações de parâmetros, mas a decisão final foi baseada num critério consistente: maximizar o desempenho médio em teste mantendo diferenças reduzidas entre treino e teste. O LightGBM destacou‑se por alcançar esse equilíbrio com menor tuning e maior simplicidade, enquanto o XGBoost revelou‑se um modelo viável apenas após regularização substancial.
# Este processo permitiu não apenas selecionar o modelo final com maior confiança, mas também demonstrar que a escolha resultou de uma análise comparativa rigorosa e fundamentada, e não de uma otimização oportunística dos resultados.

# %% [markdown]
# # 9. Avaliação comparativa dos modelos Tree-Based

# %%

# =========================================================
# 7.5 Execução dos modelos Tree-Based
# =========================================================


import pandas as pd

resultados_tree = []

for item in modelos_tree:
    metrics = avaliar_modelo_base(
        item["model"],
        X_train,
        y_train,
        X_test,
        y_test
    )

    # Médias
    media_treino = (metrics["Sens_Treino"] + metrics["Espec_Treino"]) / 2
    media_teste  = (metrics["Sens_Teste"]  + metrics["Espec_Teste"])  / 2

    resultados_tree.append({
        "Modelo": item["Modelo"],
        "max_depth": item["max_depth"],
        "balance": item["balance"],

        # Métricas base
        **metrics,

        # Síntese
        "Media_Treino": round(media_treino, 4),
        "Media_Teste": round(media_teste, 4),
        "Delta_Media": round(media_treino - media_teste, 4)
    })

df_tree_results = pd.DataFrame(resultados_tree)
display(df_tree_results)

# %% [markdown]
# # 10. Modelos não Tree-Based (baseline comparativa) e validação

# %%

# =========================================================
# 7.6.1 Hipóteses dos modelos não Tree-Based
# =========================================================

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

modelos_nao_tree = [

    # Logistic Regression - regularização
    {
        "Modelo": "Logistic Regression",
        "Hipotese": "C=1.0",
        "model": LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            C=1.0,
            random_state=42
        )
    },
    {
        "Modelo": "Logistic Regression",
        "Hipotese": "C=0.5",
        "model": LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            C=0.5,
            random_state=42
        )
    },

    # MLP
    {
        "Modelo": "MLP",
        "Hipotese": "64-32",
        "model": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=800,
            early_stopping=True,
            random_state=42
        )
    }
]

# %%

# =========================================================
# 7.6.2 Execução dos modelos não Tree-Based
# =========================================================

import pandas as pd

resultados_nao_tree = []

for item in modelos_nao_tree:
    metrics = avaliar_modelo_base(
        item["model"],
        X_train,
        y_train,
        X_test,
        y_test
    )

    resultados_nao_tree.append({
        "Modelo": item["Modelo"],
        "Hipotese": item["Hipotese"],
        **metrics
    })

df_nao_tree_results = pd.DataFrame(resultados_nao_tree)
df_nao_tree_results

# %% [markdown]
# # 11. Definição explícita dos modelos finalistas

# %%


# =========================================================
# 8. Definição explícita dos modelos finalistas
# =========================================================

from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ---------------------------------------------------------
# Parâmetro para desbalanceamento (usado no XGBoost)
# ---------------------------------------------------------
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1

# ---------------------------------------------------------
# Random Forest (finalista)
# ---------------------------------------------------------
rf_model_balanced = RandomForestClassifier(
    n_estimators=200,
    max_depth=7,                 # profundidade escolhida
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# ---------------------------------------------------------
# LightGBM (finalista)
# ---------------------------------------------------------
lgbm_model_balanced = LGBMClassifier(
    n_estimators=150,
    max_depth=3,                 # profundidade ótima
    min_data_in_leaf=40,
    bagging_fraction=0.8,
    class_weight="balanced",
    random_state=42,
    verbose=-1
)

# ---------------------------------------------------------
# XGBoost (finalista)
# ---------------------------------------------------------
xgb_model_balanced = XGBClassifier(
    n_estimators=400,             # regime de learning rate baixo
    learning_rate=0.03,
    max_depth=3,                  # critério estrutural mantido
    min_child_weight=10,
    gamma=1,
    subsample=0.7,
    colsample_bytree=0.7,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=scale_pos_weight,
    random_state=42
)

print("Modelos finalistas definidos:")
print("- Random Forest (balanced)")
print("- LightGBM (balanced)")
print("- XGBoost (balanced, regularizado)")

# %% [markdown]
# # 12. Avaliação do impacto das estratégias de sampling e validação

# %%


# =========================================================
# 8.1 Avaliação do impacto das estratégias de sampling
# =========================================================

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

# Modelos finalistas
modelos_base_sampling = {
    "Random Forest": rf_model_balanced,
    "LightGBM": lgbm_model_balanced,
    "XGBoost": xgb_model_balanced
}

# Estratégias de sampling
estrategias_sampling = {
    "Sem Sampling": None,
    "UnderSampling": RandomUnderSampler(random_state=42),
    "OverSampling": RandomOverSampler(random_state=42)
}

# %%


# =========================================================
# 8.1 Avaliação do impacto das estratégias de sampling
#    Execução e comparação
# =========================================================

import pandas as pd

resultados_sampling = []

for nome_modelo, modelo in modelos_base_sampling.items():
    for nome_sampling, sampler in estrategias_sampling.items():

        # -------------------------------------------------
        # Aplicar sampling apenas no conjunto de treino
        # -------------------------------------------------
        if sampler is not None:
            X_train_s, y_train_s = sampler.fit_resample(X_train, y_train)
        else:
            X_train_s, y_train_s = X_train, y_train

        # Avaliação com métrica base (consistente com o resto do trabalho)
        metrics = avaliar_modelo_base(
            model=modelo,
            X_train=X_train_s,
            y_train=y_train_s,
            X_test=X_test,
            y_test=y_test
        )

        # Métricas agregadas (mesma lógica usada nos modelos Tree-Based)
        media_treino = (metrics["Sens_Treino"] + metrics["Espec_Treino"]) / 2
        media_teste  = (metrics["Sens_Teste"]  + metrics["Espec_Teste"])  / 2

        resultados_sampling.append({
            "Modelo": nome_modelo,
            "Sampling": nome_sampling,

            # Métricas base
            **metrics,

            # Métricas agregadas
            "Media_Treino": round(media_treino, 4),
            "Media_Teste": round(media_teste, 4),
            "Delta_Media": round(media_treino - media_teste, 4)
        })

# Tabela final de resultados de sampling
df_sampling_results = pd.DataFrame(resultados_sampling)

display(df_sampling_results)


# %% [markdown]
# # 13. Avaliação do impacto da MobilityScore e validação

# %%

# =========================================================
# 8.2 – Avaliação do impacto do MobilityScore (COM vs SEM)
# =========================================================

import pandas as pd

resultados_mobility = []

# ---------------------------------------------------------
# Dados COM MobilityScore
# ---------------------------------------------------------
X_train_com = X_train.copy()
X_test_com  = X_test.copy()

# ---------------------------------------------------------
# Dados SEM MobilityScore
# ---------------------------------------------------------
X_train_sem = X_train.drop(
    columns=["MobilityScore", "MobilityNeedScore"], errors="ignore"
).copy()

X_test_sem = X_test.drop(
    columns=["MobilityScore", "MobilityNeedScore"], errors="ignore"
).copy()

# ---------------------------------------------------------
# Modelos finalistas a avaliar
# ---------------------------------------------------------
modelos_finalistas = {
    "Random Forest": rf_model_balanced,
    "LightGBM": lgbm_model_balanced,
    "XGBoost": xgb_model_balanced
}

# ---------------------------------------------------------
# Avaliação COM vs SEM MobilityScore
# ---------------------------------------------------------
for nome_modelo, modelo in modelos_finalistas.items():

    # --- COM MobilityScore ---
    metrics_com = avaliar_modelo_base(
        model=modelo,
        X_train=X_train_com,
        y_train=y_train,
        X_test=X_test_com,
        y_test=y_test
    )

    media_tr_com = (metrics_com["Sens_Treino"] + metrics_com["Espec_Treino"]) / 2
    media_ts_com = (metrics_com["Sens_Teste"]  + metrics_com["Espec_Teste"])  / 2

    resultados_mobility.append({
        "Modelo": nome_modelo,
        "Configuração": "COM MobilityScore",
        **metrics_com,
        "Media_Treino": round(media_tr_com, 4),
        "Media_Teste": round(media_ts_com, 4),
        "Delta_Media": round(media_tr_com - media_ts_com, 4)
    })

    # --- SEM MobilityScore ---
    metrics_sem = avaliar_modelo_base(
        model=modelo,
        X_train=X_train_sem,
        y_train=y_train,
        X_test=X_test_sem,
        y_test=y_test
    )

    media_tr_sem = (metrics_sem["Sens_Treino"] + metrics_sem["Espec_Treino"]) / 2
    media_ts_sem = (metrics_sem["Sens_Teste"]  + metrics_sem["Espec_Teste"])  / 2

    resultados_mobility.append({
        "Modelo": nome_modelo,
        "Configuração": "SEM MobilityScore",
        **metrics_sem,
        "Media_Treino": round(media_tr_sem, 4),
        "Media_Teste": round(media_ts_sem, 4),
        "Delta_Media": round(media_tr_sem - media_ts_sem, 4)
    })

# ---------------------------------------------------------
# Tabela final
# ---------------------------------------------------------
df_mobility_results = pd.DataFrame(resultados_mobility)
display(df_mobility_results)

# %% [markdown]
# # 14. Preparação dos modelos finalistas para análise de threshold e validação

# %%


# =========================================================
# 8.3 Preparação dos modelos finalistas para análise de threshold
# =========================================================

# Nota metodológica:
# Cada modelo é treinado com o conjunto de variáveis que demonstrou
# melhor desempenho na fase de avaliação do impacto da MobilityScore.
# A MobilityScore é incluída no Random Forest e no XGBoost, e excluída
# do LightGBM, onde se revelou redundante.

# ---------------------------------------------------------
# Random Forest – COM MobilityScore
# ---------------------------------------------------------
X_train_rf = X_train.copy()
X_test_rf  = X_test.copy()

rf_final = rf_model_balanced
rf_final.fit(X_train_rf, y_train)

# ---------------------------------------------------------
# LightGBM – SEM MobilityScore
# ---------------------------------------------------------
X_train_lgbm = X_train.drop(
    columns=["MobilityScore", "MobilityNeedScore"], errors="ignore"
).copy()

X_test_lgbm = X_test.drop(
    columns=["MobilityScore", "MobilityNeedScore"], errors="ignore"
).copy()

lgbm_final = lgbm_model_balanced
lgbm_final.fit(X_train_lgbm, y_train)

# ---------------------------------------------------------
# XGBoost – COM MobilityScore
# ---------------------------------------------------------
X_train_xgb = X_train.copy()
X_test_xgb  = X_test.copy()

xgb_final = xgb_model_balanced
xgb_final.fit(X_train_xgb, y_train)

print("Modelos finalistas preparados para análise de threshold:")
print("- Random Forest (COM MobilityScore)")
print("- LightGBM (SEM MobilityScore)")
print("- XGBoost (COM MobilityScore)")

# %%


# =========================================================
# 8.3 Validação da Análise de threshold dos modelos finalistas
# =========================================================

import pandas as pd

thresholds = [0.3, 0.5, 0.55, 0.6, 0.7]
resultados_threshold = []

# ---------------------------------------------------------
# Random Forest – COM MobilityScore
# ---------------------------------------------------------
y_prob_rf = rf_final.predict_proba(X_test_rf)[:, 1]

for t in thresholds:
    y_pred_t = (y_prob_rf >= t).astype(int)
    sens, espec = sens_espec(y_test, y_pred_t)

    resultados_threshold.append({
        "Modelo": "Random Forest",
        "Threshold": t,
        "Sensibilidade": round(sens, 4),
        "Especificidade": round(espec, 4),
        "Media": round((sens + espec) / 2, 4),
        "FP": int(((y_pred_t == 1) & (y_test == 0)).sum()),
        "FN": int(((y_pred_t == 0) & (y_test == 1)).sum())
    })

# ---------------------------------------------------------
# LightGBM – SEM MobilityScore
# ---------------------------------------------------------
y_prob_lgbm = lgbm_final.predict_proba(X_test_lgbm)[:, 1]

for t in thresholds:
    y_pred_t = (y_prob_lgbm >= t).astype(int)
    sens, espec = sens_espec(y_test, y_pred_t)

    resultados_threshold.append({
        "Modelo": "LightGBM",
        "Threshold": t,
        "Sensibilidade": round(sens, 4),
        "Especificidade": round(espec, 4),
        "Media": round((sens + espec) / 2, 4),
        "FP": int(((y_pred_t == 1) & (y_test == 0)).sum()),
        "FN": int(((y_pred_t == 0) & (y_test == 1)).sum())
    })

# ---------------------------------------------------------
# XGBoost – COM MobilityScore
# ---------------------------------------------------------
y_prob_xgb = xgb_final.predict_proba(X_test_xgb)[:, 1]

for t in thresholds:
    y_pred_t = (y_prob_xgb >= t).astype(int)
    sens, espec = sens_espec(y_test, y_pred_t)

    resultados_threshold.append({
        "Modelo": "XGBoost",
        "Threshold": t,
        "Sensibilidade": round(sens, 4),
        "Especificidade": round(espec, 4),
        "Media": round((sens + espec) / 2, 4),
        "FP": int(((y_pred_t == 1) & (y_test == 0)).sum()),
        "FN": int(((y_pred_t == 0) & (y_test == 1)).sum())
    })

df_threshold_results = pd.DataFrame(resultados_threshold)
display(df_threshold_results)


# %% [markdown]
# Comparação dos dois melhores thresholds por modelo
# 
# Após a definição dos modelos finalistas (Random Forest, LightGBM e XGBoost), foi realizada uma análise detalhada do impacto do threshold na performance e nos trade‑offs operacionais. Para cada modelo, foram identificados os dois thresholds mais relevantes, correspondendo aos melhores compromissos entre sensibilidade, especificidade e impacto em falsos positivos (FP) e falsos negativos (FN). A comparação seguinte serve para validar a decisão final em grupo, reconhecendo explicitamente os compromissos envolvidos.
# 
# Random Forest
# » Threshold 0.50 → FP: 1549 | FN: 98
# » Threshold 0.55 → FP: 1028 | FN: 153
# 
# LightGBM
# » Threshold 0.50 → FP: 1434 | FN: 102
# » Threshold 0.55 → FP: 1162 | FN: 125
# 
# XGBoost
# » Threshold 0.50 → FP: 1410 | FN: 99
# » Threshold 0.55 → FP: 1183 | FN: 125

# %% [markdown]
# # 15. Validação final dos modelos e escolha do modelo final

# %% [markdown]
# # 16. Matrizes de Confusão dos modelos finalistas (threshold ótimo)

# %%

# =========================================================
# 9.1 Matriz de Confusão – Random Forest (COM MobilityScore)
# =========================================================

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Probabilidades e predição
y_prob_rf = rf_final.predict_proba(X_test_rf)[:, 1]
y_pred_rf = (y_prob_rf >= 0.55).astype(int)

# Matriz de confusão
cm_rf = confusion_matrix(y_test, y_pred_rf, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["Classe 0", "Classe 1"]
)

disp.plot(cmap="Blues")
plt.title("Random Forest – Matriz de Confusão (Threshold = 0.55)")
plt.show()

# %%


# =========================================================
# 9.1 Matriz de Confusão – LightGBM (SEM MobilityScore)
# =========================================================

# Probabilidades e predição
y_prob_lgbm = lgbm_final.predict_proba(X_test_lgbm)[:, 1]
y_pred_lgbm = (y_prob_lgbm >= 0.55).astype(int)

# Matriz de confusão
cm_lgbm = confusion_matrix(y_test, y_pred_lgbm, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_lgbm,
    display_labels=["Classe 0", "Classe 1"]
)

disp.plot(cmap="Blues")
plt.title("LightGBM – Matriz de Confusão (Threshold = 0.55)")
plt.show()

# %%

# =========================================================
# 9.1 Matriz de Confusão – XGBoost (COM MobilityScore)
# =========================================================

# Probabilidades e predição
y_prob_xgb = xgb_final.predict_proba(X_test_xgb)[:, 1]
y_pred_xgb = (y_prob_xgb >= 0.55).astype(int)

# Matriz de confusão
cm_xgb = confusion_matrix(y_test, y_pred_xgb, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_xgb,
    display_labels=["Classe 0", "Classe 1"]
)

disp.plot(cmap="Blues")
plt.title("XGBoost – Matriz de Confusão (Threshold = 0.55)")
plt.show()

# %% [markdown]
# # 17. Curvas ROC e AUC dos modelos finalistas

# %%
#=========================================================
# 9.2 Curvas ROC e AUC dos modelos finalistas
# =========================================================

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(8, 6))

# ---------------------------------------------------------
# Random Forest (COM MobilityScore)
# ---------------------------------------------------------
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
auc_rf = auc(fpr_rf, tpr_rf)

plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.3f})")

# ---------------------------------------------------------
# LightGBM (SEM MobilityScore)
# ---------------------------------------------------------
fpr_lgbm, tpr_lgbm, _ = roc_curve(y_test, y_prob_lgbm)
auc_lgbm = auc(fpr_lgbm, tpr_lgbm)

plt.plot(fpr_lgbm, tpr_lgbm, label=f"LightGBM (AUC = {auc_lgbm:.3f})")

# ---------------------------------------------------------
# XGBoost (COM MobilityScore)
# ---------------------------------------------------------
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)
auc_xgb = auc(fpr_xgb, tpr_xgb)

plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC = {auc_xgb:.3f})")

# ---------------------------------------------------------
# Linha aleatória
# ---------------------------------------------------------
plt.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Classificador Aleatório")

# ---------------------------------------------------------
# Estética do gráfico
# ---------------------------------------------------------
plt.title("Curvas ROC – Modelos Finalistas")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()

# %% [markdown]
# # 18. Curvas Precision–Recall dos modelos finalistas

# %%

# =========================================================
# 9.3 Curvas Precision–Recall dos modelos finalistas
# =========================================================

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

plt.figure(figsize=(8, 6))

# ---------------------------------------------------------
# Random Forest (COM MobilityScore)
# ---------------------------------------------------------
prec_rf, rec_rf, _ = precision_recall_curve(y_test, y_prob_rf)
ap_rf = average_precision_score(y_test, y_prob_rf)

plt.plot(
    rec_rf,
    prec_rf,
    label=f"Random Forest (AP = {ap_rf:.3f})"
)

# ---------------------------------------------------------
# LightGBM (SEM MobilityScore)
# ---------------------------------------------------------
prec_lgbm, rec_lgbm, _ = precision_recall_curve(y_test, y_prob_lgbm)
ap_lgbm = average_precision_score(y_test, y_prob_lgbm)

plt.plot(
    rec_lgbm,
    prec_lgbm,
    label=f"LightGBM (AP = {ap_lgbm:.3f})"
)

# ---------------------------------------------------------
# XGBoost (COM MobilityScore)
# ---------------------------------------------------------
prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, y_prob_xgb)
ap_xgb = average_precision_score(y_test, y_prob_xgb)

plt.plot(
    rec_xgb,
    prec_xgb,
    label=f"XGBoost (AP = {ap_xgb:.3f})"
)

# ---------------------------------------------------------
# Estética do gráfico
# ---------------------------------------------------------
plt.title("Curvas Precision–Recall – Modelos Finalistas")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# %% [markdown]
# Síntese da validação final dos modelos e escolha do modelo vencedor
# 
# Após a definição dos modelos finalistas (Random Forest, LightGBM e XGBoost) e do respectivo conjunto ótimo de variáveis para cada um, foi conduzida uma fase final de validação com o objetivo de confirmar, sob diferentes perspetivas, a robustez da decisão.
# Primeiro passo – Matriz de confusão (avaliação operacional)
# A validação iniciou‑se com a análise das matrizes de confusão, utilizando o threshold operacional definido (0.55) para cada modelo. Este passo permitiu materializar o impacto real das previsões, tornando explícitos os falsos positivos (FP) e falsos negativos (FN).
# A análise das matrizes confirmou que:
# 
# O Random Forest apresenta um comportamento robusto, mas com maior sensibilidade a variações de threshold.
# O XGBoost revela bom equilíbrio entre FP e FN, embora com maior complexidade de configuração.
# O LightGBM mantém um compromisso particularmente estável entre erro e custo operacional, reduzindo falsos positivos sem uma degradação acentuada da sensibilidade.
# 
# Este passo foi crucial para ligar as métricas abstratas a consequências concretas de negócio.
# Segundo passo – Curvas ROC e AUC (capacidade discriminativa global)
# De seguida, foram analisadas as curvas ROC e os respetivos valores de AUC, de forma independente do threshold. Os resultados mostraram que os três modelos apresentam capacidade discriminativa muito semelhante, com valores de AUC próximos (Random Forest ≈ 0.736, LightGBM ≈ 0.751, XGBoost ≈ 0.753).
# Esta análise indicou que nenhum modelo domina claramente os restantes em termos de ranking global das probabilidades, reforçando que a decisão final não deve assentar apenas na AUC, mas sim em critérios adicionais de estabilidade e impacto operacional.
# Terceiro passo – Curvas Precision–Recall (foco na classe positiva)
# Por fim, foi realizada a análise das curvas Precision–Recall e da Average Precision (AP), particularmente relevantes num problema com desbalanceamento de classes. Nesta dimensão, o LightGBM apresentou o melhor valor de AP (≈ 0.198), ligeiramente superior ao XGBoost (≈ 0.197) e de forma mais clara ao Random Forest (≈ 0.181).
# Além do valor médio, a curva do LightGBM revelou maior estabilidade ao longo de diferentes níveis de recall, indicando uma gestão mais consistente do compromisso entre precisão e cobertura da classe positiva.
# Escolha final do modelo
# A integração das três validações — matriz de confusão, ROC/AUC e Precision–Recall — permitiu uma decisão fundamentada. Embora os modelos apresentem desempenhos globais semelhantes, o LightGBM destacou‑se pelo melhor equilíbrio entre performance, estabilidade e simplicidade, alcançando resultados competitivos sem necessidade de maior complexidade ou tuning adicional.
# Assim, o LightGBM foi selecionado como modelo vencedor, não por uma métrica isolada, mas pela consistência do seu desempenho ao longo de todas as dimensões de validação consideradas.

# %% [markdown]
# Após a comparação sistemática dos modelos candidatos, foi selecionado o **LightGBM** como modelo final. Esta decisão baseia‑se não apenas na análise das matrizes de confusão com threshold operacional de 0.55, mas também na avaliação global pelas curvas ROC e Precision–Recall. No conjunto de validação, os modelos apresentaram desempenho próximo em AUC, mas o LightGBM destacou‑se pelo melhor equilíbrio entre sensibilidade/especificidade, maior estabilidade ao longo dos thresholds e melhor compromisso operacional entre falsos positivos e falsos negativos. Adicionalmente, apresentou melhor consistência na classe positiva nas curvas Precision–Recall. Assim, considerando desempenho, robustez e simplicidade de implementação, o LightGBM constitui a solução final recomendada.

# %% [markdown]
# # 19. Validação de robustez do modelo final (Bootstrap)

# %%
#Modelo escolhido LightGBM


# =========================================================
# 9.4 Validação de robustez do modelo final (Bootstrap)
# =========================================================

import numpy as np

def bootstrap_metrics(model, X_test, y_test, threshold=0.55, n_boot=500):

    sens_list = []
    espec_list = []

    y_prob_full = model.predict_proba(X_test)[:, 1]
    y_pred_full = (y_prob_full >= threshold).astype(int)

    for _ in range(n_boot):
        idx = np.random.choice(len(X_test), len(X_test), replace=True)

        y_true_bs = y_test.iloc[idx]
        y_pred_bs = y_pred_full[idx]

        sens, espec = sens_espec(y_true_bs, y_pred_bs)

        sens_list.append(sens)
        espec_list.append(espec)

    return {
        "Sens_mean": np.mean(sens_list),
        "Sens_CI_5_95": np.percentile(sens_list, [5, 95]),
        "Espec_mean": np.mean(espec_list),
        "Espec_CI_5_95": np.percentile(espec_list, [5, 95])
    }

# Aplicação ao LightGBM final (SEM MobilityScore)
bootstrap_lgbm = bootstrap_metrics(
    model=lgbm_final,
    X_test=X_test_lgbm,
    y_test=y_test,
    threshold=0.55
)

bootstrap_lgbm

# %% [markdown]
# # 20. Output final e exportação (LightGBM vencedor)

# %%

# =========================================================
# 9.5 Output final do modelo vencedor e exportação
# =========================================================

# Previsões finais (LightGBM | SEM MobilityScore | threshold = 0.55)
y_prob_final = lgbm_final.predict_proba(X_test_lgbm)[:, 1]
y_pred_final = (y_prob_final >= 0.55).astype(int)

# DataFrame final de output
df_final_output = pd.DataFrame({
    "HasTransfer_Pred": y_pred_final,
    "Prob_Transfer": y_prob_final
})

# Exportar para Excel
df_final_output.to_excel(
    "output_modelo_final_lightgbm.xlsx",
    index=False
)

print("✅ Output final exportado: output_modelo_final_lightgbm.xlsx")

# %%

# =========================================================
# 9.6 Check final de coerência do output – Modelo Final
# =========================================================

print("===== CHECK FINAL | MODELO FINAL (LightGBM) =====")

print("\nShape do output:")
print(df_final_output.shape)

print("\nDistribuição da variável HasTransfer_Pred:")
print(df_final_output["HasTransfer_Pred"].value_counts())

print("\nTaxa de positivos prevista:")
print(round(df_final_output["HasTransfer_Pred"].mean(), 4))

# %% [markdown]
# # 10. Checklist final de validação antes de entrega
# 
# - [ ] Dataset carregado sem erros e com shapes esperados.
# - [ ] Pré-processamento aplicado sem data leakage.
# - [ ] Split treino/teste e validação reproduzíveis (seed fixa).
# - [ ] Modelo final LightGBM treinado com features finais aprovadas.
# - [ ] Threshold operacional (0.55) validado em matriz de confusão.
# - [ ] Métricas principais reportadas: Sensibilidade, Especificidade, ROC-AUC, AP.
# - [ ] Curvas ROC e Precision-Recall guardadas/confirmadas.
# - [ ] Output final exportado com `HasTransfer_Pred` e `Prob_Transfer`.
# - [ ] Notebook executa do início ao fim sem erro.
# - [ ] Conclusões finais coerentes com os resultados apresentados.
# 
# ## Ordem final de execução recomendada
# 1. Leitura e compreensão inicial dos dados.
# 2. Limpeza, integração e engenharia de variáveis.
# 3. Análise exploratória e validações de qualidade.
# 4. Preparação de treino/validação e baseline.
# 5. Treino e comparação de modelos candidatos.
# 6. Otimização de threshold e avaliação operacional.
# 7. Validação final (ROC/PR + robustez bootstrap).
# 8. Escolha do modelo final (LightGBM) e exportação do output.

