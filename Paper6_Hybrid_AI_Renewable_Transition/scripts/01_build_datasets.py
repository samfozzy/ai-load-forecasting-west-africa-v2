"""
Data ingestion & harmonisation pipeline
----------------------------------------
Builds two analysis-ready datasets from the 17 raw Our World in Data (OWID)
renewable-energy CSVs:

  1. GLOBAL_ANNUAL   -> World aggregate, 1965-2021, wide format (the primary
                        time-series used for the univariate/hybrid AI
                        forecasting comparison in Section 4).
  2. COUNTRY_PANEL    -> country x year panel (214 countries, 1965-2022) used
                        for the cross-sectional-time-series machine-learning
                        task (feature importance / driver analysis, Section 5).

All monetary/energy units are kept in their native OWID units:
  - generation: TWh
  - capacity (wind, solar): GW
  - capacity (geothermal): MW
  - shares: % (of primary energy or of electricity)
"""
import pandas as pd
import numpy as np
import os

RAW = "/home/claude/work/data"
OUT = "/home/claude/work/processed"
os.makedirs(OUT, exist_ok=True)

def load(fname):
    return pd.read_csv(os.path.join(RAW, fname))

files = {
    "share_primary":        "01 renewable-share-energy.csv",
    "modern_cons":          "02 modern-renewable-energy-consumption.csv",
    "modern_prod":          "03 modern-renewable-prod.csv",
    "share_elec_ren":       "04 share-electricity-renewables.csv",
    "hydro_cons":           "05 hydropower-consumption.csv",
    "hydro_share_primary":  "06 hydro-share-energy.csv",
    "share_elec_hydro":     "07 share-electricity-hydro.csv",
    "wind_gen":             "08 wind-generation.csv",
    "wind_capacity":        "09 cumulative-installed-wind-energy-capacity-gigawatts.csv",
    "wind_share_primary":   "10 wind-share-energy.csv",
    "share_elec_wind":      "11 share-electricity-wind.csv",
    "solar_cons":           "12 solar-energy-consumption.csv",
    "solar_capacity":       "13 installed-solar-PV-capacity.csv",
    "solar_share_primary":  "14 solar-share-energy.csv",
    "share_elec_solar":     "15 share-electricity-solar.csv",
    "biofuel_prod":         "16 biofuel-production.csv",
    "geothermal_capacity":  "17 installed-geothermal-capacity.csv",
}

dfs = {k: load(v) for k, v in files.items()}

# ---------------------------------------------------------------------------
# 1. GLOBAL ANNUAL SERIES  (Entity == 'World')
# ---------------------------------------------------------------------------
rename_map = {
    "share_primary":       {"Renewables (% equivalent primary energy)": "renew_share_primary_energy_pct"},
    "share_elec_ren":      {"Renewables (% electricity)": "renew_share_electricity_pct"},
    "modern_prod":         {"Electricity from wind (TWh)": "wind_gen_twh",
                             "Electricity from hydro (TWh)": "hydro_gen_twh",
                             "Electricity from solar (TWh)": "solar_gen_twh",
                             "Other renewables including bioenergy (TWh)": "other_ren_gen_twh"},
    "share_elec_hydro":    {"Hydro (% electricity)": "hydro_share_electricity_pct"},
    "share_elec_wind":     {"Wind (% electricity)": "wind_share_electricity_pct"},
    "share_elec_solar":    {"Solar (% electricity)": "solar_share_electricity_pct"},
    "wind_capacity":       {"Wind Capacity": "wind_capacity_gw"},
    "solar_capacity":      {"Solar Capacity": "solar_capacity_gw"},
    "geothermal_capacity": {"Geothermal Capacity": "geothermal_capacity_mw"},
    "biofuel_prod":        {"Biofuels Production - TWh - Total": "biofuel_prod_twh"},
    "hydro_share_primary": {"Hydro (% equivalent primary energy)": "hydro_share_primary_energy_pct"},
    "wind_share_primary":  {"Wind (% equivalent primary energy)": "wind_share_primary_energy_pct"},
    "solar_share_primary": {"Solar (% equivalent primary energy)": "solar_share_primary_energy_pct"},
}

global_df = pd.DataFrame({"Year": range(1965, 2022)})

for key, cols in rename_map.items():
    d = dfs[key]
    d = d[d["Entity"] == "World"][["Year"] + list(cols.keys())].rename(columns=cols)
    global_df = global_df.merge(d, on="Year", how="left")

global_df = global_df.sort_values("Year").reset_index(drop=True)
global_df.to_csv(os.path.join(OUT, "global_annual.csv"), index=False)

print("GLOBAL_ANNUAL shape:", global_df.shape)
print(global_df.tail(8).to_string())
print("\nMissing values per column:\n", global_df.isna().sum())

# ---------------------------------------------------------------------------
# 2. COUNTRY PANEL  (real countries only, excludes continents/income groups/World/USSR)
# ---------------------------------------------------------------------------
def real_countries(df):
    return df[df["Code"].notna() & ~df["Code"].astype(str).str.startswith("OWID")]

prod = real_countries(dfs["modern_prod"])[
    ["Entity", "Code", "Year", "Electricity from wind (TWh)", "Electricity from hydro (TWh)",
     "Electricity from solar (TWh)", "Other renewables including bioenergy (TWh)"]
].rename(columns={
    "Electricity from wind (TWh)": "wind_gen_twh",
    "Electricity from hydro (TWh)": "hydro_gen_twh",
    "Electricity from solar (TWh)": "solar_gen_twh",
    "Other renewables including bioenergy (TWh)": "other_ren_gen_twh",
})

share_elec = real_countries(dfs["share_elec_ren"])[["Entity", "Code", "Year", "Renewables (% electricity)"]].rename(
    columns={"Renewables (% electricity)": "renew_share_electricity_pct"})

share_primary = real_countries(dfs["share_primary"])[["Entity", "Code", "Year", "Renewables (% equivalent primary energy)"]].rename(
    columns={"Renewables (% equivalent primary energy)": "renew_share_primary_energy_pct"})

panel = prod.merge(share_elec, on=["Entity", "Code", "Year"], how="left")
panel = panel.merge(share_primary, on=["Entity", "Code", "Year"], how="left")

panel = panel.sort_values(["Entity", "Year"]).reset_index(drop=True)
panel.to_csv(os.path.join(OUT, "country_panel.csv"), index=False)

print("\nCOUNTRY_PANEL shape:", panel.shape)
print("Countries:", panel["Entity"].nunique(), "| Years:", panel["Year"].min(), "-", panel["Year"].max())
print(panel.head(3).to_string())
