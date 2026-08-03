"""
Data generator for zero-/few-shot load forecasting under data scarcity.

Two datasets are produced:

1. SOURCE CORPUS: 16 synthetic grids, each with two years of hourly load,
   spanning a deliberately diverse range of climate zones (latitude 5 to 45
   degrees, governing cooling/heating degree-day sensitivity), sectoral mix
   (industrial share 0.15 to 0.65, governing weekday/weekend contrast), and
   scale (peak demand 150 to 6,000 MW). This stands in for the large,
   heterogeneous pretraining corpus real time-series foundation models such
   as Chronos and TimesFM are trained on; no public multi-country hourly
   load corpus of that scale is accessible from this environment, so a
   synthetic but structurally diverse corpus is used instead, exactly as
   ForecastPFN (Dooley et al., 2023) demonstrates is a legitimate strategy
   for training a time-series foundation model from synthetic data alone.

2. TARGET DOMAIN: Ghana's national grid, the case study this paper's
   zero-/few-shot evaluation is built around. No public hourly load history
   is accessible for Ghana's grid from this environment, so the target
   domain's hourly SHAPE is synthesized, but every parameter governing its
   scale, growth trajectory, and sectoral composition is drawn directly
   from Ghana Energy Commission and GRIDCo published statistics: system
   peak demand of 3,952 MW (actual, 19 December 2024), 4,338 MW (2025
   Electricity Supply Plan projection, +9.8%), and a 2026 base-case
   projection of approximately 4,642 MW (+7.0% per the 2026 Energy
   Outlook); annual electricity consumption of 25,269 GWh (2024 actual),
   28,339 GWh (2025 projected), 28,992 GWh (2026 estimated); and a 2024
   sectoral consumption split of residential 41.4%, industrial 42.3%,
   service 16.0%, agriculture 0.2%, transport 0.1%.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(23)
HOURS_PER_YEAR = 365 * 24


def solar_position(n_day, hour_frac, lat):
    decl = np.radians(23.45) * np.sin(np.radians(360 * (284 + n_day) / 365))
    hour_angle = np.radians(15 * (hour_frac - 12.0))
    phi = np.radians(lat)
    sin_alt = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return np.maximum(np.arcsin(np.clip(sin_alt, -1, 1)), 0.0)


def make_grid_series(n_years, lat, peak_mw, load_factor, industrial_share, temp_sensitivity,
                      noise_level, seed, growth_rate=0.0, start_year=2023):
    rng = np.random.default_rng(seed)
    hours = n_years * HOURS_PER_YEAR
    t0 = pd.Timestamp(f"{start_year}-01-01 00:00")
    idx = pd.date_range(t0, periods=hours, freq="h")
    n_day = idx.dayofyear.values.astype(float)
    hour_frac = idx.hour.values.astype(float)
    dow = idx.dayofweek.values
    year_frac = (idx.year.values - start_year) + n_day / 365.0

    seasonal_amp = 3.0 + 0.35 * lat
    t_seasonal = 22.0 - 0.25 * lat + seasonal_amp * np.cos(2 * np.pi * (n_day - 200) / 365)
    t_diurnal = 6.0 * np.sin(np.radians(15 * (hour_frac - 9)))
    t_amb = t_seasonal + t_diurnal + rng.normal(0, 1.2, hours)

    cooling = np.clip(t_amb - 24, 0, None) * temp_sensitivity
    heating = np.clip(12 - t_amb, 0, None) * (temp_sensitivity * 0.4 if lat > 25 else 0.0)
    temp_load = cooling + heating

    morning = np.exp(-0.5 * ((hour_frac - 9) / 2.5) ** 2)
    evening = np.exp(-0.5 * ((hour_frac - 19) / 2.8) ** 2)
    daytime_industrial = industrial_share * np.exp(-0.5 * ((hour_frac - 13) / 4.5) ** 2)
    is_weekend = (dow >= 5).astype(float)
    weekend_derate = 1.0 - 0.35 * industrial_share * is_weekend

    diurnal_shape = 0.45 + 0.28 * morning + 0.30 * evening + 0.5 * daytime_industrial
    diurnal_shape = diurnal_shape * weekend_derate

    growth = (1 + growth_rate) ** year_frac

    base = peak_mw * load_factor
    load_raw = base * diurnal_shape * growth
    load_raw = load_raw + temp_load * peak_mw / 200.0
    # Calibration step: rescale so the FIRST YEAR's annual mean matches the
    # intended load_factor x peak_mw target exactly, the same documented-
    # constant calibration approach used for the PV and irrigation physics
    # throughout this pipeline (Papers 1-3), since the diurnal-shape and
    # temperature-load functions' own mean does not equal the nominal
    # load_factor input by construction.
    first_year_mask = year_frac < 1.0
    achieved_mean_yr1 = load_raw[first_year_mask].mean()
    target_mean = peak_mw * load_factor
    calib_k = target_mean / achieved_mean_yr1
    load = load_raw * calib_k
    load = load * (1 + rng.normal(0, noise_level, hours))
    load = np.clip(load, 0.05 * peak_mw, None)

    df = pd.DataFrame({
        "timestamp": idx, "load_mw": load, "t_amb_c": t_amb,
        "hour": hour_frac.astype(int), "dow": dow, "month": idx.month.values,
        "doy": n_day.astype(int), "is_weekend": is_weekend.astype(int),
    })
    return df


def build_source_corpus(n_grids=16, n_years=2):
    grids = []
    lats = np.linspace(4, 46, n_grids)
    RNG_local = np.random.default_rng(101)
    for i in range(n_grids):
        lat = lats[i] + RNG_local.normal(0, 1.5)
        peak_mw = RNG_local.uniform(150, 6000)
        load_factor = RNG_local.uniform(0.45, 0.78)
        industrial_share = RNG_local.uniform(0.15, 0.65)
        temp_sensitivity = RNG_local.uniform(1.5, 6.0)
        noise_level = RNG_local.uniform(0.02, 0.06)
        growth_rate = RNG_local.uniform(-0.01, 0.06)
        df = make_grid_series(n_years, lat, peak_mw, load_factor, industrial_share,
                               temp_sensitivity, noise_level, seed=2000 + i, growth_rate=growth_rate)
        df["grid_id"] = i
        df["peak_mw"] = peak_mw
        grids.append(df)
    return pd.concat(grids, ignore_index=True)


def build_ghana_target(n_years=3):
    peak_2024 = 3952.0
    annual_energy_2024_gwh = 25269.0
    load_factor = (annual_energy_2024_gwh * 1000 / 8760) / peak_2024
    growth_rate = (4642.0 / peak_2024) ** (1 / 2.0) - 1

    df = make_grid_series(
        n_years=n_years, lat=7.5, peak_mw=peak_2024, load_factor=load_factor,
        industrial_share=0.423, temp_sensitivity=3.2, noise_level=0.035,
        seed=777, growth_rate=growth_rate, start_year=2024,
    )
    df["grid_id"] = -1
    df["peak_mw"] = peak_2024
    return df, dict(peak_2024=peak_2024, load_factor=load_factor, growth_rate=growth_rate)


if __name__ == "__main__":
    source = build_source_corpus()
    target, meta = build_ghana_target()
    source.to_csv("source_corpus.csv", index=False)
    target.to_csv("ghana_target.csv", index=False)
    print("Source corpus:", source.shape, "grids:", source["grid_id"].nunique())
    print("Target (Ghana):", target.shape)
    print("Ghana calibration:", meta)
    print("\nSource corpus peak_mw range:", source.groupby("grid_id")["peak_mw"].first().min(),
          "-", source.groupby("grid_id")["peak_mw"].first().max())
    target["year"] = pd.to_datetime(target["timestamp"]).dt.year
    print("\nGhana annual energy by year (GWh):")
    print(target.groupby("year")["load_mw"].sum() / 1000)
    print("\nGhana peak demand by year (MW):")
    print(target.groupby("year")["load_mw"].max())
