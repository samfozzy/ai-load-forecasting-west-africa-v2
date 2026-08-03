"""
Synthetic, physically-grounded hourly dataset generator for the PINSGH/CSIR
Niger Integrated Greenhouse, Solar Energy and Commercial Irrigation
Programme: a 2,800-acre, approximately 400 MW agrivoltaic case study divided
into 20 zones arranged on a 4x5 grid, each zone combining a spectrally
selective agrivoltaic canopy, greenhouse evaporative cooling, and commercial
irrigation pumping.

This is a SIMULATION. Unlike Papers 1 and 2 in this pipeline, no PVsyst
report or equipment schedule exists for this pre-development-stage
programme, so this case study is built from first-principles physics
equations rather than calibrated against a project simulation report. Each
equation used is documented and cited in the accompanying manuscript.

Site: representative southern Niger agricultural belt, 13.5 N, 2.1 E,
Sahel semi-arid climate, single short rainy season (June-September), long
hot dry season, Harmattan haze (Dec-Feb).

Per zone: 20 MWp agrivoltaic canopy (400 MW / 20 zones), spectrally
selective glazing transmitting the photosynthetically active radiation
(PAR, 400-700 nm) band to the crop canopy below and reflecting/capturing
near-infrared (NIR, 700-2000 nm) radiation for the PV layer, following the
spectral-splitting principle described for greenhouse cool covers in
semi-arid climates (Thakur et al., 2025). Irrigation pumping load follows
the standard hydraulic power equation, driven by crop evapotranspiration-
based water demand (FAO-56 crop coefficient approach, computed here via
the Hargreaves reference evapotranspiration equation). Greenhouse cooling
load follows a simplified fan-and-pad evaporative cooling energy balance.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)

LAT = 13.5
LON = 2.1
N_ZONES = 20
GRID_ROWS, GRID_COLS = 4, 5
ZONE_PV_CAPACITY_MW = 20.0
ZONE_AC_CAPACITY_MW = 17.5
ZONE_IRRIGATED_HA = 56.7
PAR_TRANSMISSION = 0.45
NIR_CAPTURE = 0.80

RHO_WATER = 1000.0
G = 9.81
TOTAL_DYNAMIC_HEAD_M = 35.0
PUMP_EFFICIENCY = 0.70
MOTOR_EFFICIENCY = 0.92

COOLING_SETPOINT_C = 28.0
FAN_PAD_CAPACITY_KW_PER_HA = 45.0
GREENHOUSE_HA_PER_ZONE = 30.0

N_YEARS = 3
HOURS = N_YEARS * 365 * 24


def solar_position(n_day, hour_frac, lat=LAT):
    decl = np.radians(23.45) * np.sin(np.radians(360 * (284 + n_day) / 365))
    hour_angle = np.radians(15 * (hour_frac - 12.0))
    phi = np.radians(lat)
    sin_alt = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return np.maximum(np.arcsin(np.clip(sin_alt, -1, 1)), 0.0)


def sahel_clearness_seasonal_mean(doy):
    rainy = 0.5 * (1 + np.cos(2 * np.pi * (doy - 215) / 365))
    seasonal_mean = 0.88 - 0.28 * rainy
    harmattan_mask = ((doy >= 335) | (doy <= 55))
    seasonal_mean = np.where(harmattan_mask, seasonal_mean - 0.06, seasonal_mean)
    return seasonal_mean


def build_zone_graph():
    coords = {}
    edges = []
    zone_id = 0
    id_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=int)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            id_grid[r, c] = zone_id
            coords[zone_id] = (r, c)
            zone_id += 1
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            i = id_grid[r, c]
            if c + 1 < GRID_COLS:
                edges.append((i, id_grid[r, c + 1]))
            if r + 1 < GRID_ROWS:
                edges.append((i, id_grid[r + 1, c]))
    return coords, edges


def build_dataset():
    t0 = pd.Timestamp("2024-01-01 00:00")
    idx = pd.date_range(t0, periods=HOURS, freq="h")
    n_day = idx.dayofyear.values.astype(float)
    hour_frac = idx.hour.values.astype(float)
    doy = n_day % 365

    coords, edges = build_zone_graph()

    alt = solar_position(n_day, hour_frac)
    ecc_corr = 1 + 0.033 * np.cos(np.radians(360 * n_day / 365))
    I0 = 1361.0 * ecc_corr
    ghi_clear_base = np.maximum(I0 * np.sin(alt) * 0.82, 0.0)

    unique_days = np.unique(idx.floor("D"))
    kt_seasonal = sahel_clearness_seasonal_mean(pd.Series(unique_days).dt.dayofyear.values.astype(float) % 365)
    kt_daily = np.zeros(len(unique_days))
    kt_daily[0] = kt_seasonal[0]
    phi_ar = 0.6
    for i in range(1, len(unique_days)):
        kt_daily[i] = kt_seasonal[i] + phi_ar * (kt_daily[i - 1] - kt_seasonal[i - 1]) + RNG.normal(0, 0.05)
    kt_daily = np.clip(kt_daily, 0.25, 0.93)
    day_map = {d: v for d, v in zip(unique_days, kt_daily)}
    kt_hourly_base = idx.floor("D").map(day_map).values.astype(float)

    t_seasonal_mean = 30.5 + 6.5 * np.cos(2 * np.pi * (doy - 110) / 365)
    t_diurnal = 8.0 * np.sin(np.radians(15 * (hour_frac - 9)))

    hod = idx.hour.values
    dow = idx.dayofweek.values
    month = idx.month.values

    zone_records = []
    for z in range(N_ZONES):
        r, c = coords[z]
        spatial_temp_offset = 0.15 * (r + c) - 0.5
        spatial_kt_offset = -0.01 * (r + c) + 0.03
        zone_noise_seed = RNG.integers(0, 1_000_000)
        zrng = np.random.default_rng(zone_noise_seed)

        kt_hourly = np.clip(kt_hourly_base + spatial_kt_offset + zrng.normal(0, 0.04, HOURS), 0.1, 0.95)
        ghi = np.clip(ghi_clear_base * kt_hourly, 0, None)
        t_amb = t_seasonal_mean + spatial_temp_offset + t_diurnal + zrng.normal(0, 1.0, HOURS)

        # PV canopy: an elevated agrivoltaic structure above the greenhouse
        # roofline, capturing the full solar spectrum in the standard way
        # (Papers 1-2's PV convention). The spectrally selective glazing is a
        # separate layer, the greenhouse cover itself beneath the PV canopy,
        # which manages transmitted PAR and rejected NIR for the crop and
        # cooling-load calculations below (Thakur et al., 2025); the two are
        # physically distinct elements of the same structure and are not
        # double-counted against the same irradiance.
        NOCT = 46.0
        t_cell = t_amb + (NOCT - 20) / 800.0 * ghi
        pr_temp = 1 - 0.0035 * np.maximum(t_cell - 25, 0)
        performance_ratio = 0.79
        pv_mw = ZONE_PV_CAPACITY_MW * (ghi / 1000.0) * performance_ratio * pr_temp
        pv_mw = np.clip(pv_mw, 0, ZONE_AC_CAPACITY_MW)

        t_max_daily = pd.Series(t_amb, index=idx).resample("D").max()
        t_min_daily = pd.Series(t_amb, index=idx).resample("D").min()
        t_mean_daily = pd.Series(t_amb, index=idx).resample("D").mean()
        doy_daily = pd.Series(idx, index=idx).resample("D").first().dt.dayofyear.values.astype(float)
        decl_d = np.radians(23.45) * np.sin(np.radians(360 * (284 + doy_daily) / 365))
        phi_r = np.radians(LAT)
        sunset_angle = np.arccos(np.clip(-np.tan(phi_r) * np.tan(decl_d), -1, 1))
        dr = 1 + 0.033 * np.cos(np.radians(360 * doy_daily / 365))
        Ra = (24 * 60 / np.pi) * 0.0820 * dr * (
            sunset_angle * np.sin(phi_r) * np.sin(decl_d)
            + np.cos(phi_r) * np.cos(decl_d) * np.sin(sunset_angle)
        )
        ET0_daily = 0.0023 * Ra * np.sqrt(np.maximum(t_max_daily.values - t_min_daily.values, 0.1)) * (t_mean_daily.values + 17.8)
        ET0_daily = np.clip(ET0_daily, 0, None)

        cycle_day = (doy_daily - 275) % 365
        Kc = np.piecewise(
            cycle_day,
            [cycle_day < 20, (cycle_day >= 20) & (cycle_day < 50), (cycle_day >= 50) & (cycle_day < 110), cycle_day >= 110],
            [0.4, lambda x: 0.4 + (x - 20) / 30 * 0.8, 1.15, lambda x: np.maximum(1.15 - (x - 110) / 40 * 0.55, 0.5)]
        )
        ETc_daily = ET0_daily * Kc

        area_m2 = ZONE_IRRIGATED_HA * 10000
        irrigation_eff = 0.85
        daily_volume_m3 = ETc_daily * area_m2 / 1000.0 / irrigation_eff

        pump_hours_mask = (hod >= 22) | (hod < 8)
        daily_volume_series = pd.Series(daily_volume_m3, index=unique_days)
        vol_per_hour = idx.floor("D").map(daily_volume_series).values.astype(float) / 10.0
        flow_m3_s = np.where(pump_hours_mask, vol_per_hour / 3600.0, 0.0)

        pump_power_w = (RHO_WATER * G * flow_m3_s * TOTAL_DYNAMIC_HEAD_M) / (PUMP_EFFICIENCY * MOTOR_EFFICIENCY)
        irrigation_mw = pump_power_w / 1e6
        irrigation_mw = np.clip(irrigation_mw + zrng.normal(0, 0.01, HOURS), 0, None)

        heat_gain_factor = np.clip((t_amb - COOLING_SETPOINT_C) / 15.0, 0, 1.6)
        transmitted_heat_proxy = ghi * PAR_TRANSMISSION / 1000.0
        cooling_demand_kw = (GREENHOUSE_HA_PER_ZONE * FAN_PAD_CAPACITY_KW_PER_HA
                              * heat_gain_factor * (0.5 + 0.5 * transmitted_heat_proxy))
        cooling_mw = np.clip(cooling_demand_kw / 1000.0, 0, GREENHOUSE_HA_PER_ZONE * FAN_PAD_CAPACITY_KW_PER_HA / 1000.0)

        base_load_mw = 0.15 + 0.05 * np.sin(np.radians(15 * (hod - 13))) + zrng.normal(0, 0.01, HOURS)
        base_load_mw = np.clip(base_load_mw, 0.05, None)

        demand_mw = irrigation_mw + cooling_mw + base_load_mw
        net_load_mw = demand_mw - pv_mw

        zone_records.append(pd.DataFrame({
            "timestamp": idx, "zone": z, "row": r, "col": c,
            "ghi_wm2": ghi, "t_amb_c": t_amb, "clearness_index": kt_hourly,
            "pv_mw": pv_mw, "irrigation_mw": irrigation_mw, "cooling_mw": cooling_mw,
            "base_load_mw": base_load_mw, "demand_mw": demand_mw, "net_load_mw": net_load_mw,
            "hour": hod, "dow": dow, "month": month, "doy": doy, "is_weekend": (dow >= 5).astype(int),
        }))

    df = pd.concat(zone_records, ignore_index=True)
    edge_df = pd.DataFrame(edges, columns=["src", "dst"])
    return df, edge_df, coords


if __name__ == "__main__":
    df, edge_df, coords = build_dataset()
    df.to_csv("/home/claude/paper3/niger_agrivoltaic_dataset.csv", index=False)
    edge_df.to_csv("/home/claude/paper3/niger_zone_graph_edges.csv", index=False)
    print(df.shape, edge_df.shape)
    print(df.groupby("zone")[["pv_mw", "irrigation_mw", "cooling_mw", "demand_mw", "net_load_mw"]].mean().round(3))
    df["year"] = pd.to_datetime(df["timestamp"]).dt.year
    full_plant_annual_pv = df.groupby("year")["pv_mw"].sum().mean()
    print(f"\nWhole-programme annual PV generation (20 zones, ~400 MWp): {full_plant_annual_pv:.0f} MWh/yr")
    print(f"Specific yield: {full_plant_annual_pv*1000/(ZONE_PV_CAPACITY_MW*N_ZONES)/1000:.0f} kWh/kWp/yr")
    annual_irrigation = df.groupby("year")["irrigation_mw"].sum().mean()
    annual_cooling = df.groupby("year")["cooling_mw"].sum().mean()
    print(f"Whole-programme annual irrigation pumping energy: {annual_irrigation:.0f} MWh/yr")
    print(f"Whole-programme annual greenhouse cooling energy: {annual_cooling:.0f} MWh/yr")
