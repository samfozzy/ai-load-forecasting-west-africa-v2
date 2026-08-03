"""
Synthetic (physically-grounded) hourly dataset generator for the Pwalugu PV+BESS
net-load forecasting case study.

IMPORTANT: This is a SIMULATION, not real operational data (Pwalugu has not
reached commercial operation). PV/BESS technical parameters and the annual
generation calibration target are now drawn from primary project documents:
the project's own PVSyst v8.0.13 simulation report ("Ghana projet-Year0",
10.02 MWp reference block, author: Inner Mongolia Electric Power Survey &
Design Institute Co., Ltd.), Schedule 1.7 Guaranteed Technical Characteristics
(the formal Required-vs-Tendered bid schedule), and a supplementary BESS
engineering proposal. This supersedes two earlier calibration rounds: an
initial literature-derived estimate, and a subsequent one based on narrative
"guaranteed" figures quoted in bid text (102,500 MWh/year, PR 82.0%) that
this PVsyst report's actual simulated output does not corroborate -- see the
validation note in Section 3.2 of the manuscript for the full reconciliation.

Site: Pwalugu, Upper East Region, Ghana. Lat 10.59 N, Lon 0.76 W, 229 m ASL
  (per the project's own PVSyst report, SolarGIS weather source; supersedes
  the Wikipedia-sourced and Schedule-1.3-narrative coordinates used in
  earlier versions of this script).
PV: 50 MWp DC (Tongwei, or equivalent, TOPCon-type modules per Schedule 1.7:
  module efficiency 24.1%, temperature coefficient -0.26%/degC, 1st-year
  degradation 1%, 0.35%/year thereafter, 90.6% power retained at 25 years),
  5 x Sungrow SG8800UD-20 inverters = 44 MW AC (99.0% max conversion
  efficiency, 98.7% European/CEC efficiency, IP65, per Schedule 1.7-2).
  PVSyst-simulated performance ratio: 80.68% (Year 0, fresh), 80.51% (Year 1,
  per the report's own Aging Tool); specific yield 1663-1668 kWh/kWp/year.
BESS: 15 MW / 25 MWh usable (buyer requirement per BESS engineering
  proposal), Sungrow (or equivalent) ST5015UX per Schedule 1.7-10, LFP
  chemistry (314 Ah cells per the supplementary engineering proposal),
  >=8000 cycles to 70% state-of-health, conversion efficiency 99.01%
  (discharge) / 98.82% (charge) per Schedule 1.7-10 item 5.3.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

LAT = 10.59            # deg N -- PVsyst report, Project Summary (SolarGIS weather source)
LON = -0.76             # deg (west negative) -- PVsyst report, Project Summary
PV_CAPACITY_DC_MW = 50.0     # DC nameplate
PV_CAPACITY_AC_MW = 44.0     # AC inverter ceiling: 5 x Sungrow SG8800UD-20 = 44,000 kW
                              # (Schedule 1.7-2; independently consistent with the PVsyst
                              # report's 10.02 MWp / 8.8 MWac reference block scaled x5)
BESS_POWER_MW = 15.0
BESS_ENERGY_MWH = 25.0      # usable capacity per buyer requirement (BESS engineering
                              # proposal notes suppliers commonly oversize installed
                              # capacity, e.g. 30.09 MWh installed, to guarantee this
                              # usable figure across the warranty period)
BESS_RTE = 0.978         # Sungrow ST5015UX guaranteed conversion efficiency: 99.01%
                           # discharge x 98.82% charge = 97.85%, rounded (Schedule 1.7-10)
NOCT = 45.0              # deg C -- standard assumption for this module class (not
                          # explicitly stated in the extracted schedule text)
TEMP_COEFF = 0.0026       # -0.26%/deg C -- Schedule 1.7-1, item 3b.4 (tendered value;
                           # supersedes the -0.30%/degC figure used in earlier drafts)
BIFACIAL_GAIN = 1.0       # PVSyst's reported PR/specific-yield figures used for
                           # calibration below are already bifacial-inclusive system
                           # output (E_Grid), so no separate multiplier is applied here
                           # to avoid double-counting (supersedes the earlier +3.5%
                           # discrete bifacial-gain assumption)
PERFORMANCE_RATIO = 0.8051  # Year-1 PVSyst-simulated PR (Aging Tool output; Year-0
                              # fresh value is 80.68%) -- supersedes the 0.82 "guaranteed"
                              # figure quoted in bid narrative text, which this primary
                              # simulation report does not corroborate (see Section 3.2)
POA_CALIBRATION_FACTOR = 1.0540  # Residual scaling constant, refined against the full-plant
                              # (not block-scaled) Year-1 generation figure of 83,335 MWh from
                              # the project's Comprehensive Design Description document, Table
                              # 2.5-4 (25-year annual generation table), which independently
                              # confirms the PVsyst-report-derived target used in an earlier
                              # revision of this calibration to within 0.2% -- see validation
                              # check below. A small residual factor (~5%) is expected given
                              # PVsyst's fuller plane-of-array transposition and loss-tree
                              # simulation versus this script's simplified physics; reported
                              # transparently as a named constant rather than absorbed
                              # invisibly into PR or other physical parameters.

# ---- Demand calibration (documented assumptions, see paper Sec 3.2) ----
# National average demand (Sept 2025, Energy Commission bulletin): 2784.74 MW
# NEDCo share of regulated average demand: 10.9%  -> NEDCo avg ~= 303.5 MW
# NEDCo territory = 7 regions (Bono, Ahafo, Northern, North East, Savannah,
#   Upper East, Upper West). Upper East assumed ~15% of NEDCo load (regional
#   population/electrification-weighted assumption, documented, revisable
#   with real NEDCo regional breakdown if supplied).
NATIONAL_AVG_DEMAND_MW = 2784.74
NEDCO_SHARE = 0.109
UPPER_EAST_SHARE_OF_NEDCO = 0.15
REGIONAL_AVG_DEMAND_MW = NATIONAL_AVG_DEMAND_MW * NEDCO_SHARE * UPPER_EAST_SHARE_OF_NEDCO
REGIONAL_LOAD_FACTOR = 0.65   # assumed lower than national 78% (more residential/rural, peakier)
REGIONAL_PEAK_DEMAND_MW = REGIONAL_AVG_DEMAND_MW / REGIONAL_LOAD_FACTOR
ANNUAL_DEMAND_GROWTH = 0.07    # matches ~5-9% national system peak growth trend, EC bulletins

N_YEARS = 3
HOURS = N_YEARS * 365 * 24

def day_of_year_frac(n):
    return 2 * np.pi * n / 365.0

def solar_position(n_day, hour_frac):
    """Returns solar altitude angle (radians), clipped at 0."""
    decl = np.radians(23.45) * np.sin(np.radians(360 * (284 + n_day) / 365))
    hour_angle = np.radians(15 * (hour_frac - 12.0))
    phi = np.radians(LAT)
    sin_alt = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    alt = np.arcsin(np.clip(sin_alt, -1, 1))
    return np.maximum(alt, 0.0)

def clearness_index(n_day, rng):
    """Seasonal + AR(1) daily persistence stochastic clearness index k_t.
    Calibrated against real published measurements for Upper East Ghana:
    Asumadu-Sarkodie & Owusu (2016, AIMS Energy) report Bolgatanga's maximum
    average daily insolation at 6.85 kWh/m2/day (February); Vehe & Amuzuvi
    (2021) report a 514 W/m2 average GHI at the operating Navrongo 2.5 MW
    plant, ~50 km from the Pwalugu site. Seasonal means below are fit to
    reproduce both figures (see validation check in data_gen.py __main__)."""
    doy = n_day % 365
    rainy = 0.5 * (1 + np.cos(2 * np.pi * (doy - 200) / 365))  # peaks ~day200(Jul), fades elsewhere
    seasonal_mean = 0.86 - 0.20 * rainy  # ~0.66 in deep rainy season, ~0.86 in dry/clear season
    harmattan_mask = ((doy >= 335) | (doy <= 45))
    seasonal_mean = np.where(harmattan_mask, seasonal_mean - 0.05, seasonal_mean)  # haze reduction
    return seasonal_mean

def build_dataset():
    t0 = pd.Timestamp("2024-01-01 00:00")
    idx = pd.date_range(t0, periods=HOURS, freq="h")
    n_day = idx.dayofyear.values.astype(float) + (idx.year.values - idx.year.values.min()) * 0
    hour_frac = idx.hour.values + idx.minute.values / 60.0

    # ---- Solar / PV ----
    alt = solar_position(n_day, hour_frac)  # radians
    ecc_corr = 1 + 0.033 * np.cos(np.radians(360 * n_day / 365))
    I0 = 1361.0 * ecc_corr
    ghi_clear = np.maximum(I0 * np.sin(alt) * 0.80, 0.0)

    # daily AR(1) clearness persistence layered on seasonal mean
    unique_days = np.unique(idx.floor("D"))
    kt_seasonal = clearness_index(pd.Series(unique_days).dt.dayofyear.values.astype(float), RNG)
    kt_daily = np.zeros(len(unique_days))
    kt_daily[0] = kt_seasonal[0]
    phi_ar = 0.6
    for i in range(1, len(unique_days)):
        kt_daily[i] = kt_seasonal[i] + phi_ar * (kt_daily[i-1] - kt_seasonal[i-1]) + RNG.normal(0, 0.06)
    kt_daily = np.clip(kt_daily, 0.20, 0.92)
    day_map = {d: v for d, v in zip(unique_days, kt_daily)}
    kt_hourly = idx.floor("D").map(day_map).values.astype(float)
    kt_hourly = kt_hourly + RNG.normal(0, 0.05, size=HOURS)  # intra-day cloud passages
    kt_hourly = np.clip(kt_hourly, 0.05, 0.9)

    ghi = np.clip(ghi_clear * kt_hourly, 0, None)

    # ambient temperature: seasonal mean + diurnal swing (semi-arid Sudan savanna)
    doy_arr = idx.dayofyear.values.astype(float)
    t_seasonal_mean = 29.5 + 5.5 * np.cos(2 * np.pi * (doy_arr - 95) / 365)  # peak ~ Apr (doy 95-105)
    t_diurnal = 6.5 * np.sin(np.radians(15 * (hour_frac - 9)))
    t_amb = t_seasonal_mean + t_diurnal + RNG.normal(0, 1.2, HOURS)

    t_cell = t_amb + (NOCT - 20) / 800.0 * ghi
    pr_temp = 1 - TEMP_COEFF * np.maximum(t_cell - 25, 0)
    pv_mw = (PV_CAPACITY_DC_MW * (ghi / 1000.0) * PERFORMANCE_RATIO * pr_temp
             * BIFACIAL_GAIN * POA_CALIBRATION_FACTOR)
    pv_mw = np.clip(pv_mw, 0, PV_CAPACITY_AC_MW)   # AC-side clipping at real inverter ceiling (44 MW)

    # ---- Demand ----
    hod = idx.hour.values
    dow = idx.dayofweek.values
    # base 24h shape: morning ramp, midday shoulder (some irrigation pumping load
    # reflecting Pwalugu's irrigation scheme), strong evening peak 18-21h
    shape = (
        0.55
        + 0.10 * np.exp(-0.5 * ((hod - 7) / 2.0) ** 2)     # morning ramp
        + 0.08 * np.exp(-0.5 * ((hod - 13) / 2.5) ** 2)     # midday irrigation/commercial shoulder
        + 0.35 * np.exp(-0.5 * ((hod - 19.5) / 2.0) ** 2)   # evening peak
        - 0.20 * np.exp(-0.5 * ((hod - 3) / 2.5) ** 2)      # overnight trough
    )
    weekend_factor = np.where(dow >= 5, 0.90, 1.0)  # lower weekend commercial/institutional load
    # mild seasonal demand uplift in hot season (cooling) and harmattan (lighting hours longer)
    season_factor = 1 + 0.06 * np.cos(2 * np.pi * (doy_arr - 100) / 365)
    years_elapsed = (idx.year.values - idx.year.values.min()) + (idx.dayofyear.values / 365.0)
    growth_factor = (1 + ANNUAL_DEMAND_GROWTH) ** years_elapsed

    demand_mw = (
        REGIONAL_PEAK_DEMAND_MW * shape * weekend_factor * season_factor * growth_factor
    )
    demand_mw += RNG.normal(0, 0.02 * REGIONAL_PEAK_DEMAND_MW, HOURS)
    demand_mw = np.clip(demand_mw, 0.15 * REGIONAL_PEAK_DEMAND_MW, None)

    # ---- Net load (pre-BESS-action) : the forecasting TARGET ----
    net_load_mw = demand_mw - pv_mw

    # ---- Rule-based BESS dispatch (feature only, not part of forecasting target) ----
    # Standard co-located solar+storage operating rule: BESS draws a charging
    # allocation directly from PV output during the midday solar window
    # (10:00-15:00), independent of whether PV exceeds coincident demand, then
    # discharges to shave the evening peak (17:00-22:00, per the winning bid's
    # own O&M schedule, MS6.2: "BESS Peak Dispatch...support evening peak
    # demand per VRA/GRIDCo energy schedule").
    soc_mwh = np.zeros(HOURS)
    charge_mw = np.zeros(HOURS)
    discharge_mw = np.zeros(HOURS)
    soc = 0.20 * BESS_ENERGY_MWH
    for i in range(HOURS):
        h = hod[i]
        if 10 <= h <= 15 and pv_mw[i] > 2.0 and soc < BESS_ENERGY_MWH:
            c = min(BESS_POWER_MW, 0.5 * pv_mw[i], (BESS_ENERGY_MWH - soc) / np.sqrt(BESS_RTE))
            soc += c * np.sqrt(BESS_RTE)
            charge_mw[i] = c
        elif 17 <= h <= 22 and soc > 0:
            d = min(BESS_POWER_MW, demand_mw[i], soc * np.sqrt(BESS_RTE))
            soc -= d / np.sqrt(BESS_RTE)
            discharge_mw[i] = d
        soc = np.clip(soc, 0, BESS_ENERGY_MWH)
        soc_mwh[i] = soc

    df = pd.DataFrame({
        "timestamp": idx,
        "ghi_wm2": ghi,
        "t_amb_c": t_amb,
        "clearness_index": kt_hourly,
        "pv_mw": pv_mw,
        "demand_mw": demand_mw,
        "net_load_mw": net_load_mw,
        "bess_soc_mwh": soc_mwh,
        "bess_charge_mw": charge_mw,
        "bess_discharge_mw": discharge_mw,
        "hour": hod,
        "dow": dow,
        "month": idx.month.values,
        "doy": doy_arr,
        "is_weekend": (dow >= 5).astype(int),
    })
    return df

if __name__ == "__main__":
    df = build_dataset()
    df.to_csv("/home/claude/pwalugu_synthetic_dataset.csv", index=False)
    print(df.shape)
    print(df[["ghi_wm2","pv_mw","demand_mw","net_load_mw","bess_soc_mwh"]].describe())
    print("\nRegional demand calibration:")
    print(f"  National avg demand (2025 EC bulletin): {NATIONAL_AVG_DEMAND_MW} MW")
    print(f"  NEDCo avg demand (10.9% share): {NATIONAL_AVG_DEMAND_MW*NEDCO_SHARE:.1f} MW")
    print(f"  Assumed Upper East avg demand (15% of NEDCo): {REGIONAL_AVG_DEMAND_MW:.1f} MW")
    print(f"  Assumed Upper East peak demand (LF=0.65): {REGIONAL_PEAK_DEMAND_MW:.1f} MW")

    print("\nPV generation validation against the project's Comprehensive Design Description")
    print("(Table 2.5-4, full 50 MWp plant, Year-1 of 25-year on-grid generation table):")
    yr = pd.to_datetime(df["timestamp"]).dt.year
    annual_ghi = df.groupby(yr)["ghi_wm2"].sum() / 1000
    annual_pv = df.groupby(yr)["pv_mw"].sum()
    print(f"  Annual GHI: {annual_ghi.mean():.0f} kWh/m2/yr   [Design Description target: 2,030.3 kWh/m2/yr]")
    print(f"  Annual PV net generation: {annual_pv.mean():.0f} MWh/yr   [Design Description Year-1 target: 83,335 MWh]")
    print(f"  Max instantaneous PV output: {df['pv_mw'].max():.1f} MW   [AC inverter ceiling: {PV_CAPACITY_AC_MW} MW]")

