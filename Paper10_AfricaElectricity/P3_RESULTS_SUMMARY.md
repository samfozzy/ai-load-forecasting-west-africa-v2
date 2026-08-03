# Paper 3 — Experimental Results Package
**Working title:** Electricity-transition archetypes, the persistence frontier, and programmatic solar takeoff in Africa: an honest machine-learning analysis of 53 economies (2000–2024)

**Data (all real):** Ember electricity statistics via OWID energy dataset — full coverage of 53 African countries, 2000–2024: generation by source (incl. geothermal), demand, per-capita, carbon intensity; GDP/population from same lineage.

## Experiment A — Transition archetypes (49 countries with complete dynamics)
k-means on 11 transition features (mix shares incl. geothermal, per-capita level, carbon intensity level+trend, decadal demand growth, solar+wind momentum); silhouette-guided k=5:
- C0 Oil/diesel-dependent (n=11): 79% oil, 116 kWh/cap, fastest growth +3.5%/yr — Sahel & fragile states; the mini-grid/SREP frontier.
- C1 Hydropower-dominant (n=15): 74% hydro, CI 153 g/kWh — ETH, COD, ZMB...
- C2 Renewable pioneers (n=7): 21% solar+wind + geothermal — KEN, SEN, NAM, CPV...
- C3 Gas-fired systems (n=12): 73% gas — GHA, NGA, EGY, DZA (Ghana's post-2015 hydro→gas transition correctly placed).
- C4 Coal-anchored Southern Africa (n=4): CI 710, highest per-capita 2,142 kWh — ZAF, MAR, BWA, MUS.

## Experiment B — Demand forecasting: the persistence frontier
Per-capita demand, h=1/3/5, W=8 windows, MASE vs in-sample naive; two test regimes; two training regimes (Africa-only vs global pooling); models: persistence, drift, Ridge, LightGBM, GRU, trend-guided hybrid.
- Persistence wins at h=1 and h=3 in BOTH regimes (COVID-era pooled: MAPE 12.6, MASE 1.21; best learner LGBM 14.4).
- Only at h=5 pre-COVID does LightGBM edge persistence (MAPE 26.1 vs 29.9; MASE 1.64 vs 1.66 — essentially tied).
- Drift catastrophic in COVID era (h=5 MAPE 67%): trend extrapolation breaks at regime shifts.
- Transfer null: global pooling ≈ Africa-only (MASE 1.39 vs 1.42 best) — African demand dynamics are not rescued by foreign data.

## Experiment C — Transition drivers (validated within-SHAP protocol from Paper 2)
Target: 3-yr-ahead change in solar+wind share; 49 countries, 1,073 obs; within-transformed per the ground-truth-audited remedy.
- Country-grouped CV R² = −0.03: macro covariates carry ZERO out-of-sample power for takeoff timing.
- SHAP directions sensible (year + [global cost declines], saturation −, income +, oil/hydro −) but tiny magnitudes.
- Interpretation: African renewable adoption is lumpy and programmatic — single utility-scale projects (Benban, Lake Turkana, Noor) move national shares — so transition timing is a policy/finance decision variable, not a macro-predictable outcome. Direct SREP/mini-grid policy implication.
- Takeoff timeline: 27/49 countries crossed solar ≥2% of generation, sharply accelerating post-2015; Ghana has NOT yet crossed — quantifying the headroom its net-metering/mini-grid programme addresses.

## Figures (13, figs_p3/)
P3F01 trends; P3F02 continental mix stacked; P3F03 silhouette selection; P3F04 PCA archetype map (all countries labelled); P3F05 profile heatmap; P3F06 mix by archetype; P3F07 Ghana hydro→gas stacked; P3F08 flowchart; P3F09 MASE by horizon (two regimes); P3F10 transfer test; P3F11 drivers SHAP 3-panel; P3F12 takeoff acceleration; P3F13 takeoff sequence.

## Reproducibility
Python 3.12.3, scikit-learn, LightGBM 4.7.0, TF 2.21.0, SHAP 0.52.0; seed 42; scripts p3_forecast.py, p3_figs.py + in-conversation builders; artifacts p3_panel.csv, p3_archetypes.csv, p3_forecast*.json, p3_drivers.npz, p3_takeoff.csv.
