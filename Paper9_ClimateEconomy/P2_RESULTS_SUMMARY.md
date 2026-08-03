# Paper 2 — Experimental Results Package
**Working title:** Theory-guided machine learning for the temperature–growth damage surface: ground-truth-validated attribution and a 134-country application

**Data (all real, newly constructed):** FAOSTAT Temperature-change-on-land (NASA-GISS lineage, 1961–2022) x Berkeley Earth 1951–80 country climatologies (area + population-center adjusted via 100-major-city series) x OWID/Maddison GDP per capita. Final ML panel: 134 countries, 1963–2022, n = 7,842. Synthetic testbed (user-provided, documented generative structure) used solely for attribution-fidelity validation, fully disclosed.

## Measurement finding (Experiment 1)
Area-averaged temperature attenuates the climate–growth signal to zero (quadratic p = 0.84). Population-centred baselines differ by up to +10.5 C (Canada), +9.5 C (Russia), +5.3 C (China). With population-adjusted temperature + country-specific trends: significant concavity (p = 0.023 full sample; p = 0.014 lag sample), optimum T* = 8.9–11.8 C — consistent with Burke et al.'s ~13 C.

## ML damage surface (Experiment 2)
Models on FWL-residualized growth (country+year FE, country trends partialled out): Ridge, RF, XGBoost, LightGBM, MLP, Burke-guided hybrid (quadratic backbone + LightGBM residual — Paper 1's theory-guided design family), ensemble.
- Hybrid damage curve zero-crossing: 11.0 C; block-bootstrap (40 country-resampled reps) 90% CI [1.0, 19.0].
- Marginal +1 C shock: positive for cold economies, ~-0.3 to -0.5 pp for hot ones; Ghana (~27 C baseline) firmly in the damage region.
- +2 C uniform warming, last-decade evaluation: per-country growth impacts saved (p2_damages2C.csv); Ghana negative, cold high-latitude economies near zero/positive.
- HONESTY: country-grouped CV dR2 of climate features < 1% (max 0.9 pp, RF) — identification, not prediction; stated as a core transparency result.

## Attribution-fidelity experiment (Experiment 3, synthetic ground truth)
Target GDP_Loss_Climate_Pct with documented drivers (temperature anomaly + vulnerability proxies) vs pure placebos (capital longitude, land area, recycling rate):
- Pooled panel SHAP: placebos outrank the true temperature driver (temp rank 5/8; AUC true-vs-placebo 0.78, n.s.; Spearman 0.32) — identity-proxy leakage.
- Within-transformed (the remedy = our real-data protocol): temp rank 1/8; AUC 1.00; Spearman 0.76; documented positive warming-loss slope recovered (+0.033).
Conclusion: FE residualization is necessary for faithful SHAP attribution in country panels — validated against known ground truth.

## Figures (13, in figs_p2/)
P2F01 trends; P2F02 attenuation scatter; P2F03 specification chart; P2F04 binned tercile scatter; P2F05 flowchart; P2F06 CV honesty bars; P2F07 damage-surface overlay + bootstrap band (KEY); P2F08 optimum bootstrap distribution; P2F09 +2C damages bars (Ghana highlighted); P2F10 Ghana panel; P2F11 fidelity before/after (KEY); P2F12 synthetic SHAP dependence; P2F14 continental incidence.

## Reproducibility
Python 3.12.3, statsmodels, LightGBM 4.7.0, SHAP 0.52.0; seed 42; scripts: p2_main.py, p2_curves.py, p2_figs.py; data builders in conversation scripts (panel_burke2.csv, p2_panel_final.csv).
