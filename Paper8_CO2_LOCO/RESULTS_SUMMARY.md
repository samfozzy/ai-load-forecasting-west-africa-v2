# Paper 1 — Experimental Results Package
**Working title:** Kaya-guided hybrid deep learning for leave-country-out estimation of national CO2 emissions: a 112-country benchmark with metaheuristic optimization, conformal uncertainty and explainable AI

**Data:** Real Our World in Data CO2 + energy datasets (downloaded 2026-07-26). Panel: 112 countries x 34 years (1990-2023), 3,024 windowed samples (8-yr x 6 covariates). Enriched panel: 76 countries, 7 covariates (+ low-carbon energy share), 2,052 samples. All splits are country-disjoint (GroupKFold, 5 folds).

## Experiment A — LOCO benchmark, 112 countries (out-of-fold)
| Model | RMSE | MAE | MAPE% | MdAPE% | R2 |
|---|---|---|---|---|---|
| Mean | 7.415 | 4.408 | 337.8 | 63.3 | -0.178 |
| kNN | 5.121 | 2.729 | 49.6 | 38.9 | 0.438 |
| SVR | 4.882 | 2.100 | 32.3 | 21.3 | 0.489 |
| RF | 4.239 | 1.823 | 28.7 | 19.1 | 0.615 |
| XGBoost | 4.035 | 1.744 | 27.9 | 18.5 | 0.651 |
| LightGBM | 3.801 | 1.761 | 27.5 | 19.0 | 0.690 |
| LSTM | 3.815 | 1.703 | 27.6 | 18.2 | 0.688 |
| CNN-LSTM | 3.773 | 1.707 | 28.1 | 20.8 | 0.695 |
| CNN-BiLSTM-Attn | 3.812 | 1.791 | 28.6 | 20.8 | 0.689 |
| GRU | 3.629 | 1.644 | 25.1 | 18.5 | 0.718 |
| Ridge (Kaya log-linear) | 3.056 | 1.443 | 25.2 | 16.3 | 0.800 |
| KG-CBA (ours) | 4.416 | 1.821 | 25.1 | 15.9 | 0.582 |
| PSO-KG-CBA (ours) | 4.553 | 1.882 | 26.3 | 16.4 | 0.556 |
| **Ensemble (Ridge+GRU+PSO-KG-CBA)** | 3.137* | 1.464* | **23.3** | **15.0** | 0.735 |

Wilcoxon signed-rank on |APE|: Ensemble < Ridge, < GRU, < PSO-KG-CBA all p < 1e-4; PSO-KG-CBA < plain CNN-BiLSTM-Attn p < 1e-4 (Kaya guidance + PSO works).

## Error concentration finding
Six structurally atypical economies (SGP, ISL, QAT, NOR, KWT, LUX) account for 75-83% of total squared error — countries whose hydro/geothermal/bunker-fuel energy structure is invisible to fossil-CO2 fuel-share covariates.

## Experiment C — enriched covariates (+low-carbon share), 76 countries
| Model | RMSE | MAE | MAPE% | MdAPE% | R2 |
|---|---|---|---|---|---|
| LightGBM | 4.581 | 2.081 | 23.1 | 13.5 | 0.611 |
| E-PSO-KG-CBA (ours) | 3.624 | 1.576 | 15.9 | 8.1 | 0.757 |
| Ridge | 3.038 | 1.284 | 14.1 | 7.7 | 0.829 |
| **Ensemble (Ridge + E-PSO-KG-CBA)** | 3.276 | 1.399 | 14.4 | **7.36** | 0.801 |

Ensemble vs Ridge: p = 0.31 (statistically comparable); Ensemble < hybrid alone p < 1e-4; hybrid < LightGBM p < 1e-4. Same-76-country comparison confirms enrichment effect (see enrichment_effect.json / F11).

## Experiment B — temporal forecasting (honest benchmark)
Naive persistence beats SVR/RF/XGB/LGBM and drift at h = 1, 3, 5 on both 2015-2019 and 2021-2023 test windows (level and log-growth formulations; MASE > 1 for all learners). National annual per-capita CO2 ~ near-random walk; cautionary result for the literature.

## Uncertainty (E-PSO-KG-CBA)
Per-fold split-conformal MC-dropout (T=60): PICP 0.820 at 90% nominal, MPIW 5.81 t/person. Undercoverage attributable to violated exchangeability under country-grouped splits (discussion point + limitation).

## Explainability
- SHAP (LightGBM, enriched): low-carbon share dominates (mean |SHAP| 0.105; next: gas share 0.022).
- Attention: mildly peaked mid-window (0.110-0.133 vs uniform 0.125).

## Case studies
Ghana median APE 8.6% (n=27). Africa (panel A ensemble): median APE 16.0% vs Europe 12.1% — supports the data-availability thesis (most African countries lack energy-mix statistics).

## PSO
6 particles x 5 iterations, 30 evaluations, converged: filters 37, kernel 4, BiLSTM units 40, dropout 0.231, lr 9.96e-4, batch 48 (val MSE 0.0522).

## Reproducibility
Python 3.12.3, TF 2.21.0 (CPU), XGBoost 3.3.0, LightGBM 4.7.0, shap 0.52.0, seed 42. Scripts included. *Ensemble RMSE/MAE computed in analysis.json.
