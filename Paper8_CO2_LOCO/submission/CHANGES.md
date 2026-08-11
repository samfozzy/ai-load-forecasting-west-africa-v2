# CHANGES.md — corrections applied in this revision

Every number in the revised manuscript is regenerated from the shipped code. Of the
thirteen benchmark models, eleven reproduce the previously reported values to three
decimals; the two Kaya-guided hybrids differ by up to 4% in RMSE because of
floating-point nondeterminism in the warm-started dense layer, and the revised tables use
the regenerated values throughout so that tables, figures and significance tests are
mutually consistent.

## A. Errors corrected

**A1. Table 1 ensemble RMSE and MAE.** Reported as 3.137 and 1.464; the correct values
under the regenerated pipeline are 3.557 and 1.530. The original figures were also
internally inconsistent with the R² printed beside them.

**A2. Significance testing ignored clustering.** All p-values came from Wilcoxon tests
treating 3,024 country-years as independent, when the sample contains 27 repeated years
for each of 112 countries. Inference is now country-clustered throughout (per-country
paired tests plus a 10,000-draw cluster bootstrap over countries), reported in the new
Table 2 alongside the observation-level values for contrast.

*This costs one claim.* The ensemble's advantage over ridge is **not significant**
(p = 0.22; 95% CI −2.20 to +0.41 percentage points) where observation-level testing gave
p = 7 × 10⁻¹⁰. The claim "significantly better than each constituent" has been removed.
Everything else survives: Kaya guidance beats the unguided architecture (p = 0.002),
ridge beats every tree ensemble and unguided deep net, and the Experiment C results hold.

**A3. Experiment B did not exist.** The reported values were hardcoded literals in
`figures_part2.py`; there was no script, no results file, no MASE values, and no
replication window. Experiment B has been rebuilt as a real, deterministic experiment
(six learners × two target formulations × three horizons × two evaluation windows, with
per-country MASE and cluster-bootstrap tests). Persistence and drift reproduce the
original values exactly, which validates the reconstruction; the learner results do not.
The original LightGBM configuration was evidently broken (h = 5 MAE of 3.206 against
0.733 when correctly specified), and the two learners reported were the two worst.

*The headline claim was wrong.* Learners **can** beat persistence — XGBoost at h = 1 and
h = 5, random forest in log-growth form at h = 3 and h = 5 — but the margins are 5–19% of
MAE and do not replicate: in the 2015–2019 window only one learner beats persistence, and
marginally. Section 4.7 and the abstract now state this accurately.

**A4. Section 3.3 described a model that is not in Table 1.** Equation (6) specified ridge
on the most recent window step; the published results come from ridge on the flattened
window. The two differ materially (RMSE 3.343 / R² 0.761 versus 3.056 / 0.800). Both
estimators are now defined explicitly, and the distinction matters because the last-step
variant is what warm-starts the hybrid's Kaya head.

**A5. SHAP aggregation contained a reshape bug.** The flattened design matrix is lag-major
(column index = τ·F + j), but `analysis.py` reshaped the attribution array to (N, F, W),
which interchanges covariates and lags. The reported result — low-carbon share dominant at
mean |SHAP| = 0.105 with an unexplained spike at lag t−6 — was an artefact.

*Corrected finding:* log energy per capita dominates (0.114), an order of magnitude above
the low-carbon share (0.016), and lag attribution decays sharply and monotonically from
the most recent position (t: 0.118; t−1: 0.027; all earlier lags below 0.008). This is
what the Kaya identity predicts. Section 4.6 now also explains why SHAP does not rank the
low-carbon share first even though adding it halves median error.

**A6. Imputation was far more extensive than Section 3.1 stated.** The stated rule was
gaps of at most three consecutive years. Actual longest filled runs: 31 years (gas share),
26 (coal share), 16 (energy per capita). Twenty-five of 112 countries carry a filled run
longer than three years; nineteen exceed ten years. The affected countries are
disproportionately low- and middle-income. A full audit is now Table 3, per-country detail
is Table B5, and a sensitivity analysis (Section 4.4) shows the full-panel results are
mildly optimistic: restricting to the 87 lightly-imputed countries moves ridge from
MdAPE 16.3% to 17.6%.

**A7. Ghana replaced as the lead African case study.** Ghana carries a 26-year filled run,
so its 7.4% median APE rests on a largely constant-filled covariate series. South Africa
(3.4%) and Egypt (5.5%) have no imputed country-years and now carry the deployment
argument. Ghana is retained and reframed as an illustration of the data-scarcity problem
itself, which strengthens rather than weakens Section 5.2.

**A8. "Twelve models" corrected to thirteen** throughout; the abstract previously omitted
CNN-BiLSTM-Attention from its enumeration.

**A9. Kuwait 1991 claim corrected.** Prediction targets run 1997–2023, so the 364.8 t
person⁻¹ value is never a modelled observation and cannot "stress-test the models". The
largest modelled value is Qatar 1997 at 76.7 t person⁻¹.

**A10. "Roughly halves errors" qualified.** Like-for-like on identical countries, median
error falls 46% and mean error 34–36%. The text now states both.

**A11. Conformal results reconciled.** Two conflicting calibrations shipped in the results
(PICP 0.900/MPIW 13.90 and 0.820/MPIW 5.81). Recomputed per fold from the regenerated
checkpoints: **PICP 0.819, MPIW 5.68**, against raw MC-dropout coverage of 0.132. The
superseded pooled calibration has been removed.

**A12. Continent analysis expanded.** The original compared only Africa against Europe.
The full breakdown (new Table 5) shows North America (19.6%) has the highest median APE
and Africa (16.8%) is mid-range, with a heavier right tail. The revised text says so.

**A13. Outlier roster softened.** Only Singapore, Qatar and Kuwait appear in the top six
under all six models examined; Iceland, Norway, Luxembourg and Saudi Arabia exchange
places. The 79–84% share is robust, the exact roster is not, and Figure 10 now
distinguishes the two.

**A14. Ensemble selection disclosed.** The composition was chosen after inspecting
out-of-fold results, which is now stated as a reason to treat its margin cautiously.

**A15. LightGBM hyperparameters documented** (subsample 0.85, colsample 0.85, L2 1.5) —
previously absent from Section 3.4.

## B. New analysis added

**B1. Covariate ablation (Table B6).** Because three covariates are ratios derived from
the target country's own CO₂ accounts, ridge was refitted without them. Removing all
CO₂-derived inputs raises MdAPE only from 16.3% to 16.9% (R² 0.800 → 0.775); energy per
capita alone gives 17.9%. This largely defuses the strongest available objection to the
paper's framing and is now stated in the abstract.

**B2. Imputation sensitivity analysis** on the 87 lightly-imputed countries (Section 4.4).

**B3. Cluster-bootstrap tests for Experiment B**, per learner, per horizon, per window.

## C. Reproducibility

The original package could not be run: the classical-baseline script, the Experiment B
code, the enriched-panel builder, `pso_state.json`, all `oof_*.npz` files and all model
checkpoints were missing, so `analysis.py` and `figures_part2.py` both failed on a clean
checkout. Added: `loco_classical.py`, `run_deep.py`, `regen_enriched.py`,
`experiment_b.py`, `clustered_stats.py`, `rebuild_figures.py`, `continents.csv`, all
out-of-fold prediction vectors, enriched-hybrid fold checkpoints, and `REPRODUCE.md`. The
data availability statement has been rewritten to describe what is actually shipped.

## D. Presentation

Abstract cut from 338 to 278 words. Figures 6, 7 and 14 marked supplementary, leaving
twelve in the main text. All fifteen figures regenerated at 300 dpi and flattened from
RGBA to RGB for production.

## E. Outstanding — requires the authors

**The reference list has not been verified.** Twenty-one of 55 entries carry no author
list and eighteen have no DOI or URL. I had no web access, so no citation has been checked
against a live bibliographic record. Given the manuscript's generative-AI declaration,
this is the single highest-risk remaining item. See `REFERENCE_AUDIT.md`.

Also outstanding: Table B3 cites an unpublished companion study for the XAI audit — cite
it as a preprint or remove the cell.
