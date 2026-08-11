# Paper 8 — Kaya-Guided Hybrid Deep Learning for Leave-Country-Out CO₂ Estimation

**Revised submission package.** This replaces an earlier version of the manuscript and
its supporting code/data wholesale — not a partial update. Target journal: **PLOS
Climate** (fallback order if declined: Carbon Balance and Management → Environmental
Research Letters → Environmental Data Science → Scientific Reports; see
`submission/SUBMISSION_CHECKLIST.md`).

## Read this first — what actually changed

This revision is not a formatting pass. Re-running the original package's own code
against its own claimed results surfaced multiple substantive problems, all corrected
here. The two most consequential, stated plainly:

**"Experiment B" in the original manuscript did not exist as a real experiment.** Its
reported values were hardcoded literals sitting in a figures script — no analysis script,
no results file, no replication window ever produced them. It has been rebuilt as a real,
deterministic experiment. The rebuilt version does *not* support the original headline
claim: learners beat persistence only at specific horizons and by narrow margins (5–19%
of MAE), and in a held-out 2015–2019 window, only one learner beats persistence at all,
marginally.

**The ensemble's advantage over ridge is not statistically significant** once
significance testing correctly accounts for country-level clustering (112 countries, 27
repeated years each) instead of treating all 3,024 country-years as independent
observations. The original observation-level test gave p = 7×10⁻¹⁰; the corrected
country-clustered test gives p = 0.22. The claim that the ensemble is "significantly
better than each constituent" has been removed. What survives: Kaya guidance beats the
unguided architecture (p = 0.002), and ridge beats every tree ensemble and unguided deep
net.

A SHAP aggregation reshape bug also produced an artefact result (previously: low-carbon
share dominant with an unexplained lag-6 spike). Corrected: log energy per capita
dominates, an order of magnitude above low-carbon share, with lag attribution decaying
monotonically — the pattern the Kaya identity actually predicts.

**Full list of every correction, with before/after numbers and reasoning:
`submission/CHANGES.md`.** Thirteen corrected errors, three new analyses added
(covariate ablation, imputation sensitivity, cluster-bootstrap tests for Experiment B).

## Before this goes to the journal — two things block submission

1. **The reference list has not been verified against any live source.** 21 of 55
   entries have no author list; 18 have no DOI or URL; 12 of those are the *sole* support
   for a specific claim in the text. This package was prepared without web access, so
   nothing has been checked. `submission/REFERENCE_AUDIT.md` lists every affected entry
   and which claims depend on them. Given the manuscript carries a generative-AI
   assistance declaration, an unresolvable reference is a disproportionate risk —
   reviewers increasingly treat author-less entries as a marker of unverified AI-assisted
   citation. **Do not fill in missing fields from memory** — resolve each against its
   actual DOI or publisher record, or rewrite the claim to not depend on it.

2. **All four authors need to explicitly approve the changed conclusions** — specifically
   Experiment B's reversed headline finding and the ensemble's loss of statistical
   significance. These are real reversals from what the original draft claimed, not
   wording adjustments.

Everything else on the submission checklist (figures, tables, abstract length,
reproducibility, ethics/competing-interest/generative-AI statements) is done — see
`submission/SUBMISSION_CHECKLIST.md` for the complete list of what's ready versus what
still needs author input (affiliation confirmation, ORCID, funding statement, suggested
reviewers).

## Folder contents

### manuscript/
- `KG-CBA_manuscript_revised.docx` — ready to upload; still needs continuous line numbers
  added in Word (Layout → Line Numbers → Continuous) and references reformatted to PLOS
  numbered/Vancouver style (currently Elsevier-style bracketed labels) — both listed as
  mechanical steps in the checklist, done *after* reference verification, not before.
- `manuscript_revised.md` — the Markdown source the .docx is built from.

### submission/
- `SUBMISSION_CHECKLIST.md` — **start here.** Complete status: done / blocking / needs
  author input / mechanical steps at submission time.
- `CHANGES.md` — every correction, with the original and corrected numbers side by side.
- `REFERENCE_AUDIT.md` — the reference-verification blocker in full detail.
- `COVER_LETTER.md` — drafted for PLOS Climate.
- `HIGHLIGHTS.md` — both PLOS plain-language-summary format and Elsevier-style highlights,
  for fallback venues.
- `REPRODUCE.md` — regenerate every number from raw data, ~45 minutes on one CPU core.

### figures_plos/
Fig01–Fig15, TIFF/LZW, 300 dpi, RGB — **upload these to PLOS**, not the PNGs. Seven were
downscaled from the working PNGs, which exceeded PLOS's width limit.

### figures/
The same 15 figures as full-resolution working PNGs (regenerated, RGBA flattened to RGB).

### code/
The complete pipeline, including everything the earlier package was missing (see
Reproducibility note below): `analysis.py`, `build_panel.py`, `clustered_stats.py`,
`continents.csv`, `deep_loco.py`, `experiment_b.py`, `figures_part1.py`,
`figures_part2.py`, `loco_classical.py`, `pso.py`, `rebuild_figures.py`,
`regen_enriched.py`, `run_arch.py`, `run_deep.py`, `train_enriched.py`, `train_final.py`.

### data/
- `raw/` — the original OWID downloads (`owid-co2-data.csv`, `owid-energy-data.csv`)
- `panel_clean.csv` — the harmonised analysis panel
- `enriched.npz`, `folds_enriched.pkl`, `meta_enriched.csv` — engineered features and
  cross-validation fold assignments
- `DATA_SOURCES.md` — provenance

### results/
Every table, out-of-fold prediction, and model checkpoint referenced in the manuscript —
including `oof_parts/`, which holds per-fold predictions and the actual trained Keras
checkpoints (`.keras`) for the Kaya-guided hybrid models, not just their outputs.

## Reproducibility — what changed here specifically

The original package could not actually be run: the classical-baseline script,
Experiment B's code, the enriched-panel builder, and every out-of-fold prediction file
and model checkpoint were missing, so `analysis.py` and `figures_part2.py` both failed on
a clean checkout. This revision adds every one of those back — `code/` now has 16 files
where it had 8, and `results/` now has 80 files (including the actual model checkpoints)
where it had 13. `submission/REPRODUCE.md` walks through regenerating every number from
the raw OWID downloads.

## Known limitations (already disclosed in the manuscript, Section 5.3)

Long constant-extension imputation affects 25 of 112 countries (sensitivity analysis on
the 87 lightly-imputed countries included); three fuel-share covariates derive from CO₂
accounts rather than energy balances (ablation bounds this at 0.6 points of median
error); conformal coverage is 81.9% against a 90% nominal target; PSO used a modest
30-evaluation budget; the ensemble composition was chosen after inspecting out-of-fold
results, which is why no significance is claimed for its margin.
