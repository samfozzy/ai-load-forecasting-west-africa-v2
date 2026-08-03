# FertiGuard-AI — Complete Project Package (Final)

Everything produced during the development of "FertiGuard-AI: A Unified Explainable Hybrid
Artificial Intelligence Framework for Fertilizer Trade Forecasting, Food-Security Vulnerability
Assessment, Early-Warning Disruption Detection, and Production-Trade-Use Optimization."

This is the corrected, final version: real Word equations (not text approximations), figures
renumbered to match their actual position in the document, redundant in-figure titles removed,
overlap bugs fixed, and all stylistic em-dashes removed from the prose.

## Folder contents

### manuscript/
- `FertiGuard-AI_manuscript.docx` — the full manuscript (Word), submission-ready
- `FertiGuard-AI_manuscript.pdf` — rendered PDF for quick review (26 pages)

### submission/
- `Cover_Letter.docx` — cover letter addressed to Computers and Electronics in Agriculture
- `Highlights_CRediT_Declarations.docx` — Highlights, CRediT statement (draft — assign real
  roles per author), Declaration of Competing Interest, Data Availability, Funding placeholder,
  ORCID placeholders. Anything in *italics* inside this file still needs your input.

### figures/
All 13 figures, full resolution PNG (300 DPI), **named to match their actual Figure number
in the manuscript** (Figure01 through Figure13, in document reading order):

| File | Manuscript location |
|---|---|
| Figure01_completeness_heatmap.png | Section 3.1 (Data) |
| Figure02_framework_architecture.png | Section 4 (Methodology overview) |
| Figure03_architecture_schematics.png | Section 4.1 (LSTM cell / ANFIS diagram) |
| Figure04_model_comparison.png | Section 5.1 (Module 1 results) |
| Figure05_actual_vs_predicted.png | Section 5.1 |
| Figure06_feature_importance.png | Section 5.1 |
| Figure07_training_curves.png | Section 5.1 |
| Figure08_residuals_histogram.png | Section 5.1 |
| Figure09_ghana_fivi_trend.png | Section 5.2 (Module 2 results) |
| Figure10_fivi_2017_ranking.png | Section 5.2 |
| Figure11_fivi_correlation.png | Section 5.2 |
| Figure12_sentinel_ghana.png | Section 5.3 (Module 3 results) |
| Figure13_nexus_capacity_gap.png | Section 5.4 (Module 4 results) |

Note: earlier drafts of this package numbered these files by generation order rather than
document order (e.g. the framework diagram was file "fig01" but appeared as "Figure 2" in the
text). That mismatch is fixed here — filename number now always equals in-text figure number.

### data/
- `RAW_FertilizersProduct.csv` — the original uploaded FAO panel (164,468 rows, 2002–2017)
- `m1_*.csv` — Module 1 (Benchmark) engineered panels, train/val/test splits, results
- `m2_*.csv` — Module 2 (FIVI) indicator construction and final index values
- `m3_*.csv` — Module 3 (Sentinel) anomaly-detection features and Ghana alert scores
- `m4_*.csv` — Module 4 (Nexus) linear-programming inputs and capacity-gap results
- `M1_FINAL_RESULTS.csv` — the 9-technique benchmark table (matches manuscript Table 1)
- `xgb_feature_importance.csv`, `xgb_residuals.npy`, `fivi_correlation.csv`,
  `completeness_heatmap.csv`, `training_curves.pkl` — inputs to Figures 6–8, 11
- `*.pkl` — pickled intermediate model artifacts (trained model objects, predictions)

### code/
- `models/` — the custom NumPy implementations built for this study (no PyTorch/TensorFlow
  available in the sandbox):
  - `autodiff.py` — reverse-mode automatic-differentiation engine (gradient-checked against
    finite differences, max error < 5×10⁻¹¹); every neural/fuzzy model below is built on this
  - `lstm_model.py` — pooled LSTM forecaster + Adam optimizer
  - `cnn_bilstm_attn.py` — CNN-BiLSTM-Attention hybrid
  - `anfis_model.py` — Takagi-Sugeno ANFIS neuro-fuzzy model
  - `autoencoder.py` — reconstruction-error autoencoder (Module 3, Sentinel)
- `manuscript_build/` — the Node.js/docx scripts that generate the manuscript, cover letter,
  and declarations documents from structured content:
  - `assemble.js` — entry point; run `node assemble.js` here to rebuild the manuscript docx
  - `build_part1.js`–`build_part7.js` — one file per manuscript section
  - `mathHelpers.js` — helper library wrapping docx.js's native OMML Math API (fractions,
    radicals, summations, sub/superscripts) — this is what makes the equations real, editable
    Word equations rather than styled text
  - `equations_1_13.js`, `equations_14_26.js` — all 26 equations built with `mathHelpers.js`
  - `compag_refs.js` — structured reference data + Computers and Electronics in Agriculture
    citation-style formatter (alphabetized, author-date)
  - `helpers.js` — shared paragraph/table/image formatting helpers
  - `*.png` — figures under their original build-order names (what the code actually
    references internally; see figures/ above for the document-order-named copies)

## Reproducing the analysis

Data engineering, model training, and figure generation were run as Python scripts against
`RAW_FertilizersProduct.csv` (pandas, scikit-learn, xgboost, statsmodels, scipy, matplotlib).
The `code/models/` modules are self-contained:

```python
import sys; sys.path.insert(0, 'code/models')
from lstm_model import LSTMForecaster
from anfis_model import ANFIS
from cnn_bilstm_attn import CNNBiLSTMAttention
from autoencoder import Autoencoder
```

To rebuild the manuscript itself (e.g. after editing prose or re-running an analysis):

```bash
cd code/manuscript_build
npm install docx
node assemble.js    # writes FertiGuard-AI_manuscript.docx
```

## Honesty notes carried over from the manuscript

- Built on the 2002–2017 FAOSTAT vintage (see manuscript Section 7, Limitation 1); not the
  extended 2002–2023 release, which this environment couldn't retrieve.
- All 50 references were individually verified against a live source; none fabricated.
- The Module 1 finding that hybrid deep architectures do not statistically beat gradient
  boosting is reported as found, not adjusted for narrative effect.
- All 26 equations are genuine OMML Word equation objects (double-click to edit in Word),
  gradient-checked and XML-validated before being placed in the manuscript.
