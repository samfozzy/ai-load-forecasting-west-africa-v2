# Paper 9 - Submission and reproducibility package

Theory-guided ML for the temperature-growth damage surface.

## Submission files
    DamageSurface_manuscript_revised.docx   main manuscript (25 pp, 14 figures)
    Cover_letter.docx                       cover letter to PLOS Climate
    SUBMISSION_PACK.md                      highlights, significance statement,
                                            declarations, CRediT, reviewer guidance,
                                            and the pre-submission checklist
    figs/GA_graphical_abstract.png          graphical abstract
    figs/F01-F13*.png                       manuscript figures, 300 dpi

## Run order
    python3 code/s01_panel_anchor.py        # panel, climatology screen, spec map, anchor
    python3 code/s02_cv.py                  # grouped CV with corrected ablation
    python3 code/s03_curves.py 500          # damage surface, support, bootstrap, damages
    python3 code/s04_audit.py               # self-specified DGP ground-truth SHAP audit
    python3 code/s05_figs.py                # figures F01-F13
    python3 code/s06_graphical_abstract.py  # graphical abstract
    python3 code/verify_strict.py           # 172 checks: manuscript AND the .docx

Rebuild the Word files with `python3 code/prep_body.py && node build_docx.js && node build_cover.js`.
manuscript.md is the single source of truth; never edit the .docx directly, or the two
will drift.

Stages 3 and 4 are checkpointed. Pass a second argument to cap wall-clock seconds
(e.g. `python3 code/s03_curves.py 500 200`) and rerun to resume; chunk boundaries do
not affect the output. Working directory must contain panel_burke2.csv (copy from data/).
Total runtime about 25 minutes on one core.

Verified: a clean-directory rerun reproduces every shipped result bit for bit, and
verify_strict.py then passes 172 of 172 checks, 33 of which read the .docx directly.

## Requirements
Python 3.12; numpy, pandas, statsmodels, scikit-learn, lightgbm, xgboost, shap, matplotlib,
python-docx. Word output additionally needs Node with the `docx` package.

## Seeds
42 throughout, except the bootstrap (1000 + b) and the simulation (42 + r).
