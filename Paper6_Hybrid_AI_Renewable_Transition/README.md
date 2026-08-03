# Hybrid AI for Renewable Energy Transition Forecasting — Full Project Package

## Contents
- manuscript/ — manuscript.docx (final, 26 pages), manuscript.pdf, and the Node.js
  source (helpers.js, build_main.js, part_*.js, math_equations.js) that generates
  the .docx. Re-run with `node build_main.js` after editing any part_*.js file.
  All 36 equations are now NATIVE, EDITABLE Word equations (OMML), built in
  math_equations.js, not images. They can be double-clicked and edited directly
  in Word/LibreOffice like any other equation object.
- submission_documents/ — cover_letter.docx, highlights.docx, credit_author_statement.docx.
- data_raw/ — the 17 original OWID CSV files as uploaded.
- data_processed/ — global_annual.csv, country_panel.csv, cagr_table.csv.
- scripts/ — all 11 Python analysis scripts in run order, plus style.py.
- figures/ — all 16 final figure PNGs (300 dpi), used for the 16 non-equation
  figures only. Figure 7 was rebuilt with verified non-overlapping coordinates.
- equations/ — the original 36 rendered equation PNGs + equations_manifest.json
  (LaTeX source for each). These are now RETAINED FOR REFERENCE ONLY; the
  manuscript itself uses native math (see math_equations.js), not these images.
- model_outputs/ — walk-forward predictions, accuracy metrics, forecasts,
  feature importances, logistic-diffusion fits.

## Before submitting
Find-and-replace the bracketed placeholders (author names, affiliation, email,
journal name, date, reviewer suggestions) consistently across manuscript.docx
and all three submission documents.

## Known limitation
The reference list (19 entries) covers only sources the author could personally
verify are real. It is not a systematic, database-searched review of the
2022-2026 applied literature. See manuscript Sections 2.5 and 8.
