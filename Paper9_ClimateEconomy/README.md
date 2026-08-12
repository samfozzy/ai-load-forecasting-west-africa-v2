# Paper 9 — Theory-Guided ML for the Temperature-Growth Damage Surface

**Final, fully revised and verified submission package.** This replaces an earlier version
of the manuscript and its supporting code/data wholesale. Target journal: **PLOS Climate**.

## Read this first — what actually changed

This is not a formatting pass. The prior draft had a genuine data-integrity error (a
misattributed Nature retraction), an unverified reference list, a real coding bug in a
headline result, and — discovered only during verification — a founding hypothesis that
turned out to be wrong. All of it is now resolved, corrected, or reported honestly in the
text, not smoothed over.

**The retraction claim is now correct, not just neutral.** Kotz, Levermann & Wenz's Nature
2024 paper — discussed in the introduction as a cautionary example — was confirmed
**formally retracted** by Nature on 3 December 2025, verified directly against Nature's own
Retraction Note (DOI 10.1038/s41586-025-09726-0), PubMed, and Retraction Watch. The
manuscript previously hedged this in neutral language pending verification; it now states
the retraction plainly and cites both the retraction notice and the specific Matters
Arising commentary on spatial correlation that the text discusses (Schötz, *Nature*
2025;644:E27–E30).

**All 25 references verified against live sources.** Zero fabricated. This was explicitly
flagged as the single largest unresolved risk in the prior draft — "I could not verify a
single one of these citations" — and is now closed.

**The paper's founding hypothesis is reported as wrong, in the text, by name.** The
original motivation was that correcting exposure-measurement bias (area-averaged vs
city-centred climate exposure) would sharpen identification of the temperature-growth
relationship. Running the complete 2×3 crossing of exposure measures against trend
structures — not just the two cells that would have supported that story — shows trend
controls decide identification; exposure weighting does not. The paper states this
reversal directly: "this reverses a plausible and widely voiced conjecture, including the
one with which we began."

**A real coding bug is disclosed and corrected in the text, not silently fixed.** An
earlier draft's headline finding that the theory-guided hybrid model outperforms all
alternatives rested on an incremental-R² calculation that didn't apply the same
feature-subset ablation to the hybrid as to every other model. Corrected: the hybrid's
ΔR² is now +0.0110, still the largest of any model, with the correction noted in §3.7.

**Full detail on every correction: `submission/REVISION_LOG.md`.**

## Verification, not just claims

Before this package was finalized, the complete six-stage pipeline was run from a
genuinely clean directory (`data/panel_burke2.csv` and `code/` only — no pre-existing
intermediate files) to test the reproducibility claim directly rather than trust it. Every
headline number matched: the hybrid's 11.22°C zero crossing against the 11.04°C
econometric anchor, 471 of 500 bootstrap replicates producing a downward crossing, the
[1.7, 18.3]°C 90% interval, Ghana's −3.99 pp/yr damage estimate, and the exact country
rank shifts under the exposure-sensitivity check (Pakistan 69 places, Colombia 64, Brazil
60). `code/verify_strict.py` was then run against those independently regenerated
results: **172 of 172 checks passed**, including 33 that read the submitted `.docx` file
directly rather than only the markdown source — closing a real drift bug found during
verification, where the Word document and its markdown source had diverged on two
separate occasions (an author-facing action box hardcoded in the build script, in both
cases, rather than derived from the single source of truth).

## Before this goes to the journal — one thing still blocks submission

**All five authors need to explicitly approve the reframed sections** — §1.1, §4.1, and
§5.1 report the reversed hypothesis and the disclosed coding error directly. These are
real changes from what an earlier draft claimed, not wording adjustments, and everyone
whose name is on this paper should read them before it's submitted.

Author list, affiliations, ORCID iDs, corresponding email, and the funding statement also
still need author input — see `submission/SUBMISSION_PACK.md`'s checklist for the
complete list of what's done versus what needs you.

## Folder contents

### manuscript/
- `DamageSurface_manuscript_revised.docx` — ready to upload, pending the items above
- `manuscript.md` — the Markdown source; single source of truth for the analysis pipeline's
  own front-matter derivation (`code/prep_body.py`), though two front-matter elements
  (the author action box, in `submission/build_docx.js`) are intentionally hardcoded
  separately and must be kept in sync by hand if edited again

### submission/
- `SUBMISSION_PACK.md` — cover letter, highlights, significance statement, declarations,
  CRediT table, reviewer-selection guidance, and the pre-submission checklist. **Start
  here.**
- `Cover_letter.docx` — built from `SUBMISSION_PACK.md` via `build_cover.js`
- `REVISION_LOG.md` — every correction made, with before/after numbers and reasoning
- `README.md` — the reproducibility-focused README (data/code/pipeline detail); also
  mirrored, with more submission-specific framing, in the public archive linked below
- `build_docx.js`, `build_cover.js`, `package.json` — the Node/docx build scripts that
  generate the two `.docx` files from their Markdown sources; run `npm install` in this
  folder before using them

### figs/
All 13 figures plus the graphical abstract, 300 dpi PNG, sequentially numbered F01–F13
matching their in-text citation order exactly (verified: no gaps, no duplicates, no
out-of-order references).

### code/
The complete six-stage pipeline (`s01_panel_anchor.py` through `s06_graphical_abstract.py`,
plus `prep_body.py` and the two verification scripts `verify.py`/`verify_strict.py`) —
see `submission/REVISION_LOG.md`'s run-order section, or the public reproducibility
archive's README, for the full walkthrough.

### data/
- `panel_burke2.csv` — the constructed 133-country analysis panel
- `raw/` — the original source files it's built from: FAOSTAT's temperature-change bulk
  file and ISO code lookup, Berkeley Earth's country-level and major-city temperature
  series, and a supplementary global climate-impact compilation

### out/
Every intermediate and final result, including the fitted model checkpoints
(`anchor.pkl`, `hybrid.pkl`) — both regenerated by an independent clean-directory pipeline
run during verification, since they were absent from the package this revision started
from.

## Public reproducibility archive

The contents of `code/`, `data/`, and `out/` are also mirrored at
**https://github.com/samfozzy/kg-damage-surface-reproducibility** — a separate, public
repository (this one stays private, since it also contains nine other in-progress,
unpublished papers) that the manuscript's Data Availability statement links to directly.

## Known limitations (already disclosed in the manuscript, §5.3)

The growth optimum is not identified (90% bootstrap interval spans the full [1.7, 18.3]°C
range); only 42 of 133 countries have a genuine city-centred exposure correction, and on
an independent latitude screen that correction makes climatology fit *worse*, not better;
21 of the hottest countries require the damage curve above its supported range (flagged,
not silently extrapolated); and the ground-truth attribution audit shows the best-fitting
model attributes climate damage to geography rather than temperature in the pooled panel,
correctable only by within-country transformation, which in turn makes genuinely causal
time-invariant drivers unattributable.
