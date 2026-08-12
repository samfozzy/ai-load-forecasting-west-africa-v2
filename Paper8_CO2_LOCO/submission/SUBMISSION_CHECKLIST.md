# SUBMISSION_CHECKLIST.md

Target: **PLOS Climate** (fully open access; PLOS Global Equity means no fee for
Research4Life Group A countries, which includes Ghana). Verify current policy on the
journal site — the requirements below are from general knowledge and were not checked
online while this package was prepared.

---

## Ready — no action needed

- [x] **Manuscript text** — all corrections applied; every numeric claim cross-checked
      against the results files (25-point audit, zero failures)
- [x] **Author order** — S.C. Atuahene first and corresponding, F.B. Agyenim second;
      CRediT statement reordered to match
- [x] **Abstract** — 278 words (PLOS limit 300), unstructured
- [x] **Figures** — 15 figures, `figures_plos/Fig01.tif` … `Fig15.tif`, TIFF/LZW at
      300 dpi, all within PLOS bounds (789–2250 px wide, ≤2625 px tall, all under 10 MB).
      Seven were downscaled from the draft PNGs, which exceeded the width limit.
- [x] **Tables** — 12, all in-text and editable (not images)
- [x] **Data availability statement** — describes what is actually shipped, and now
      includes a real, live, public link (previously described contents with no URL —
      see "Mechanical steps" below for the fix and what still remains)
- [x] **Competing interests statement** — present
- [x] **Generative-AI declaration** — present and correctly scoped
- [x] **Reproducibility** — `build_panel.py` regenerates the analysis panel from the raw
      OWID downloads with maximum absolute difference 0.0 across all 3,808 country-years;
      11 of 13 models reproduce to three decimals
- [x] **Cover letter** — `COVER_LETTER.md`
- [x] **Highlights and plain-language summary** — `HIGHLIGHTS.md` (both formats, for PLOS and for Elsevier fallback venues)
- [x] **Ethics statement** — added; no human/animal subjects, aggregate public data only
- [x] **Acknowledgements** — added (data providers; author additions marked)
- [x] **Novelty statement** — new Section 2.4 states the five-axis gap explicitly and cites Table B3, which previously was never referenced from the main text

## Blocking — must be done before submission

- [x] **Verify the reference list.** DONE — all 55 entries checked against live sources.
      Zero fabricated references. Two real misattribution errors found and corrected in
      both the manuscript source and the .docx directly ([3]: Dittmer et al., not
      Rosenstock; [15]: R. Wang, not Fan et al.). One lower-priority entry ([43]) has an
      unconfirmed exact title match — worth a final check against EIA's site, not a
      blocker. Full detail in `REFERENCE_AUDIT.md`.
- [ ] **Re-run the pipeline locally** so the two Kaya-guided hybrid rows in Tables 1 and 2
      match your own hardware exactly. Follow `REPRODUCE.md`; total runtime ≈45 min on one
      CPU core.

## Author input required

- [ ] **Confirm affiliations.** The manuscript lists CSIR-Institute of Industrial Research
      for you. If your Premium Intelligence Networks and Systems affiliation should also
      appear, add it now — first-author affiliation ordering affects institutional credit
      and is awkward to change after acceptance.
- [ ] **Corresponding-author email and ORCID** — insert in the title block and cover letter
- [ ] **Funding statement** — a `## Funding` section now exists in the manuscript with a
      placeholder; fill in grant numbers or use the "no specific grant" wording
- [ ] **Suggested reviewers** — three to five, with affiliations and emails, no recent
      co-authors (placeholder in the cover letter)
- [ ] **Confirm all four authors approve** the revised text, particularly the changed
      conclusions on Experiment B and on the ensemble's significance

## Mechanical steps at submission time

- [ ] Add **continuous line numbers** and page numbers in Word
      (Layout → Line Numbers → Continuous). Pandoc cannot set these.
- [ ] Reformat references to **PLOS numbered (Vancouver) style**. The current list is in an
      Elsevier-style format and does not conform: bracketed labels instead of a numbered
      list, unabbreviated journal names, `https://doi.org/` instead of `doi:`, and three
      entries that truncate the author list before six names. See `REFERENCE_AUDIT.md`
      section F. Do this after verification, via a reference manager's PLOS style file.
- [ ] Upload each figure as a **separate file**; run PLOS's PACE tool to confirm compliance
- [ ] Check figure **captions are in the manuscript text**, not embedded in the image files
- [ ] Confirm the **preprint** position (PLOS permits preprints; posting one is optional)
- [x] **Data and code are now actually linked**, not just described. The manuscript
      previously said "the supplementary repository contains..." with no URL at all —
      PLOS requires describing *where* data can be found, which an undescribed location
      cannot satisfy. Fixed: https://github.com/samfozzy/kg-cba-loco-co2-reproducibility
      is now live, public, and cited directly in the Data and Code Availability section
      (in both the manuscript source and the .docx itself).
- [ ] **Still pending, not done by the above**: deposit the same content in a
      **permanent repository with a DOI** (Zenodo or OSF) and cite that DOI instead of
      (or alongside) the GitHub link — a bare GitHub link is weaker than a DOI, since
      GitHub repos can be renamed, moved, or deleted in ways a DOI can't. Zenodo has a
      one-click GitHub-repository-archiving integration that would work directly against
      the link above.

## Known limitations, disclosed in the manuscript

These are stated in Section 5.3 and need no further action. They are listed here so no one
is surprised by a referee raising them:

1. 25 of 112 countries entered the panel through long constant extension of covariate
   series; a sensitivity analysis on the 87 lightly-imputed countries is reported
2. Three fuel-share covariates derive from CO₂ accounts rather than energy balances;
   the ablation bounds this at 0.6 percentage points of median error
3. Conformal coverage is 81.9% against a 90% nominal level, attributed to
   non-exchangeability under grouped sampling
4. PSO used a modest budget (30 evaluations) on a single fold's inner split
5. The ensemble composition was chosen after inspecting out-of-fold results, which is why
   no significance is claimed for its margin over ridge
6. Experiment B conclusions concern annual national aggregates at 1–5 year horizons only

## If PLOS Climate declines

Next venues, in order: **Carbon Balance and Management** (Springer, fully OA — the most
topically precise fit, built for GHG inventory and MRV methodology) and **Environmental
Research Letters** (IOP, fully OA — highest profile, more selective, would need tighter
cutting). Second tier: *Environmental Data Science* (Cambridge) for the LOCO protocol
argument specifically, or *Scientific Reports* as a broad, safe option.
