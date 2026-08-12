# Paper 9 — Revision log

Every item from the submission-readiness review, and what was done about it. Items marked **OPEN** need you; everything else is done and reflected in the revised manuscript, figures and code.

---

## Part 3 — Blocking issues

**B1. Retraction claim — OPEN, and it is the one thing you must do first.**
I have no way to verify this. The manuscript has been rewritten in neutral language throughout: "subject to a published methodological challenge concerning the treatment of spatial dependence and the resulting uncertainty intervals." This is defensible whether or not a retraction occurred. Reference [4] carries a verification flag and reference [5] is a placeholder for the Matters Arising. **Do not substitute retraction language unless you have personally seen the retraction notice on nature.com.** A red action box on page 1 of the .docx reminds you; delete it before submission.

**B2. Hybrid ΔR² bug — FIXED.**
`cv_scores()` now applies the feature subset to every model including the hybrid, whose backbone reduces to the largest representable subset of equation (4) when its theory inputs are withheld. The hybrid's ΔR² is now **+0.0110**, the largest of any model, replacing the artifactual 0.0000. Table 2 is corrected. A one-sentence note in §3.7 records the correction, which is the honest thing to do and costs nothing.

**B3. Code/results mismatch — FIXED.**
The pipeline is now five sequential scripts that reproduce every number and figure from the raw inputs. The direct `X[:,0] += 2` damage computation is gone; damages come from genuine curve integration (equation 6), which is what §3.6 claims. Raw code listings have been removed from the appendix and replaced by algorithm pseudocode plus a software-environment section.

---

## Part 4 — Scientific weaknesses

**S1. Bootstrap B = 40 → FIXED at B = 500.** The loop is checkpointed and resumable, so it runs on one core without a time limit forcing an early exit.

**S2. Dropped replicates — FIXED.** 471 of 500 replicates (94%) produce a downward zero crossing; the 29 that do not are counted and reported in the text, the caption of Figure 7 and the released outputs.

**S3. "Declines monotonically" — FIXED and turned into a result.** The text states plainly that the curve is *not* monotonic, names all three upward steps (18, 22, 28 °C), and identifies them as **partial-dependence artefacts rather than sparse support** — the 22 and 28 °C points sit in the densest part of the sample. Two diagnostics back this: the locally supported curve is smoother (mean absolute second difference 0.081 against 0.158) and shows no step at 22 or 28 °C, and the theory backbone produces three steps against twelve for the unguided learner.

**S4. T\* interval spans the domain — FIXED by reframing.** The 90% interval is now [1.7, 18.3] °C and the paper states outright that the optimum is not identified. In its place, a new panel (Figure 7b) reports what *is* identified: the share of replicates with a negative marginal effect, which is 1.00 above 27 °C. This is a weaker claim and a defensible one.

**S5. Grid quantisation — FIXED.** Grid refined from 16 points at 2 °C to 31 points at 1 °C, and the zero crossing is obtained by linear interpolation rather than grid-cell assignment.

**S6. Ground truth — REBUILT.** The external synthetic file is gone. §3.8 writes out the generative process in full (equation 7) with stated coefficients, and the audit is replicated over 20 independent draws. Two design choices make it a real test rather than a demonstration: a *time-varying* placebo, so within-transformation is not mechanically advantaged, and a *static* true driver, so the cost of the remedy is measured. Results: placebos outrank the true temperature driver in **100%** of pooled replications and **0%** of within-transformed ones, while grouped-CV R² falls from 0.739 to 0.028. The better-fitting model is the unfaithful one — which is a sharper punchline than the original.

**S7. Partial-dependence extrapolation — ADDRESSED.** Both forms of the curve are now reported (partial-dependence and locally supported), the support histogram is plotted, and §5.3 states that the mitigation is diagnostic rather than a repair.

**S8. Damage framing — FIXED.** "An ordering of exposure rather than a forecast of levels" now appears in the abstract, not only in §4.4. §4.4 opens with **These are not forecasts** in bold.

**S9. Omitted variables — SOFTENED.** The claim that omission "plausibly attenuates" has been withdrawn. The limitation now states that correlated omitted regressors can bias in either direction and that we cannot say which obtains here.

---

## New problems found while fixing the old ones

These were not in the original review. Both are material.

**N1. The exposure claim does not survive — CONTRIBUTION REWRITTEN.**
Your Table 1 tested area+FE, adjusted+FE and adjusted+FE+trends, but never area+FE+trends. Running that missing cell on your original sample gives β₂ = −0.0288, p = 0.018, T\* = 11.58 — statistically indistinguishable from the adjusted version. **Trend controls decide identification; exposure weighting does not.**

The paper now reports the complete 2 × 3 crossing (Table 1, Figure 4) and states the negative result directly, including the sentence "this reverses a plausible and widely voiced conjecture, including the one with which we began." The exposure correction is redeployed where it does bite: **incidence**. Recomputing every country's impact under the other exposure measure moves Pakistan 69 rank places, Colombia 64, Brazil 60. That is Figure 10, and it is a genuine result.

Two supporting diagnostics are new. Only **42** of 133 countries are actually adjusted (not 49). And on an independent latitude screen the correction makes the climatology *worse* (residual SD 3.12 → 3.39 °C) — Berkeley major-city series are read from gridcells, so Santiago appears at 5.85 °C and Bogotá at 20.24 °C. The measure is therefore described throughout as **city-centred**, never as population-weighted.

**N2. Denmark's climatology was wrong — COUNTRY EXCLUDED.**
Berkeley Earth's Denmark country series aggregates the Kingdom of Denmark including Greenland, giving a 1951–1980 mean of **−17.85 °C** against a Danish national mean near +8 °C. Denmark appeared in your Table B2 as a cold economy gaining +0.77 pp.

A latitude-based plausibility screen is now part of the method (§3.2, Figure 3b): regress the climatology on a quadratic in |lat| and flag |z| > 4. Denmark is the only country flagged, at z = −5.5; every other large residual has a physical explanation. Denmark is excluded and documented.

Dropping it **improves everything**. The full-sample optimum moves to **13.31 °C**, essentially on the canonical benchmark, p falls from 0.023 to 0.013, and the hybrid's zero crossing (11.22 °C) now agrees with the econometric anchor (11.04 °C) instead of diverging. §5.1 explicitly declines to treat the agreement with Burke as corroboration, since the bootstrap interval is far too wide for that.

**Also removed:** the "Russia +9.5 °C" claim. Russia is not in the panel and never enters a regression.

---

## Part 5 — Numerical and internal-consistency errors

| # | Status |
|---|---|
| C1 | FIXED. All marginal-effect figures now trace to one source. −1.58 pp per °C at 25 °C, −2.07 at 30 °C, consistent across abstract, §4.2 and conclusion. |
| C2 | FIXED. Panel period stated as 1962–2022 everywhere. |
| C3 | FIXED. 133 countries in the panel, 131 in the damage table. Denmark excluded by screen, Côte d'Ivoire for missing latitude, Burundi and Costa Rica for no post-2013 data — all named in Appendix D. |
| C4 | FIXED. Tables are generated programmatically; empty cells render as an em dash, not a stray comma. |
| C5 | FIXED. The Nomenclature symbol column is populated with Unicode symbols that survive conversion. |
| C6 | FIXED. §4.3 now states plainly that four of six models have negative R². |
| C7 | FIXED. Columns renamed `T_now_adj` / `T_now_area` and computed transparently as baseline plus 2013–2022 mean anomaly. |

**New:** 21 of the hottest countries need the curve above 30 °C, where integration holds the last value flat. This is conservative (the curve is still declining) but it is extrapolation, and it is now flagged in the text and carried as an `in_support` column in the released table.

---

## Part 6 — Mechanics and compliance

**Figures.** All 13 regenerated at 300 dpi and renumbered so that first citation is strictly sequential 1→13. The framework diagram moved to §3.4 where it belongs. Filenames match manuscript numbering (F01–F13, no gap). Figures are embedded in the .docx with numbered captions.

**Front matter.** Five authors with superscript affiliations, corresponding-author line, ORCID line. Placeholders are bracketed and flagged in the action box. **Confirm the author list — this is still open.**

**Back matter.** CRediT now covers all five authors. Funding statement added (needs your text). Competing interests, ethics, data availability and code availability all present. **The generative-AI declaration is now in the .docx**, where it was missing before.

**References.** Rebuilt from 58 entries to 25. All four uncited entries removed. Every entry now has an author list — the 15 author-less entries and the two bare PMC identifiers are gone. The ~30 CO₂-forecasting references, which were off-topic for a damage-function paper, have been replaced with the climate-econometrics literature the paper actually engages: Newell–Prest–Sexton, Kalkuhl–Wenz, Dell–Jones–Olken, Carleton–Hsiang, Hsiang, Nordhaus, Diffenbaugh–Burke.

> **I could not verify a single one of these citations.** I have no search access, and I assembled them from memory of canonical works in the field. They are far more likely to be real than what they replaced, but "more likely" is not good enough for a submission. Check every entry against its DOI before you send this anywhere.

**Length.** Abstract cut from 373 to **276 words** (under the PLOS 300 cap). Body ~7,000 words, up from 4,350, because the new specification map, support diagnostics and audit all needed space.

**Format.** Code listings removed from Appendix C, replaced by algorithm pseudocode (A1–A5) and a software-environment note. Escaped `T\*` artifacts fixed — `T∗` now uses U+2217 so it survives Word conversion without being read as italic markup.

---

## Part 7 — Remaining work order

1. **Verify the Kotz status.** One hour. Everything downstream depends on it.
2. **Verify all 25 references against their DOIs.** Tedious, unavoidable, highest residual risk.
3. **Confirm authorship, affiliations, ORCIDs, corresponding email.**
4. **Write the funding statement.**
5. **Deposit `Paper9_revised_package.zip` to Zenodo or OSF** and paste the DOI into Data Availability.
6. **Read §4.1 and §5.1 carefully.** The scientific framing changed. You need to agree with it before you sign your name to it.
7. Format to PLOS Climate author guidelines and confirm the waiver in writing with the editorial office.

Items 1–3 are blocking. Items 4–7 are a day's work.

---

## What is in the package

```
code/   s01_panel_anchor.py    panel, screen, specification map, FWL, anchor
        s02_cv.py              grouped cross-validation with corrected ablation
        s03_curves.py          damage surface, support, B=500 bootstrap, damages
        s04_audit.py           self-specified DGP and ground-truth SHAP audit
        s05_figs.py            all 13 figures
        prep_body.py           markdown → Word body conversion
data/   panel_burke2.csv, raw inputs
out/    every intermediate and final result as CSV / JSON / NPZ
figs/   F01–F13 at 300 dpi
```

Run order is s01 → s02 → s03 → s04 → s05. Stage 3 is checkpointed: rerun it and it resumes. Total runtime on one core is roughly 25 minutes.

---

## One editorial note

The paper is better than it was, but it is better in a way you should look at squarely before submitting. It used to claim that fixing exposure measurement rescues the damage function. It now claims that this plausible idea is wrong, that trend controls do the work, and that the optimum everyone reports is not identified at all. It reports a negative result about its own original hypothesis, and it reports its own coding error in §3.7.

That is a harder paper to sell and a much more defensible one. It is also, given the moment this literature is in, the paper more worth writing.


---

## Final audit (run after the revision was assembled)

A strict verification script (`code/verify_strict.py`) recomputes every numeric claim in
the manuscript from the stored results and confirms both that the value matches and that
the string appears. **139 checks, 0 failures.** It caught four errors that had survived the
revision, all now fixed:

1. **Sign-stability was overclaimed.** The draft said the marginal effect is negative in
   100% of replicates above 27 °C. It is 99.6% at 27 °C and 99.8% at 28 °C; unanimity is
   reached only at 29 °C. Corrected in the abstract, §4.2, §5.1, the conclusion and the
   Figure 7 caption. This was precisely the kind of overclaim the paper argues against.
2. **The monotonicity explanation was wrong.** The draft attributed the curve's steps to
   sparse support. The 22 and 28 °C steps sit in the densest part of the sample (1,467 and
   2,242 observations within 2 °C), and there were three steps, not two. Rewritten as a
   partial-dependence artefact, with the smoothness comparison and the hybrid-vs-unguided
   contrast as evidence — a stronger point than the original.
3. **"Four of six" models had negative out-of-sample R².** It is five of six.
4. **Africa's continental mean** was stated as −3.14 pp; it is −3.15.

Also fixed: five orphaned references (21–25) are now cited in the text, one Table 1
coefficient was rounded wrongly (−0.0318 → −0.0317), the 133/134/131 country counts are
now reconciled explicitly in §3.1 and Appendix D, and ambiguous `[0, 30]` interval notation
was removed so it cannot be misread as a citation.


---

## Third audit (full-materials review)

A third pass reviewed the prose, the figures and the reproducibility of the pipeline —
the things the numeric script cannot see. Six further issues found and fixed:

1. **The sign-stability overclaim had survived as a paraphrase.** The contributions list in
   the Introduction still read "identified with complete stability across replicates." The
   numeric script had not caught it because it checks numbers, not synonyms. Rewritten to
   the exact figures. A wording scan for every variant ("every replicate", "100%",
   "unanimous", "always") now confirms each instance is accurate.
2. **An unverifiable novelty claim.** "A design the prior literature has not reported
   completely" asserts something about the whole literature that I cannot verify. Replaced
   with a claim about what this paper does, not what others failed to do. Same for an
   assertion about others' motives in §2.2.
3. **Figure 8's title contradicted the text.** It read "no model beats the mean," but ridge
   is +0.0004. Retitled to "six of seven models fall below the mean," with ridge annotated.
4. **Figure 8(b) was unreadable.** The MLP's −9.0 pp squashed the informative comparison
   into invisibility. Rescaled with the MLP marked off-scale, so the actual finding — the
   hybrid at +1.10 against the random forest's +0.78 — is now visible.
5. **Figure 3 had overlapping country labels.** Replaced fixed offsets with a repulsion
   routine and leader lines; panel (b) now labels only the flagged country and summarises
   the runners-up.
6. **Five of six / five of the six.** Clarified that the count refers to the six individual
   models, since the figure shows seven bars including the ensemble.

**Reproducibility test.** The full pipeline was rerun from a clean directory containing only
`panel_burke2.csv` and `code/`. Results match the shipped outputs **bit for bit**: the same
T\* to four decimals (11.2189), the same 471 of 500 crossings, the same 90% interval
[1.66, 18.32], identical bootstrap curve arrays, and identical country damages (Ghana
−3.9916). The audit then passed all 139 checks against the independently regenerated
results. The checkpointing is deterministic — chunk boundaries do not affect output.


---

## Fourth pass — submission pack, novelty prominence, and a root-cause fix

**Novelty made prominent, not larger.** Every claim stays inside what the data support; they
have simply stopped being buried. Added: a sharpened opening sentence to the abstract that
states the contribution in sentence one; a new **§1.1 "What is new here"** listing five
specific departures from existing practice, each at the strength the evidence supports; a
closing paragraph in §6 on the portable methodological significance; a four-panel
**graphical abstract**; and **highlights** on page 1.

Two novelty claims in §1.1 are hedged as knowledge claims ("we know of no study that
reports this crossing complete"). These assert the limits of *your* knowledge, not a fact
about the literature, and item 6 of the action box asks you to confirm or soften them.

**Submission pack created** (`SUBMISSION_PACK.md` plus `Cover_letter.docx`): cover letter to
PLOS Climate, five highlights, a 120-word plain-language significance statement, complete
declarations, a CRediT table for all five authors, reviewer-selection guidance, and a
blocking/verified checklist.

**A root-cause defect found and fixed.** The abstract, keywords and nomenclature were
**hardcoded in the Word builder** rather than read from `manuscript.md`. That meant the
`.docx` still carried the retired overclaim — "every replicate is negative above 27 °C" —
even though the markdown had been corrected two passes earlier. Two sources of truth, one
of them stale, and every check to that point had been running against the wrong one.

Fixed twice over: `prep_body.py` now derives the front matter from `manuscript.md`, so there
is a single source of truth; and `verify_strict.py` gained a **DOCX parity stage** that reads
the submitted Word file directly and asserts that every retired claim is absent, every
corrected claim is present, and the structure is intact. Total: **172 checks, 0 failures**,
of which 33 test the Word file rather than the markdown.

A follow-on regression — nomenclature symbols reverting to raw LaTeX once the front matter
changed source — was caught by the same parity stage and fixed.
