# SUBMISSION PACK — Paper 9

Contents: cover letter · highlights · significance statement · declarations · CRediT · reviewer guidance · submission checklist

Placeholders in `[brackets]` must be completed before submission.

---

# 1. COVER LETTER

[Date]

The Editors
PLOS Climate

Dear Editors,

We submit for your consideration **"Theory-guided machine learning for the temperature–growth damage surface: a specification audit and ground-truth-validated attribution across 133 countries."**

Climate damage estimates from country panels carry substantial policy weight, and they have repeatedly proved fragile to design choices that are reported only in part. Rather than adding another point estimate, this paper asks what such a panel can identify at all, and reports every claim alongside the evidence that would falsify it. Four findings follow, and we think each is of direct interest to your readership.

**Trend controls, not exposure weighting, decide identification.** We cross two exposure measures with three trend structures and report all six cells. The concave temperature–growth relationship is statistically invisible without country-specific trends (p = 0.74–0.89) and significant with them (p = 0.011–0.019) — essentially identically under area-averaged and city-centred exposure. This *reverses* the hypothesis with which we began, namely that correcting exposure mismeasurement would sharpen identification. We report the negative result prominently because the cell most easily omitted from such a grid is the one that settles the interpretation.

**A cheap plausibility screen caught a live data error.** Regressing national climatology on a quadratic in absolute latitude and flagging four-sigma residuals identified that a widely used compilation's series for Denmark aggregates the Kingdom of Denmark including Greenland, giving a 1951–1980 national mean of −17.9 °C. Excluding it moves the estimated growth optimum from 11.85 °C to 13.31 °C. We recommend the screen as routine practice for any constructed climate variable.

**The growth optimum is not identified; the sign in hot economies is.** A 500-replicate country-block bootstrap places the optimum anywhere in [1.7, 18.3] °C. What is stable is the sign: 99.6% of replicates are negative at 27 °C and all 500 at 29 °C and above. We report the uncomfortable interval rather than the convenient point estimate.

**Predictive fit is not evidence of attributional validity — and here is evidence against it.** On a synthetic panel whose generative process we specify in full, pure-geography placebos that enter no equation outrank the true temperature driver in 100% of 20 replications in the pooled panel and 0% after within-transformation. The pooled model has by far the better grouped cross-validated fit (R² = 0.739 against 0.028). We also quantify the cost of the remedy: within-transformation makes genuinely causal time-invariant drivers unattributable.

For Ghana and its Sahelian neighbours the policy content is the ordering, not the level: these economies sit deep in the declining region of every specification we estimated. As authors based in Ghana, we regard the exposure–incidence result as particularly consequential for how African climate risk is ranked in cross-country work.

We believe the paper fits PLOS Climate's scope in three respects: it addresses climate impacts and their distribution with an explicit Global South focus; its methodological contributions (the plausibility screen, the reporting of grouped out-of-sample performance, and the ground-truth attribution audit) are portable to any panel study coupling flexible learners with explanation methods; and its commitment to full reporting of negative and inconvenient results aligns with the journal's stance on research integrity. The complete pipeline reproduces every number and figure in the paper from raw inputs and has been verified to do so bit for bit from a clean environment; a verification script that re-derives all 139 reported quantities is included in the deposit.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere; that all authors have read and approved the submission and agree to the stated contributions; and that we have no competing interests. Data and code are publicly archived at https://github.com/samfozzy/kg-damage-surface-reproducibility under CC-BY.

The corresponding author is based at the CSIR Institute of Industrial Research in Accra, Ghana, and we request fee treatment under the journal's country-based equity provisions.

We would be glad to respond to any questions.

Yours sincerely,

**Samiuel C. Atuahene** (corresponding author)
Emerging Engineering Technologies Division, CSIR Institute of Industrial Research, Accra, Ghana
[email] · [phone] · ORCID [insert]

---

# 2. HIGHLIGHTS

*(Elsevier-style: five bullets, each ≤ 85 characters. Retain for fallback journals; PLOS does not require them.)*

- Trend controls, not exposure weighting, decide damage-function identification
- Complete 2×3 specification map: the omitted cell settles the interpretation
- Latitude screen catches a −17.9 °C national climatology error before estimation
- Bootstrap: optimum unidentified [1.7, 18.3] °C, but sign stable in hot economies
- Pooled SHAP ranks placebos above true drivers in 100% of ground-truth replications

---

# 3. SIGNIFICANCE STATEMENT

*(≈120 words. Use where a journal requests a plain-language significance or author summary.)*

Estimates of how much warming costs the world economy shape carbon pricing and climate policy, yet the headline numbers have twice in a decade had to be revised. We show why such estimates are fragile. Using 133 countries over sixty years, we find that whether the damage relationship is detectable at all depends on one modelling choice that is usually reported only in part — and not on the exposure-measurement problem most often blamed. We further show that the temperature at which growth peaks cannot be pinned down by this kind of data, though the harm to already-hot economies can. Finally, we demonstrate that a machine-learning model can fit the data well while attributing climate damage to longitude. Three low-cost diagnostics catch each failure.

---

# 4. DECLARATIONS

**Competing interests.** The authors declare no competing financial or non-financial interests.

**Funding.** [INSERT. If none: "This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors." If funded, state grant numbers and add: "The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript."]

**Ethics approval and consent.** Not applicable. This study analyses only publicly available, aggregate, country-level data and involves no human participants, human tissue, or animals.

**Consent for publication.** Not applicable.

**Data availability.** All input data are publicly available: FAOSTAT Temperature Change (annual national temperature anomalies, 1961–2022); Berkeley Earth land temperature compilations (1951–1980 climatologies, country and major-city series); Our World in Data GDP per capita (harmonised World Bank and Maddison Project series). The constructed panel, the complete analysis pipeline, all intermediate and final outputs, the figure-generation code and the verification script are archived at https://github.com/samfozzy/kg-damage-surface-reproducibility under a CC-BY 4.0 licence.

**Code availability.** The pipeline runs as six sequential scripts and reproduces every number and figure in this paper from the raw inputs. A verification script (`verify_strict.py`) re-derives all 139 reported quantities and confirms each against the manuscript text. Reproduction from a clean environment has been tested and returns bit-identical results, including the bootstrap.

**Declaration on the use of generative AI.** The authors used generative AI tools to assist with code development and with drafting and editing this manuscript. All analytical decisions, all interpretation of results, and all conclusions are the authors' own. The authors reviewed and verified all AI-assisted output, independently checked all cited references, and take full responsibility for the content of this article.

**Author agreement.** All authors have read and approved the final manuscript, agree to its submission to PLOS Climate, and accept responsibility for the contributions attributed to them below.

---

# 5. CREDIT AUTHOR STATEMENT

*(CRediT taxonomy. Each author must confirm their own line before submission.)*

| Author | Contributions |
|---|---|
| **Samiuel C. Atuahene** | Conceptualization; Methodology; Software; Formal analysis; Data curation; Validation; Visualization; Writing – original draft; Writing – review & editing; Project administration |
| **Hilda Amarfio** | Methodology; Validation; Investigation; Writing – review & editing |
| **Ekow Yaleh Quayson** | Data curation; Validation; Investigation; Writing – review & editing |
| **Adwoa Kwegyiriba** | Investigation; Resources; Writing – review & editing |
| **Francis Boateng Agyenim** | Supervision; Conceptualization; Writing – review & editing |

**Corresponding author:** Samiuel C. Atuahene, Emerging Engineering Technologies Division, CSIR Institute of Industrial Research, Accra, Ghana. [email]

---

# 6. SUGGESTED REVIEWERS — GUIDANCE

Journals often request 3–5 suggestions. **I cannot supply verified names and current affiliations, and you should not submit unverified ones.** Choose against these four profiles, then confirm each person's current institution and email from their own institutional page:

1. **A climate econometrician working on specification robustness in the temperature–growth panel literature.** Your §4.1 speaks directly to this work.
2. **A researcher on exposure measurement or population-weighted climate data**, ideally in the sub-national impacts literature — best placed to assess §3.2 and the incidence result.
3. **An explainable-AI methodologist working on attribution validation or benchmarking**, who can assess §3.8 and §4.5 independently of the climate application.
4. **An African or Global South climate-economy researcher**, for the regional incidence interpretation in §4.4.

Avoid anyone at your own institutions, recent co-authors, or anyone whose work you criticise directly. Where a journal permits opposed reviewers, consider whether the authors of any work whose framing you revise should be excluded — but note that PLOS asks for a reason.

---

# 7. SUBMISSION CHECKLIST

## Blocking — must be cleared before you upload

- [x] **Kotz, Levermann & Wenz (2024) status — RESOLVED.** Confirmed directly against Nature's own Retraction Note (DOI 10.1038/s41586-025-09726-0, 3 December 2025), PubMed, and Retraction Watch: formally retracted, not merely challenged. Reference [5] completed with the verified Matters Arising citation (Schötz, *Nature* 2025;644:E27–E30).
- [x] **All 25 references verified against live sources — RESOLVED.** Checked directly (publisher pages, PubMed, DOI resolution). All 25 confirmed genuine; zero fabricated.
- [ ] **Confirm the author list, order, affiliations, ORCID iDs and corresponding email.** Earlier drafts existed in four-author and five-author versions. Each author must confirm their CRediT line.
- [ ] **Insert the funding statement.**
- [x] **Data and code are publicly archived** at https://github.com/samfozzy/kg-damage-surface-reproducibility, cited in the Data Availability statement (manuscript, cover letter, and Section 4 above).
- [ ] **Optional strengthening**: deposit the same content to Zenodo or OSF for a DOI-bearing citation, more permanent than a GitHub link. Zenodo's GitHub-archiving integration works directly against the link above.
- [ ] **Confirm the two knowledge claims in §1.1** ("we know of no study that reports this crossing complete"; "as far as we are aware, not previously drawn"). These assert the limits of *your* knowledge — soften them if you are not comfortable.
- [ ] **Delete the red AUTHOR ACTION box on page 1** of the .docx.

## Content — done, but read before you sign

- [ ] Read §1.1, §4.1 and §5.1. The scientific framing changed during revision: the paper now reports that its founding hypothesis was wrong and discloses a coding error in §3.7. Make sure you would defend both in a seminar.
- [ ] Confirm you are comfortable with the Ghana damage figure (−3.99 pp/yr) being read as an ordering rather than a forecast, as §4.4 states.

## Mechanics — verified complete

- [x] Manuscript, 23 pages, figures embedded, sequential citation order 1→13
- [x] Abstract 287 words (PLOS cap 300)
- [x] Nomenclature table with all symbols populated
- [x] Four tables, no empty cells
- [x] Graphical abstract supplied
- [x] Highlights and significance statement supplied
- [x] All declarations present including the generative-AI statement
- [x] CRediT covering all five authors
- [x] Figures 300 dpi
- [x] Reference list: 25 entries, all cited, all with author lists
- [x] Data and code package with README and verification script
- [x] Pipeline reproduces bit for bit from a clean environment
- [x] 172 of 172 checks verified against regenerated results, including 33 that read the submitted .docx file directly for parity with the manuscript source

## Fee waiver

- [ ] Confirm current terms for PLOS Climate's country-based fee provisions on the journal site before uploading, and keep the corresponding author's Ghana affiliation as the submitting address. If the waiver does not apply as expected, the fallback ranking is: PLOS Sustainability and Transformation → Environmental Research: Climate (IOP) → Earth System Dynamics (Copernicus). A subscription journal (e.g. *Climatic Change*, *Environment and Development Economics*) costs nothing if you decline the open-access option.
