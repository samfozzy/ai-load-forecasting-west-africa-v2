# Cover letter

*Draft for submission to PLOS Climate. Insert date, editor name if known, and your ORCID
and institutional email before sending.*

---

Dear Editors,

We submit for your consideration a research article titled **"Kaya-guided hybrid deep
learning for leave-country-out estimation of national CO₂ emissions: a 112-country
benchmark with country-clustered inference, conformal uncertainty, and explainable AI."**

Article 13 of the Paris Agreement obliges every party to report national greenhouse-gas
inventories, yet many non-Annex I countries cannot yet do so completely or on time, and
independent assessments find the largest inter-source discrepancies exactly where
statistical capacity is lowest. Machine learning is increasingly proposed as a gap-filling
remedy, but the evidence base has been built on evaluation designs that do not match the
problem: models are usually validated on countries whose emission history is already
observed, naive baselines are rarely reported, and significance is almost always assessed
by treating each country-year as independent.

Our study addresses all of these. We reframe the task as *leave-country-out* estimation —
predicting a country's per-capita CO₂ from energy and socioeconomic covariates alone, with
its own emission record withheld by construction — and benchmark thirteen models on a
112-country panel under strictly country-disjoint cross-validation. We propose a
Kaya-guided hybrid architecture that encodes the log-linear structure implied by the Kaya
identity and lets a deep branch learn only the nonlinear residual.

We want to be explicit about what we consider this paper's main value, because several of
its central results are negative and we report them deliberately.

Because our out-of-fold sample contains 27 repeated years for each of 112 countries, we
conduct all inference at the country level, using paired tests on per-country error and a
cluster bootstrap over countries. Under this correction our best ensemble's apparent
advantage over a simple ridge regression **disappears** (p = 0.22), where conventional
observation-level testing would have reported p < 10⁻⁹. We report this rather than the
inflated result. Similarly, in a complementary temporal experiment we find that naive
persistence is a formidable benchmark: learners beat it only by small margins that do not
replicate across evaluation windows. And we publish a full imputation audit showing that
25 of our 112 countries entered the panel only through long constant extension of sparse
covariate series — an uncomfortable finding that turns out to be among the paper's
strongest arguments, since those countries are overwhelmingly the low- and middle-income
ones whose inventories most need filling.

What survives this scrutiny is, we believe, useful and robust. Physics guidance
significantly improves an otherwise identical deep architecture; a Kaya-motivated linear
model significantly outperforms every tree ensemble and every unguided deep network; error
is concentrated in a small number of structurally atypical energy systems; and adding a
single covariate, the low-carbon share of primary energy, roughly halves median error
where it is available. An ablation shows that removing every CO₂-derived input costs under
one percentage point, so the estimator is deployable for countries with no inventory at
all. For African economies with observed energy statistics, such as South Africa and
Egypt, leave-country-out estimation already achieves 3-6% median error.

The practical conclusion is a statistical-capacity argument rather than a modelling one:
investment in annually updated national energy balances would do more for Enhanced
Transparency Framework implementation than further architectural development.

We selected PLOS Climate because the journal's scope spans climate mitigation, data and
policy, and because its editorial stance makes it a suitable home for a paper whose
contribution rests substantially on carefully established negative results. All data are
openly available from the Global Carbon Budget and the Energy Institute Statistical
Review as harmonized by Our World in Data, and our full pipeline — including a panel
builder that reproduces the analysis dataset exactly from the raw downloads, per-fold
out-of-fold predictions for every model, and all figure and table scripts — is provided.

This manuscript is original, is not under consideration elsewhere, and all authors have
approved the submission. We declare no competing interests. In accordance with journal
policy we disclose in the manuscript that generative AI was used to assist with code
development, analysis, figure generation and drafting; all content was reviewed and
verified by the authors, who take full responsibility for it.

We suggest the following as potential reviewers with relevant expertise in emission
inventories, panel machine learning, and forecast evaluation: *[insert three to five names,
affiliations and emails; avoid recent co-authors]*.

Thank you for your consideration.

Yours sincerely,

**Samiuel C. Atuahene**
Corresponding author
CSIR-Institute of Industrial Research, East Legon, Accra, Ghana
*[email]* · *[ORCID]*

On behalf of: Francis Boateng Agyenim, Hilda Amarfio, Ekow Quayson
