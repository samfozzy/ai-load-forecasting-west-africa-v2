# Theory-guided machine learning for the temperature-growth damage surface: ground-truth-validated attribution and a 134-country analysis

** Samiuel C. Atuahene^1,\*^, Francis Boateng Agyenim^1^, Hilda Amarfio^2^, Ekow Quayson^1^**

^1^ CSIR-Institute of Industrial Research, East Legon, Accra, Ghana
^2^ University of Ghana, Legon, Accra, Ghana
^\*^ Corresponding author: Samiuel C. Atuahene

## Abstract

Empirical estimates of climate-change damages to economic growth carry outsized policy weight, yet their credibility has been shaken: a prominent Nature study projecting $38 trillion in annual damages was retracted in December 2025 after its uncertainty was shown to be badly understated. This paper responds with a robustness-first framework that couples panel econometrics, theory-guided machine learning, and, critically, ground-truth validation of the explainability pipeline itself. We construct a new 134-country panel (1963-2022; 7,842 observations) by combining FAOSTAT temperature-change statistics with Berkeley Earth 1951-1980 country climatologies, corrected from area-averaged to population-centred baselines using the Berkeley major-city series, and Maddison-lineage GDP per capita. Three results follow. First, measurement drives identification: with area-averaged temperature the canonical concave temperature-growth relationship is statistically invisible (p = 0.84), whereas population-adjusted temperature, which differs from area averages by up to 10.5 °C for Canada and 9.5 °C for Russia, combined with country-specific trends recovers a significant inverted-U (p = 0.014-0.023) with an optimal climate of 9-12 °C, independently corroborating the Burke-Hsiang-Miguel benchmark from a new data lineage. Second, a Burke-guided hybrid learner, an interaction-quadratic backbone with a gradient-boosted residual branch, evaluated on fixed-effects-residualized data, traces the marginal-warming response nonparametrically, crossing zero at 11 °C (country-block bootstrap 90% interval 1-19 °C) and steepening to marginal damages of roughly 1-2 pp per +1 °C for the hottest climates; integrating the curve under uniform +2 °C warming damages 120 of 132 countries, with Sahelian economies near −3.5 pp of annual growth, Ghana at −3.4 pp (envelope −7.1 to −1.5), and only the coldest economies mildly insulated. We report, rather than obscure, that climate features contribute under one percentage point of out-of-sample R² for annual growth under country-grouped cross-validation: the relationship is identified, not predictive. Third, using a documented synthetic testbed with known generative drivers, we show that pooled-panel SHAP attribution fails a ground-truth audit, pure-geography placebo features outrank the true temperature driver (rank 5 of 8) via country-identity leakage, while within-transformation, the exact protocol applied to our real data, restores the true driver to rank 1 with perfect placebo separation (AUC 1.00). The framework converts the field's credibility crisis into a checklist: population-weighted exposure, specification transparency, grouped out-of-sample honesty, uncertainty by block bootstrap, and attribution methods validated against known ground truth before interpretation.

**Keywords:** climate econometrics; economic damages; temperature-growth relationship; explainable artificial intelligence; SHAP faithfulness; hybrid machine learning; panel data; Africa

## 1. Introduction

Few empirical quantities matter more for climate policy than the response of economic growth to temperature. Damage functions estimated from historical panels underpin social-cost-of-carbon calculations, central-bank scenario suites, and the mitigation-adaptation balance of national plans [1-4]. The canonical result, a concave, inverted-U relationship in which warming benefits cold economies and damages hot ones, with productivity peaking near an annual-average temperature of about 13 °C, derives from country-panel econometrics [1,2] and has been extended to subnational resolution, variability, and extremes [3,5].

The evidence base, however, is under unprecedented scrutiny. In December 2025, the highest-profile recent contribution, projecting a 19% committed world income loss and $38 trillion in annual damages by mid-century [3], was retracted by its authors after a Matters Arising demonstrated that unaccounted spatial correlation rendered its headline estimates statistically insignificant [6,7]. The episode does not overturn the underlying science, but it sharpens three demands that apply equally to a fast-growing machine-learning literature on climate-economy modelling [8-16]: uncertainty must be honest to the dependence structure of the data; specification and measurement choices must be transparent rather than buried; and interpretability tools, increasingly SHAP [17], must themselves be validated before their attributions are read as evidence, a standard the explainable-AI community meets with ground-truth benchmarks [18-22] but which climate applications almost never apply.

This paper builds a damage-estimation framework designed around those demands, and contributes on four fronts.

*A new, fully open data construction.* We combine three independent, measured sources: the FAOSTAT Temperature change on land domain (NASA-GISS lineage, 1961-2022) [23], Berkeley Earth country climatologies for the matching 1951-1980 baseline [24], and Maddison-lineage GDP per capita as harmonized by Our World in Data [25], yielding a balanced-quality panel of 134 countries and 7,842 country-years (1963-2022).

*A measurement result with teeth.* Area-averaged national temperature, the default in many datasets, differs from the temperature experienced by populations by up to 10.5 °C (Canada), 9.5 °C (Russia), and 5.3 °C (China). We show this is not a footnote: with area-averaged exposure the concave temperature-growth relationship is statistically undetectable in our panel (p = 0.84), while population-centred correction using the Berkeley major-city series, combined with country-specific trends, recovers the inverted-U at conventional significance (p = 0.014-0.023) with an optimum of 9-12 °C. Attenuation from exposure mismeasurement can single-handedly erase the world's most cited climate-economy result.

*Theory-guided machine learning with enforced honesty.* Following the physics-guided design philosophy of our companion emissions study, we propose a Burke-guided hybrid: an interaction-quadratic backbone capturing the theoretical damage structure, plus a gradient-boosted residual branch free to learn departures from it, trained on data from which country and year fixed effects and country trends have been partialled out (Frisch-Waugh-Lovell), so that the learner sees only the identifying weather variation. The hybrid's marginal-effect curve crosses zero at 11 °C with a country-block bootstrap 90% interval of [1, 19] °C, and implies damages of 0.3-0.5 pp of annual growth per +1 °C for hot economies. We also report what most studies do not: under country-grouped cross-validation, climate features add less than one percentage point of out-of-sample R² for annual growth. The relationship is identified, not predictive, and honest damage papers should say so.

*Ground-truth validation of the attribution pipeline.* Using a documented synthetic testbed whose generative drivers of climate-attributable GDP loss are known by construction, and which we employ transparently as a simulation benchmark, never as empirical evidence, we audit SHAP itself. On pooled panel data the audit fails: pure-geography placebos (capital longitude, land area) outrank the true temperature driver, which falls to rank 5 of 8, because tree ensembles exploit them as country-identity proxies. After within-transformation, the same protocol applied to our real data, the true driver rises to rank 1, placebo separation is perfect (AUC = 1.00), rank agreement with ground truth more than doubles (Spearman 0.32 → 0.76), and the documented positive warming-loss slope is recovered. To our knowledge this is the first ground-truth faithfulness audit of SHAP in the climate-economy setting, and it converts a common informal worry about panel confounding into a demonstrated failure mode with a demonstrated remedy.

Section 2 reviews the econometric, machine-learning, and XAI-evaluation literatures. Section 3 details data and methods. Section 4 presents results; Section 5 discusses implications, including for the post-retraction credibility debate, and limitations; Section 6 concludes.

## 2. Related work

### 2.1 Climate econometrics of growth

Dell, Jones and Olken established that temperature shocks reduce growth in poor countries [2]; Burke, Hsiang and Miguel generalized the finding to a globally concave response with an optimum near 13 °C [1]; Kahn et al. documented persistent long-run effects in a heterogeneous panel [26]; Krichene et al. quantified tropical-cyclone damages [5]; and Newell, Prest and Sexton showed that damage estimates are acutely sensitive to model specification; GDP-levels versus growth, functional form, and trend controls, with model-averaging implying wide uncertainty [4]. The Kotz-Levermann-Wenz subnational projection [3] and its retraction after the spatial-correlation critique [6,7] crystallize the robustness agenda this paper operationalizes. Our contribution to this strand is the exposure-measurement result: population-versus-area weighting is not a refinement but a make-or-break identification condition in country panels.

### 2.2 Machine learning for climate-economy and emissions modelling

A rapidly expanding literature applies ML to emissions and climate-economy prediction, national and daily CO~2~ forecasting with deep and hybrid architectures [8-11,27-29], transport- and sector-specific models [12-14,30], data-centre and national energy-based emissions [15,16], and African applications spanning buildings, transport, and carbon-neutrality trajectories [31-34], with inventory gap-filling motivating covariate-based estimation at scale [35-37]. Metaheuristic tuning of deep learners is standard in adjacent energy-forecasting work [38-40], with attention-based and spatio-temporal architectures extending to carbon-market and regional emission prediction [55,56], statistical baselines retained as reference models [57], and SHAP-based interpretation reaching climate-health applications [58]. Two habits of this literature motivate our design choices: naive baselines and grouped out-of-sample tests are frequently absent, a failure mode the forecasting community has documented at scale [41], and SHAP attributions are routinely interpreted as evidence without any faithfulness check [42-44]. We import the honesty machinery of both critiques.

### 2.3 Faithfulness evaluation of feature attribution

Because real data provide no ground-truth explanations, the XAI community evaluates attribution methods on synthetic benchmarks with known generative structure: XAI-Bench [18], OpenXAI [19], Quantus [20], the M⁴ benchmark [21], and unit-test suites [22]. A consistent lesson is that attribution quality is setting-dependent and cannot be assumed. We transfer this paradigm to climate-economy panels, where a specific hazard, slow-moving identity proxies absorbing latent country heterogeneity, has, to our knowledge, not previously been quantified against ground truth.

## 3. Materials and methods

### 3.1 Data sources and panel construction

*Temperature.* The FAOSTAT Temperature change on land domain [23] provides annual (meteorological-year) surface temperature change ΔT~i,t~ for 1961-2022 relative to the 1951-1980 climatology, on the NASA-GISS lineage. *Baseline climatology.* Berkeley Earth monthly country series [24] yield the matching 1951-1980 mean for each country, computed from complete years only. Temperature levels are given by equation (1),

$$T_{i,t} = \bar{T}_i^{1951\text{-}80} + \Delta T_{i,t}. \qquad (1)$$

*Population-centred correction.* Because area averages misrepresent inhabited climate in large countries, we recompute baselines from the Berkeley major-city series (100 cities, 49 countries, equal city weights):

$$\bar{T}_i^{pop} = \frac{1}{|\mathcal{C}_i|} \sum_{c \in \mathcal{C}_i} \bar{T}_{c}^{1951\text{-}80}, \qquad \bar{T}_i^{adj} = \begin{cases} \bar{T}_i^{pop} & \text{if } |\mathcal{C}_i| \ge 1 \\ \bar{T}_i^{1951\text{-}80} & \text{otherwise,} \end{cases} \qquad (2)$$

so that equation (2) defines the adjusted baseline, altering it by +10.5 °C (Canada), +9.5 °C (Russia), +5.3 °C (China) and by small amounts for compact countries, where area and population climates coincide. *Economy.* Real GDP per capita follows the Maddison lineage harmonized by Our World in Data [25], with growth defined in equation (3),

$$g_{i,t} = 100 \cdot \big(\ln \mathrm{GDPpc}_{i,t} - \ln \mathrm{GDPpc}_{i,t-1}\big). \qquad (3)$$

Countries enter with at least 40 usable years, giving 134 countries, 1963-2022, n = 7,842 after lag construction. Capital-city latitude (a real static geographic field) supplies |lat|~i~ as an auxiliary heterogeneity covariate.

### 3.2 Econometric anchor

The benchmark specification follows the growth-panel tradition [1,2,4], equation (4):

$$g_{i,t} = \beta_1 T_{i,t} + \beta_2 T_{i,t}^2 + \mu_i + \pi_t + \gamma_i \cdot t + \varepsilon_{i,t}, \qquad (4)$$

with country fixed effects μ~i~, year effects π~t~, country-specific linear trends γ~i~·t, and standard errors clustered by country. The marginal effect of warming and the growth-optimal climate follow as equations (5)-(6),

$$\frac{\partial g}{\partial T} = \beta_1 + 2\beta_2 T, \qquad (5)$$
$$T^{*} = -\frac{\beta_1}{2\beta_2}. \qquad (6)$$

Specification sensitivity is reported across exposure measures (area vs adjusted) and trend controls.

### 3.3 Fixed-effects residualization for machine learning

By the Frisch-Waugh-Lovell theorem, flexible learners can be trained on the identifying variation by partialling the fixed-effect structure out of both the outcome and the treatment, equations (7)-(8):

$$\tilde{g}_{i,t} = g_{i,t} - \widehat{E}\big[g_{i,t} \,\big|\, \mu_i, \pi_t, \gamma_i t\big], \qquad (7)$$
$$\tilde{T}_{i,t} = T_{i,t} - \widehat{E}\big[T_{i,t} \,\big|\, \mu_i, \pi_t, \gamma_i t\big], \qquad (8)$$

and analogously for lagged temperature. The learner's feature vector is $\mathbf{x}_{i,t} = (\tilde{T}_{i,t}, \tilde{T}_{i,t-1}, \bar{T}_i^{adj}, |\mathrm{lat}|_i, \ln \mathrm{GDPpc}_{i,t-1})$: within-country weather deviations carry identification, while baseline climate and development level are retained solely as moderators of the weather response. Section 4.5 demonstrates on ground-truth data why this residualization is necessary rather than optional.

### 3.4 Model suite and the Burke-guided hybrid

Six flexible learners are compared on $(\mathbf{x}, \tilde{g})$: ridge regression, random forest, XGBoost [45], LightGBM [46], a multilayer perceptron, and the proposed Burke-guided hybrid. The hybrid mirrors the theory-guided design of our companion study: a backbone encoding the theoretical damage structure, here the interaction-quadratic implied by equation (5), written as equation (9),

$$\hat{g}^{lin}(\mathbf{x}) = \alpha_0 + \alpha_1 \tilde{T} + \alpha_2 \tilde{T}^2 + \alpha_3 \tilde{T}\,\bar{T}^{adj}, \qquad (9)$$

fitted by least squares, equation (10),

$$\hat{\boldsymbol{\alpha}} = \arg\min_{\boldsymbol{\alpha}} \sum_n \big(\tilde{g}_n - \hat{g}^{lin}(\mathbf{x}_n)\big)^2, \qquad (10)$$

plus a gradient-boosted residual branch $r(\mathbf{x})$ fitted to $\tilde{g} - \hat{g}^{lin}$ as an additive tree ensemble, equation (11),

$$r(\mathbf{x}) = \sum_{m=1}^{M} \nu\, h_m(\mathbf{x}), \qquad h_m = \arg\min_h \sum_n \big(\rho_n^{(m)} - h(\mathbf{x}_n)\big)^2, \qquad (11)$$

with learning rate ν and pseudo-residuals ρ^(m)^. The final prediction is $\hat{g} = \hat{g}^{lin} + r$. The backbone guarantees the theoretically expected interaction is representable at zero learning cost; the branch spends capacity only on departures from it.

### 3.5 Damage surface, uncertainty, and scenario damages

The object of interest is the marginal-warming response as a function of baseline climate, estimated by the finite-difference average of equation (12) over the sample distribution of the remaining covariates:

$$\widehat{\mathrm{ME}}(\bar{T}) = \frac{1}{N}\sum_{n} \frac{\hat{g}\big(\tilde{T}_n + h, \ldots, \bar{T}\big) - \hat{g}\big(\tilde{T}_n - h, \ldots, \bar{T}\big)}{2h}, \qquad h = 0.5\,^{\circ}\mathrm{C}, \qquad (12)$$

with trapezoidal integration on the estimated grid; bounds substitute the bootstrap envelope curves. The marginal-effect curve itself is evaluated on a 16-point grid $\bar{T} \in [0, 30]$ °C. The growth-optimal climate is the zero crossing of equation (13),

$$\hat{T}^{*} = \inf \{\bar{T} : \widehat{\mathrm{ME}}(\bar{T}) < 0\}. \qquad (13)$$

Uncertainty honours the panel dependence structure via a country-block bootstrap: countries are resampled with replacement, the full pipeline (backbone, branch, curve) is re-estimated per replicate (B = 40), and pointwise 90% percentile bands and the distribution of $\hat{T}^{*}$ are reported through the envelope of equation (14) (distribution-free alternatives such as conformal methods [51-54] target the same honesty goal for predictive intervals and face analogous non-exchangeability issues under grouped panel sampling):

$$\big[\mathrm{ME}_{(0.05)}(\bar{T}),\ \mathrm{ME}_{(0.95)}(\bar{T})\big]. \qquad (14)$$

Scenario damages under uniform warming of Δ = 2 °C are obtained by integrating the estimated marginal-effect curve as each country's climate shifts along it, evaluating counterfactuals within the support of the training data rather than extrapolating the fitted model to weather deviations far outside their observed range (the within-country deviation SD is only 0.36 °C, so a direct +2 °C counterfactual would be an out-of-distribution query):

$$\widehat{D}_i(\Delta) = \int_{0}^{\Delta} \widehat{\mathrm{ME}}\big(T_i^{now} + s\big)\, ds, \qquad T_i^{now} = \bar{T}_i^{adj} + \overline{\Delta T}_{i,\,2013\text{-}2022}, \qquad (15)$$

### 3.6 Out-of-sample honesty

Predictive relevance is assessed by five-fold country-grouped cross-validation. For each model, equation (16) gives

$$R^2_{cv} = 1 - \frac{\sum_n (\tilde{g}_n - \hat{g}^{oof}_n)^2}{\sum_n (\tilde{g}_n - \bar{\tilde{g}})^2}, \qquad (16)$$

and the incremental contribution of climate information is defined by equation (17),

$$\Delta R^2 = R^2_{cv}(\text{all features}) - R^2_{cv}(\text{climate features removed}). \qquad (17)$$

### 3.7 Ground-truth attribution audit

The audit uses a documented synthetic panel (193 countries × 36 years) whose data dictionary specifies the generative drivers of the target *climate-attributable GDP loss*: the temperature anomaly and latent climate vulnerability (observed through drought and coastal-flood-risk indices). We assemble a feature set of three documented drivers, two partial drivers (temperature-driven event counts), and three placebos with no documented causal role, two of them pure geography (capital longitude, land area). SHAP attributions [17] for a LightGBM model, equation (18),

$$\phi_j = \sum_{S \subseteq \mathcal{F}\setminus\{j\}} \frac{|S|!\,(|\mathcal{F}|-|S|-1)!}{|\mathcal{F}|!}\big[f(S \cup \{j\}) - f(S)\big], \qquad (18)$$

are aggregated as mean absolute values and audited twice: on the pooled panel, and after country within-transformation of every variable, equation (19),

$$\ddot{z}_{i,t} = z_{i,t} - \bar{z}_i, \qquad (19)$$

which mechanically removes all between-country variation, including everything identity proxies can encode. Fidelity is scored by rank agreement with the documented driver ordering, equation (20),

$$\rho = \mathrm{Spearman}\big(\text{truth class},\ \overline{|\phi|}\big), \qquad (20)$$

by placebo separation via the Mann-Whitney statistic expressed as an AUC, equation (21),

$$\mathrm{AUC} = \frac{U}{n_{true}\, n_{placebo}}, \qquad (21)$$

and by sign fidelity of the documented warming-loss link, the least-squares slope of SHAP values on the temperature anomaly, equation (22),

$$\hat{s} = \frac{\mathrm{Cov}(x_{temp}, \phi_{temp})}{\mathrm{Var}(x_{temp})} > 0. \qquad (22)$$

Software: Python 3.12.3, statsmodels, LightGBM 4.7.0, XGBoost 3.3.0, scikit-learn, SHAP 0.52.0; seed 42; complete code accompanies the paper.


## 4. Results

### 4.1 Exposure measurement decides identification

Figure 1 summarizes the panel; Figure 2 shows the measurement result. Population-centred baselines exceed area averages by 3-10.5 °C precisely for the large, high-latitude economies whose populations concentrate in their warmest regions. Table 1 and Figure 3 trace the consequence through four specifications. With area-averaged temperature, the quadratic term is indistinguishable from zero however the trend structure is specified (p = 0.84). Population adjustment alone is insufficient (p = 0.99); population adjustment *with* country-specific trends, the specification the econometric literature prescribes [1,4], delivers a significant concave response (β₂ = −0.0296, p = 0.023; lag-sample β₂ = −0.0258, p = 0.014) with implied optimum T\* between 8.9 and 11.8 °C, bracketing values consistent with the canonical 13 °C benchmark [1]. Binned within-country evidence (Figure 4) shows the mechanism transparently: positive warming-shock slopes in cold-tercile economies, negative in hot-tercile ones.

![**Figure 1.** Panel means, 1963-2022: (a) GDP per-capita growth; (b) population-adjusted temperature.](figs_p2/P2F01_trends.png)

![**Figure 2.** Population-centred versus area-averaged baselines; labelled points diverge by >3 °C.](figs_p2/P2F02_attenuation.png)

![**Figure 3.** Specification sensitivity of the quadratic temperature coefficient.](figs_p2/P2F03_specs.png)

![**Figure 4.** Binned within-country evidence by baseline-climate tercile.](figs_p2/P2F04_binned.png)

**Table 1.** Specification sensitivity of the temperature-growth quadratic (clustered SEs).

| Specification | β₂ (T²) | p-value | Implied T\* (°C) |
|---|---|---|---|
| Area temperature, FE only | −0.0015 | 0.835 |, |
| Adjusted temperature, FE only | −0.0001 | 0.994 |, |
| Adjusted temperature, FE + country trends | −0.0296 | 0.023 | 11.8 |
| Adjusted temperature, FE + trends, lag sample (n = 7,842) | −0.0258 | 0.014 | 8.9 |

### 4.2 The machine-learned damage surface

The framework (Figure 5) trains all learners on FWL-residualized data. Figure 7 presents the central estimate: the Burke-guided hybrid's marginal-effect curve is positive for cold baseline climates, declines monotonically, and crosses zero at 11 °C, with the unguided LightGBM tracing a noisier but concordant shape and the econometric line lying within the hybrid's country-block bootstrap band throughout. The bootstrap distribution of the zero crossing (Figure 8) has a 90% interval of [1, 19] °C, wide, as honest resampling at the country level demands with 134 clusters, and materially wider than in-sample asymptotics would suggest, echoing the central lesson of the retraction debate [6]. The response steepens with baseline heat: the point estimate declines from +0.7 pp per +1 °C at 5 °C through zero near 11 °C to roughly −1.5 to −2 pp per +1 °C at 25-29 °C, though with the wide bootstrap uncertainty that country-level resampling honestly implies.

![**Figure 5.** Framework overview.](figs_p2/P2F05_flowchart.png)

![**Figure 7.** The temperature-growth damage surface with 90% country-block bootstrap band.](figs_p2/P2F07_damage_curve.png)

![**Figure 8.** Bootstrap distribution of the growth-optimal climate.](figs_p2/P2F08_optimum.png)

### 4.3 Out-of-sample honesty

Under country-grouped cross-validation (Figure 6), no model explains more than 0.1% of residual-growth variance out of sample, and the incremental ΔR² of climate features peaks at 0.9 percentage points (random forest). This is not a defect of the learners: annual growth is dominated by non-climate shocks (residual SD 5.9 pp against climate effects an order of magnitude smaller). It is, however, a finding that damage-function papers should report as a matter of course: the temperature-growth relationship is *identified*, stable in sign, shape, and location across flexible estimators, without being *predictive* at the annual horizon. Conflating the two invites exactly the over-claiming the field is now correcting.

![**Figure 6.** Country-grouped cross-validated R² with and without climate features.](figs_p2/P2F06_cv.png)

### 4.4 Country incidence and the Ghana case

Integrating the marginal-effect curve under a uniform +2 °C warming (equation (15); Figure 9) yields damages for 120 of 132 countries. Incidence follows baseline climate: the steepest losses concentrate in the Sahel and the hot arid belt; Djibouti, Mali, Mauritania, and Burkina Faso near −3.5 pp of annual growth, while only the coldest economies (Finland, Iceland, Denmark, Norway, Mongolia) show mild integrated gains of +0.6 to +0.8 pp. Africa's country-mean impact is −2.7 pp. Ghana, baseline climate ≈ 27 °C, some 16 °C above the estimated optimum (Figure 10), is estimated at −3.4 pp of annual growth (bootstrap envelope −7.1 to −1.5 pp), a quantitative restatement of climate injustice: the economies least responsible for cumulative emissions face the steepest marginal losses, consistent with the Africa-focused evidence base [31-34]. We caution that these are ceteris-paribus integrations of an annual-shock response and abstract from adaptation; their honest role is ordering incidence, not forecasting levels.

![**Figure 9.** Curve-integrated growth impact of uniform +2 °C warming; Ghana highlighted.](figs_p2/P2F09_damages.png)

![**Figure 10.** Ghana: temperature and growth.](figs_p2/P2F10_ghana.png)

### 4.5 The attribution audit: pooled SHAP fails, within-transformation repairs it

The ground-truth experiment yields the paper's most transferable methodological result (Figure 11). On the pooled synthetic panel, a LightGBM with strong fit (grouped-CV R² = 0.56) produces SHAP rankings in which the two vulnerability proxies correctly lead, but the pure-geography placebos *land area* and *capital longitude* rank third and fourth, ahead of the documented temperature driver at rank five. Placebo separation is statistically indistinguishable from chance (AUC = 0.78, p = 0.20) and rank agreement with truth is weak (ρ = 0.32). The mechanism is identity leakage: time-invariant geography uniquely fingerprints countries, letting trees absorb the latent vulnerability factor through features with no causal role. Within-transformation (equation 19), which annihilates between-country variation exactly as our real-data FWL protocol does, repairs the audit completely: the temperature driver rises to rank 1, placebo separation is perfect (AUC = 1.00), rank agreement more than doubles (ρ = 0.76), and the documented positive warming-loss dependence is recovered (Figure 12; slope +0.033). The continental incidence implied by the real-data surface (Figure 13) can therefore be read with a validated pipeline behind it.

![**Figure 11.** Ground-truth attribution audit: pooled panel fails; within-transformation repairs.](figs_p2/P2F11_fidelity.png)

![**Figure 12.** SHAP dependence for the documented temperature driver (synthetic testbed).](figs_p2/P2F12_dependence.png)

![**Figure 13.** Marginal effect of +1 °C at continental mean baseline climates.](figs_p2/P2F14_continent.png)

**Table 2.** Ground-truth attribution audit (mean |SHAP|, LightGBM).

| Metric | Pooled panel | Within-transformed |
|---|---|---|
| Rank of documented temperature driver (of 8) | 5 | 1 |
| AUC, documented drivers vs placebos | 0.78 (p = 0.20) | 1.00 |
| Spearman ρ vs documented ordering | 0.32 | 0.76 |
| Sign of warming-loss dependence | + (correct) | + (correct) |

## 5. Discussion

### 5.1 What the retraction debate demands, and what this framework supplies

The retraction of the most publicized recent damage projection [3,6,7] turned three quiet assumptions into open questions: whether uncertainty statements respect spatial and serial dependence; whether headline estimates survive reasonable specification changes; and whether increasingly ML-mediated evidence chains contain unvalidated links. Each maps onto a component here. Country-block bootstrap bands, wide as they are, are the honest currency for panel-level claims; our T\* interval of [1, 19] °C should be compared with the deceptive precision that in-sample asymptotics would deliver. The specification table makes measurement's role undeniable: the same panel yields nothing or the canonical result depending on whether exposure reflects where people live. And the attribution audit closes a gap the XAI-evaluation community identified in principle [18-22] but climate applications have ignored in practice: SHAP read off a pooled country panel can promote pure placebos above true drivers, and only design, not larger samples or better models, repairs it.

### 5.2 Identification without prediction

The sub-1% ΔR² result deserves emphasis rather than embarrassment. Weather shocks are a small component of annual growth variance; the damage function's policy relevance flows from its integral over decades of warming, not from forecasting next year's GDP. Reporting grouped out-of-sample numbers alongside marginal effects disciplines interpretation on both sides: against dismissing identified effects for low R², and against dressing near-zero predictive skill in near-unity in-sample statistics, the same inflation mechanism our companion study documents for emission forecasting against naive persistence [41].

### 5.3 Limitations

Five limitations bound the claims. First, precipitation and intra-annual variability, components that richer specifications exploit [3,5], are absent from our covariate set; their omission plausibly attenuates rather than inflates the temperature response. Second, population-centred correction covers the 49 countries in the Berkeley major-city series; remaining countries retain area baselines, though these are precisely the compact geographies where the distinction is smallest. Third, the block bootstrap quantifies sampling uncertainty but not data-construction uncertainty in the climatology merge. Fourth, national annual resolution cannot speak to subnational heterogeneity, and our results neither depend on nor rehabilitate the retracted subnational projections. Fifth, the synthetic audit demonstrates a failure mode and a sufficient remedy; it does not certify SHAP faithfulness universally, and audits should be re-run whenever the feature set or data topology changes.

## 6. Conclusions

Combining a new three-source data construction, an exposure-measurement correction with decisive identification consequences, a theory-guided hybrid learner evaluated on fixed-effects-residualized variation, dependence-honest bootstrap uncertainty, and the first ground-truth SHAP audit in this setting, this study re-establishes the concave temperature-growth response, optimum 9-12 °C, marginal damages steepening toward 1-2 pp per +1 °C in the hottest climates, and curve-integrated +2 °C losses of about −3.4 pp per year for Ghana and its Sahelian peers, on a foundation designed to survive the scrutiny that recently unseated a flagship result. The framework's components are portable as a checklist for any panel-based, ML-mediated damage claim: weight exposure by people, show the specification map, report grouped out-of-sample honesty, bootstrap by block, and audit the explainer against ground truth before believing it.

## CRediT authorship contribution statement

**F.B. Agyenim:** Supervision, Resources, Writing - review & editing. **S.C. Atuahene:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing - original draft. **H. Amarfio:** Validation, Writing - review & editing. **E. Quayson:** Investigation, Writing - review & editing.

## Declaration of competing interest

The authors declare no competing financial interests or personal relationships that could have influenced this work.

## Data and code availability

All empirical data are open: FAOSTAT Temperature change on land; Berkeley Earth country and major-city temperature series; Our World in Data GDP and population (Maddison lineage). The synthetic testbed is publicly documented and used solely for attribution-fidelity validation. Complete analysis code and per-run outputs accompany the paper.

## Declaration on the use of generative AI

During the preparation of this work the authors used Claude (Anthropic) to assist with data pipeline development, statistical analysis, figure generation, and drafting of the manuscript text. The authors reviewed and edited all content and take full responsibility for the integrity and accuracy of the publication.



## References

[1] Burke M, Hsiang SM, Miguel E. Global non-linear effect of temperature on economic production. Nature 2015;527:235-239. https://doi.org/10.1038/nature15725

[2] Dell M, Jones BF, Olken BA. Temperature shocks and economic growth: evidence from the last half century. American Economic Journal: Macroeconomics 2012;4(3):66-95.

[3] Kotz M, Levermann A, Wenz L. The economic commitment of climate change. Nature 2024;628:551-557. https://doi.org/10.1038/s41586-024-07219-0 (Retracted 2025)

[4] Newell RG, Prest BC, Sexton SE. The GDP-temperature relationship: implications for climate change damages. Journal of Environmental Economics and Management 2021;108:102445. https://doi.org/10.1016/j.jeem.2021.102445

[5] Krichene H, Vogt T, Piontek F, Geiger T, Schötz C, Otto C. The social costs of tropical cyclones. Nature Communications 2023;14:7294. https://doi.org/10.1038/s41467-023-43114-4

[6] Schötz C. Matters Arising: spatial correlation in economic analysis of climate change. arXiv:2508.10575, 2025.

[7] Kotz M, Levermann A, Wenz L. Retraction Note: The economic commitment of climate change. Nature 2025. https://doi.org/10.1038/s41586-025-09726-0

[8] Ajala AA, Adeoye OL, Salami OM, Jimoh AY. An examination of daily CO2 emissions prediction through a comparative analysis of machine learning, deep learning, and statistical models. Environmental Science and Pollution Research 2025. [PMC11802685]

[9] Multivariate CO2 emissions forecasting using deep neural network architectures. Machine Learning and Knowledge Extraction 2026;8(1):12. https://doi.org/10.3390/make8010012

[10] A hybrid CNN-BiLSTM-attention model with feature engineering for accurate carbon emission forecasting. Air Quality, Atmosphere & Health 2026. https://doi.org/10.1007/s11869-026-01954-1

[11] Evaluating deep learning architectures for CO2 emissions forecasting: TCN, LSTM, and hybrid approaches with hyperparameter optimization. Eastern-European Journal of Enterprise Technologies 2025;5(4).

[12] Yin C, Wu J, Sun X, Meng Z, Lee C. Road transportation emission prediction and policy formulation: machine learning model analysis. Transportation Research Part D 2024;135:104390.

[13] Li S, Tong Z, Haroon M. Estimation of transport CO2 emissions using machine learning algorithm. Transportation Research Part D 2024;133:104276.

[14] Janhuaton T, Ratanavaraha V, Jomnonkwao S. Forecasting Thailand's transportation CO2 emissions: a comparison among artificial intelligent models. Forecasting 2024;6(2):462-484.

[15] Jha R, Jha R, Islam M. Forecasting US data center CO2 emissions using AI models. Frontiers in Sustainability 2025;5:1507030.

[16] Tian L, Zhang Z, He Z, Yuan C, Xie Y, Zhang K, Jing R. Predicting energy-based CO2 emissions in the United States using machine learning. Sustainability 2025;17(7):2843.

[17] Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems 2017;30:4765-4774.

[18] Liu Y, Khandagale S, White C, Neiswanger W. Synthetic benchmarks for scientific research in explainable machine learning. NeurIPS Datasets and Benchmarks Track, 2021.

[19] Agarwal C, Krishna S, Saxena E, Pawelczyk M, Johnson N, Puri I, Zitnik M, Lakkaraju H. OpenXAI: towards a transparent evaluation of model explanations. Advances in Neural Information Processing Systems 2022;35.

[20] Hedström A, Weber L, Krakowczyk D, Bareeva D, Motzkus F, Samek W, Lapuschkin S, Höhne MM-C. Quantus: an explainable AI toolkit for responsible evaluation of neural network explanations and beyond. Journal of Machine Learning Research 2023;24(34):1-11.

[21] Li X, et al. M4: a unified XAI benchmark for faithfulness evaluation of feature attribution methods across metrics, modalities and models. NeurIPS Datasets and Benchmarks Track, 2023.

[22] XAI-Units: benchmarking explainability methods with unit tests. arXiv:2506.01059, 2025.

[23] FAO. FAOSTAT Temperature change on land domain. Food and Agriculture Organization of the United Nations, Rome, 2023.

[24] Rohde RA, Hausfather Z. The Berkeley Earth land/ocean temperature record. Earth System Science Data 2020;12:3469-3479. https://doi.org/10.5194/essd-12-3469-2020

[25] Ritchie H, Rosado P, Roser M. CO2 and greenhouse gas emissions; economic growth. Our World in Data, 2024. https://ourworldindata.org

[26] Kahn ME, Mohaddes K, Ng RNC, Pesaran MH, Raissi M, Yang J-C. Long-term macroeconomic effects of climate change: a cross-country analysis. Energy Economics 2021;104:105624.

[27] Kong F, Song J, Yang Z. A novel short-term carbon emission prediction model based on secondary decomposition method and long short-term memory network. Environmental Science and Pollution Research 2022;29(43):64983-64998.

[28] Fan et al. Carbon emission prediction for gas power plants based on deep learning under small-sample conditions. Concurrency and Computation: Practice and Experience 2026;38. https://doi.org/10.1002/cpe.70591

[29] Hybrid neural network-based maritime carbon dioxide emission prediction. Applied Sciences 2025;15(9):4654.

[30] Ağbulut Ü. Forecasting of transportation-related energy demand and CO2 emissions in Turkey with different machine learning algorithms. Sustainable Production and Consumption 2022;29:141-157.

[31] Exploring machine learning models for predicting greenhouse gas emissions in Africa's building sector. Environmental Systems Research 2025;14. https://doi.org/10.1186/s40068-025-00407-5

[32] Determinants of carbon emissions in Africa: new evidence based on machine learning algorithms. Environment, Development and Sustainability 2024. https://doi.org/10.1007/s10668-024-05566-6

[33] Evaluating the machine learning-based models for predicting carbon neutrality in Sub-Saharan African nations. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06289-y

[34] Predicting transportation-related greenhouse gas emissions in Africa's top emitters: a machine learning approach. Environmental Sciences Europe 2025;37. https://doi.org/10.1186/s12302-025-01223-5

[35] Machine learning estimates for G20 subnational urban GHG emissions from 2000-2020. Scientific Data 2026;13. https://doi.org/10.1038/s41597-026-06691-9

[36] Rosenstock TS, et al. How good is the data for tracking countries' agricultural greenhouse gas emissions? Frontiers in Sustainable Food Systems 2023;7:1156822.

[37] Mostefaoui M, Ciais P, McGrath MJ, Peylin P, Patra PK, Ernst Y. Greenhouse gas emissions and their trends over the last three decades across Africa. Earth System Science Data 2024;16:245-275.

[38] Optimised deep learning for time-critical load forecasting using LSTM and modified particle swarm optimisation. Energies 2024;17(22):5524.

[39] Predicting CO2 emissions with advanced deep learning models and a hybrid Greylag Goose optimization algorithm. Mathematics 2025;13(9):1481.

[40] Bacanin N, Simic V, Zivkovic M, Alrasheedi M, Petrovic A. Cloud computing load prediction by decomposition reinforced attention long short-term memory network optimized by modified particle swarm optimization algorithm. Annals of Operations Research 2023.

[41] Makridakis S, Spiliotis E, Assimakopoulos V. M5 accuracy competition: results, findings, and conclusions. International Journal of Forecasting 2022;38(4):1346-1364.

[42] An interpretable machine learning-based framework for CO2 emission prediction and optimization. Sustainability 2025;17(23):10432.

[43] Deep learning model based prediction of vehicle CO2 emissions with explainable AI integration for sustainable environment. Scientific Reports 2025;15. https://doi.org/10.1038/s41598-025-87233-y

[44] A multi-stage feature selection and explainable machine learning framework for forecasting transportation CO2 emissions. Energies 2025;18(15):4184.

[45] Chen T, Guestrin C. XGBoost: a scalable tree boosting system. Proceedings of KDD 2016:785-794.

[46] Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T-Y. LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 2017;30:3146-3154.

[47] Friedlingstein P, et al. Global Carbon Budget 2024. Earth System Science Data 2025;17:965-1039.

[48] United Nations Environment Programme. Emissions Gap Report 2025. UNEP, Nairobi, 2025.

[49] Decomposing CO2 emissions with the Kaya identity: global trends, national dynamics, and policy implications. Sustainability 2026;18(3):1627.

[50] Varied drivers for reducing CO2 emissions in countries with legislated carbon neutrality targets: a Kaya identity clustering analysis. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06223-2

[51] Fontana M, Zeni G, Vantini S. Conformal prediction: a unified review of theory and new challenges. Bernoulli 2023;29(1):1-23.

[52] Barber RF, Candès EJ, Ramdas A, Tibshirani RJ. Conformal prediction beyond exchangeability. Annals of Statistics 2023;51(2):816-845.

[53] Jensen V, Bianchi FM, Anfinsen SN. Ensemble conformalized quantile regression for probabilistic time series forecasting. IEEE Transactions on Neural Networks and Learning Systems 2024;35(7):9014-9025.

[54] Oliveira RI, Orenstein P, Ramos T, Romano JV. Split conformal prediction and non-exchangeable data. Journal of Machine Learning Research 2024;25(225):1-38.

[55] Yin H, Yin Y, Li H, Zhu J, Xian Z, Tang Y, et al. Carbon emissions trading price forecasting based on temporal-spatial multidimensional collaborative attention network and segment imbalance regression. Applied Energy 2025;377:124357.

[56] Gong M, Zhang Y, Li J, Chen L. Dynamic spatial-temporal model for carbon emission forecasting. Journal of Cleaner Production 2024;463:142581.

[57] Rehman MZ, Dar AA, Wangmo AT. Forecasting CO2 emissions in India: a time series analysis using ARIMA. Processes 2024;12(12):2699.

[58] Explainable machine learning for heat-related illness prediction: an XGBoost-SHAP approach using Korean meteorological data. PMC12650741, 2025.


## Nomenclature

| Symbol | Description | Symbol | Description |
|---|---|---|---|
| $g_{i,t}$ | GDP per-capita growth (pp) | $\widehat{\mathrm{ME}}(\bar{T})$ | Marginal effect of +1 °C at baseline $\bar{T}$ |
| $T_{i,t}$ | Annual temperature level (°C) | $\hat{T}^{*}$ | Growth-optimal climate (zero crossing) |
| $\Delta T_{i,t}$ | FAOSTAT anomaly vs 1951-80 | $\widehat{D}_i(\Delta)$ | Curve-integrated damage of Δ warming |
| $\bar{T}_i^{1951\text{-}80}$ | Area-average baseline climatology | $B$ | Bootstrap replicates (40, country blocks) |
| $\bar{T}_i^{pop}, \bar{T}_i^{adj}$ | Population-centred / adjusted baseline | $R^2_{cv}, \Delta R^2$ | Grouped-CV fit; climate increment |
| $\mu_i, \pi_t, \gamma_i t$ | Country FE, year FE, country trends | $\phi_j$ | SHAP value of feature j |
| $\beta_1, \beta_2$ | Quadratic temperature coefficients | $\ddot{z}_{i,t}$ | Within-transformed variable |
| $\tilde{g}, \tilde{T}$ | FWL-residualized growth, temperature | $\rho$ | Spearman fidelity vs documented ordering |
| $\hat{g}^{lin}, r(\mathbf{x})$ | Quadratic backbone; boosted residual | AUC | Placebo-separation statistic |
| $\nu, h_m$ | Boosting learning rate; base tree m | $\hat{s}$ | Sign-fidelity slope |

## Appendix A. Procedures

**Algorithm A1: Exposure-corrected panel construction.**

```
1. FAOSTAT: meteorological-year temperature change by country, 1961-2022;
   map to ISO3 via the FAOSTAT code table
2. Berkeley Earth country series: 1951-80 climatology from complete years only
3. Berkeley major-city series: per-country mean of city climatologies (49 countries)
   -> adjusted baseline (population-centred where available, area otherwise)
4. Levels: T = adjusted baseline + FAOSTAT anomaly (matching 1951-80 reference)
5. OWID/Maddison GDP per capita -> log-difference growth; keep countries with
   >= 40 usable years -> 134 countries, 1963-2022, n = 7,842 with lags
```

**Algorithm A2: FWL residualization and the Burke-guided hybrid.**

```
1. Regress growth on country FE + year FE + country linear trends; keep residual g~
2. Regress T and T(t-1) on the same structure; keep residuals T~, T~(t-1)
3. Backbone: least-squares fit of g~ on [1, T~, T~^2, T~ x T_base_adj]
4. Residual branch: LightGBM (300 trees, lr 0.04, 15 leaves, min_child 40)
   fitted to backbone residuals on (T~, T~(t-1), T_base_adj, |lat|, ln GDPpc(t-1))
5. Prediction = backbone + branch
```

**Algorithm A3: Country-block bootstrap of the damage surface.**

```
for b = 1..40:
    resample 134 countries with replacement; stack their full series
    refit backbone + branch on the resample
    evaluate ME(T) on the common 16-point grid via central differences (h = 0.5)
    record curve and its zero crossing
Report pointwise 5th/95th percentile envelope and the crossing distribution
```

**Algorithm A4: Ground-truth attribution audit protocol.**

```
1. Assemble features on the documented synthetic panel:
   drivers {temperature anomaly, drought index, coastal flood risk},
   partial {hurricanes, wildfires}, placebos {longitude, land area, recycling}
2. Pooled audit: fit LightGBM on raw panel; TreeSHAP; mean |phi| ranking
3. Remedy audit: within-transform every variable by country; refit; re-rank
4. Score both audits: Spearman vs documented ordering; Mann-Whitney AUC of
   drivers vs placebos; sign of temperature dependence slope
```

## Appendix B. Extended tables

**Table B1.** Country-grouped cross-validation, full numbers (R², residual-growth target).

| Model | R² full | R² without climate | ΔR² |
|---|---|---|---|
| Ridge | 0.0003 | 0.0007 | −0.0004 |
| Random forest | 0.0008 | −0.0078 | 0.0086 |
| XGBoost | −0.0234 | −0.0274 | 0.0040 |
| LightGBM | −0.0255 | −0.0309 | 0.0054 |
| MLP | −0.1000 | −0.0071 | −0.0929 |
| Burke-guided hybrid | −0.0253 | −0.0253 | 0.0000 |
| Ensemble (RF+LGBM+Hybrid) | −0.0113 |, |, |

**Table B2.** Curve-integrated growth impact of uniform +2 °C warming (pp per year), with bootstrap-envelope bounds; most-affected and least-affected economies.

| Country | Impact | [5%, 95%] | Country | Impact | [5%, 95%] |
|---|---|---|---|---|---|
| Djibouti | −3.48 | [-7.32, -1.55] | Mongolia | +0.81 | [-0.55, 1.67] |
| Mali | −3.48 | [-7.31, -1.55] | Norway | +0.77 | [-0.58, 1.58] |
| Mauritania | −3.47 | [-7.29, -1.54] | Denmark | +0.77 | [-0.50, 2.07] |
| Burkina Faso | −3.47 | [-7.29, -1.54] | Iceland | +0.71 | [-0.62, 1.45] |
| United Arab Emirates | −3.46 | [-7.28, -1.54] | Finland | +0.64 | [-0.67, 1.33] |
| **Ghana** | **−3.39** | [-7.08, -1.48] | Sweden | +0.58 | [-0.73, 1.19] |

**Table B3.** Positioning against the country/regional-panel damage literature.

| Study | Exposure weighting | Trend controls | Uncertainty treatment | Ground-truth XAI audit |
|---|---|---|---|---|
| Dell-Jones-Olken 2012 [2] | Population-weighted | Region×year, country trends | Clustered SEs |, |
| Burke-Hsiang-Miguel 2015 [1] | Population-weighted | Country quadratic trends | Clustered + bootstrap |, |
| Newell-Prest-Sexton 2021 [4] | Population-weighted | Model-averaged | Specification distribution |, |
| Kahn et al. 2021 [26] | Area-based | Heterogeneous trends | HAC panel |, |
| Kotz et al. 2024 [3] (retracted) | Subnational grid | Region FE | Understated spatial dependence [6] |, |
| Krichene et al. 2023 [5] | Event footprints | Country FE | Clustered SEs |, |
| **This study** | **Area vs population contrasted; adjustment decisive** | **Country trends; sensitivity mapped** | **Country-block bootstrap; grouped OOS ΔR²** | **Yes (pooled fails; within repairs)** |

## Appendix C. Core implementation listings

**Listing C1: Burke-guided hybrid (backbone + boosted residual).**

```python
class BurkeHybrid:
    def fit(self,Xtr,ytr,n_est=250):
        Td,Tb=Xtr[:,0],Xtr[:,2]
        A=np.column_stack([np.ones(len(Xtr)),Td,Td**2,Td*Tb])
        self.coef=np.linalg.lstsq(A,ytr,rcond=None)[0]
        self.g=lgb.LGBMRegressor(n_estimators=n_est,learning_rate=0.04,num_leaves=15,
              min_child_samples=40,subsample=0.8,reg_lambda=2,random_state=42,verbose=-1
              ).fit(Xtr,ytr-A@self.coef)
        return self
    def predict(self,Xq):
        Td,Tb=Xq[:,0],Xq[:,2]
        return np.column_stack([np.ones(len(Xq)),Td,Td**2,Td*Tb])@self.coef + self.g.predict(Xq)
```

**Listing C2: Marginal-effect curve and resumable country-block bootstrap.**

```python
def curve(m, Xs, tg=TG, h=0.5):
    out=[]
    base=Xs[SUB] if Xs is X else Xs[rngS.choice(len(Xs),min(1500,len(Xs)),False)]
    for Tb in tg:
        Xp=base.copy();Xm=base.copy();Xp[:,2]=Tb;Xm[:,2]=Tb;Xp[:,0]+=h;Xm[:,0]-=h
        out.append(np.mean(m.predict(Xp)-m.predict(Xm))/(2*h))
    return np.array(out)

# main curves (cheap) - save immediately
if not os.path.exists('p2_curves_main.npz'):
    hyb=BurkeHybrid().fit(X,y,n_est=300)
    c_h=curve(hyb,X)
    lgf=lgb.LGBMRegressor(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=40,
        subsample=0.8,colsample_bytree=0.8,reg_lambda=2,random_state=42,verbose=-1).fit(X,y)
    c_l=curve(lgf,X)
    np.savez('p2_curves_main.npz',tgrid=TG,hyb=c_h,lgbc=c_l,burke=b1+2*b2*TG)
    pickle.dump(hyb,open('p2_hybrid.pkl','wb'))
    # +2C damages now (cheap)
    rec=d[d.year>=2013].copy(); Xr=rec[FEATS].values; X2=Xr.copy(); X2[:,0]+=2
    rec['dmg2C']=hyb.predict(X2)-hyb.predict(Xr)
    rec.groupby(['iso_code','country']).dmg2C.mean().reset_index().sort_values('dmg2C').to_csv('p2_damages2C.csv',index=False)
    print('main curves + damages saved')

# resumable bootstrap
B=40
isos=d.iso_code.unique(); gidx={i:d.index[d.iso_code==i].values for i in isos}
done=[]
if os.path.exists('p2_boot.pkl'): done=pickle.load(open('p2_boot.pkl','rb'))
t0=time.time(); rng=np.random.RandomState(1000+len(done))
while len(done)<B:
    if time.time()-t0>170:
        print('PAUSE at %d/%d'%(len(done),B)); sys.exit(0)
    ii=np.concatenate([gidx[i] for i in rng.choice(isos,len(isos),True)])
    hb=BurkeHybrid().fit(X[ii],y[ii],n_est=200)
    c=curve(hb,X)   # evaluate on common subsample for comparability
    done.append(c); pickle.dump(done,open('p2_boot.pkl','wb'))
print('BOOT COMPLETE %d reps'%len(done))
bc=np.array(done); lo,hi=np.percentile(bc,[5,95],axis=0)
bo=[]
for c in bc:
    sg=np.where(np.diff(np.sign(c))<0)[0]
    if len(sg): bo.append(TG[sg[0]]+1.0)
np.savez('p2_boot_final.npz',lo=lo,hi=hi,boot_opt=np.array(bo))
z=np.load('p2_curves_main.npz'); c=z['hyb']
sg=np.where(np.diff(np.sign(c))<0)[0]
print('Hybrid crossing %.1fC | boot CI [%.1f,%.1f] (n=%d)'%(TG[sg[0]]+1.0 if len(sg) else float('nan'),np.percentile(bo,5),np.percentile(bo,95),len(bo)))
```

**Listing C3: Fixed-effects residualization and econometric anchor.**

```python
import statsmodels.formula.api as smf
d['t_trend'] = d.year - d.year.min()
fe  = smf.ols('growth ~ C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit()
d['g_res'] = fe.resid                      # FWL step 1: residualize outcome
feT = smf.ols('Ta ~ C(iso_code) + C(year) + C(iso_code):t_trend', data=d).fit()
d['T_dev'] = feT.resid                     # FWL step 2: residualize treatment
mB = smf.ols('growth ~ Ta + Ta2 + C(iso_code) + C(year) + C(iso_code):t_trend',
             data=d).fit(cov_type='cluster', cov_kwds={'groups': d.iso_code})
T_opt = -mB.params['Ta'] / (2 * mB.params['Ta2'])   # inverted-U optimum
```

**Listing C4: Ground-truth attribution audit (pooled vs within-transformed).**

```python
feats = true_drivers + partial_drivers + placebos
m  = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03,
                       num_leaves=31, random_state=42).fit(X, y)
sv = shap.TreeExplainer(m).shap_values(X)          # pooled audit
imp_pooled = np.abs(sv).mean(0)
W  = df.groupby('ISO3')[feats + [target]].transform(lambda x: x - x.mean())
mw = lgb.LGBMRegressor(**same_params).fit(W[feats], W[target])
imp_within = np.abs(shap.TreeExplainer(mw).shap_values(W[feats])).mean(0)
auc  = mannwhitneyu(imp[lab==DRIVER], imp[lab==PLACEBO], 'greater').statistic / (n1*n0)
rho  = spearmanr(lab, imp).statistic               # fidelity scores
```


**Listing C5: Within-transformation remedy and refit (audit stage 2).**

```python
# F11-F13 fidelity: pooled vs within + dependence
z=np.load('p2_fidelity.npz',allow_pickle=True)
feats=list(z['feats']); imp=z['imp']; lab=z['lab']
s=pd.read_csv('global_climate_impact_1990_2025.csv')
dd=s.dropna(subset=feats+['GDP_Loss_Climate_Pct','ISO3']).copy()
# within-transform (remedy)
W=dd.groupby('ISO3')[feats+['GDP_Loss_Climate_Pct']].transform(lambda x: x-x.mean())
Xw=W[feats].values; yw=W['GDP_Loss_Climate_Pct'].values
mw=lgb.LGBMRegressor(n_estimators=500,learning_rate=0.03,num_leaves=31,random_state=42,verbose=-1).fit(Xw,yw)
svw=shap.TreeExplainer(mw).shap_values(Xw); impw=np.abs(svw).mean(0)
names=[f.replace('_0to100','').replace('_Index','').replace('_Deg','').replace('_SqKm','').replace('_Pct','').replace('_ug_m3','') for f in feats]
colmap={2:C[2],1:C[1],0:C[5]}
fig,ax=plt.subplots(1,2,figsize=(9.4,3.4))
o=np.argsort(imp); ax[0].barh(np.array(names)[o],imp[o],color=[colmap[l] for l in lab[o]])
ax[0].set_title('(a) Pooled panel: placebos outrank a true driver')
o2=np.argsort(impw); ax[1].barh(np.array(names)[o2],impw[o2],color=[colmap[l] for l in lab[o2]])
ax[1].set_title('(b) Within-transformed: truth restored')
import matplotlib.patches as mp
fig.legend(handles=[mp.Patch(color=C[2],label='documented driver'),mp.Patch(color=C[1],label='partial (via temperature)'),mp.Patch(color=C[5],label='placebo')],ncol=3,loc='lower center',frameon=False,fontsize=8)
fig.suptitle('Ground-truth attribution fidelity (mean |SHAP|)',fontsize=10)
plt.tight_layout(rect=[0,0.07,1,1]); plt.savefig('figs_p2/P2F11_fidelity.png'); plt.close()
```


## Appendix D. Complete country results

**Table D1.** Curve-integrated growth impact of uniform +2 °C warming for all 132 economies (pp per year, most-affected first).

| Country | Impact | [5%, 95%] |
|---|---|---|
| Djibouti | -3.48 | [-7.32, -1.55] |
| Mali | -3.48 | [-7.31, -1.55] |
| Mauritania | -3.47 | [-7.29, -1.54] |
| Burkina Faso | -3.47 | [-7.29, -1.54] |
| United Arab Emirates | -3.46 | [-7.28, -1.54] |
| Gambia | -3.46 | [-7.26, -1.53] |
| Thailand | -3.45 | [-7.24, -1.53] |
| Qatar | -3.44 | [-7.23, -1.52] |
| Vietnam | -3.44 | [-7.21, -1.52] |
| Myanmar | -3.43 | [-7.19, -1.51] |
| Niger | -3.42 | [-7.18, -1.51] |
| Saudi Arabia | -3.42 | [-7.17, -1.51] |
| Benin | -3.42 | [-7.16, -1.51] |
| Singapore | -3.42 | [-7.16, -1.51] |
| Chad | -3.42 | [-7.16, -1.50] |
| Sri Lanka | -3.41 | [-7.15, -1.50] |
| Guinea-Bissau | -3.41 | [-7.14, -1.50] |
| Philippines | -3.41 | [-7.13, -1.50] |
| Bahrain | -3.40 | [-7.11, -1.49] |
| Togo | -3.40 | [-7.11, -1.49] |
| Cambodia | -3.40 | [-7.11, -1.49] |
| Indonesia | -3.39 | [-7.09, -1.49] |
| Ghana | -3.39 | [-7.08, -1.48] |
| Oman | -3.39 | [-7.08, -1.48] |
| Seychelles | -3.39 | [-7.08, -1.48] |
| Haiti | -3.37 | [-7.03, -1.46] |
| Saint Lucia | -3.37 | [-7.03, -1.46] |
| Panama | -3.36 | [-7.00, -1.44] |
| Jamaica | -3.36 | [-6.99, -1.44] |
| Malaysia | -3.36 | [-6.98, -1.43] |
| Nigeria | -3.36 | [-6.98, -1.43] |
| Sierra Leone | -3.35 | [-6.96, -1.42] |
| Barbados | -3.35 | [-6.93, -1.40] |
| Dominican Republic | -3.34 | [-6.92, -1.39] |
| Trinidad and Tobago | -3.34 | [-6.90, -1.38] |
| Nicaragua | -3.34 | [-6.88, -1.37] |
| Kuwait | -3.34 | [-6.88, -1.36] |
| Dominica | -3.33 | [-6.84, -1.34] |
| Cuba | -3.32 | [-6.74, -1.26] |
| Liberia | -3.31 | [-6.72, -1.24] |
| Tanzania | -3.31 | [-6.71, -1.23] |
| India | -3.31 | [-6.70, -1.22] |
| Guinea | -3.31 | [-6.70, -1.22] |
| Bangladesh | -3.31 | [-6.69, -1.21] |
| Comoros | -3.29 | [-6.56, -1.09] |
| Central African Republic | -3.29 | [-6.50, -1.04] |
| Venezuela | -3.28 | [-6.41, -0.95] |
| Equatorial Guinea | -3.28 | [-6.37, -0.92] |
| El Salvador | -3.27 | [-6.31, -0.86] |
| Senegal | -3.27 | [-6.29, -0.84] |
| Honduras | -3.27 | [-6.27, -0.81] |
| Pakistan | -3.26 | [-6.12, -0.67] |
| Congo | -3.25 | [-6.10, -0.65] |
| Cape Verde | -3.25 | [-6.08, -0.64] |
| Cameroon | -3.23 | [-5.99, -0.57] |
| Gabon | -3.22 | [-5.93, -0.52] |
| Democratic Republic of C | -3.18 | [-5.79, -0.43] |
| Laos | -3.16 | [-5.74, -0.40] |
| Angola | -3.10 | [-5.58, -0.31] |
| Iraq | -2.99 | [-5.34, -0.20] |
| Mauritius | -2.95 | [-5.26, -0.16] |
| Algeria | -2.95 | [-5.25, -0.16] |
| Mozambique | -2.90 | [-5.16, -0.13] |
| Guatemala | -2.88 | [-5.13, -0.12] |
| Brazil | -2.85 | [-5.06, -0.10] |
| Uganda | -2.82 | [-5.02, -0.09] |

*Table D1 (continued).*

| Country | Impact | [5%, 95%] |
|---|---|---|
| Paraguay | -2.80 | [-4.98, -0.08] |
| Madagascar | -2.54 | [-4.57, 0.01] |
| Taiwan | -2.41 | [-4.38, 0.04] |
| Libya | -2.35 | [-4.29, 0.05] |
| Ecuador | -2.00 | [-3.86, 0.09] |
| Malawi | -1.59 | [-3.45, 0.07] |
| Egypt | -1.58 | [-3.44, 0.07] |
| Botswana | -1.56 | [-3.43, 0.07] |
| Colombia | -1.39 | [-3.29, 0.05] |
| Zambia | -1.35 | [-3.26, 0.04] |
| Morocco | -1.23 | [-2.25, -0.16] |
| Uruguay | -1.22 | [-2.20, -0.03] |
| Bolivia | -1.20 | [-3.15, 0.01] |
| Peru | -1.19 | [-2.20, 0.04] |
| Syria | -1.13 | [-2.32, -0.21] |
| South Africa | -1.12 | [-2.33, -0.21] |
| Lebanon | -1.11 | [-2.34, -0.21] |
| Kenya | -1.09 | [-2.17, 0.18] |
| Tunisia | -1.09 | [-3.07, -0.02] |
| Mexico | -1.07 | [-2.17, 0.20] |
| Eswatini | -0.94 | [-2.43, -0.21] |
| Australia | -0.91 | [-2.08, 0.26] |
| Namibia | -0.90 | [-2.90, -0.07] |
| Malta | -0.88 | [-2.47, -0.20] |
| Portugal | -0.88 | [-2.06, 0.26] |
| Greece | -0.88 | [-2.06, 0.26] |
| Israel | -0.86 | [-2.85, -0.08] |
| Jordan | -0.81 | [-2.78, -0.10] |
| Cyprus | -0.78 | [-2.58, -0.16] |
| Zimbabwe | -0.77 | [-2.60, -0.16] |
| Nepal | -0.77 | [-1.98, 0.23] |
| Argentina | -0.75 | [-1.96, 0.23] |
| Afghanistan | -0.73 | [-1.95, 0.23] |
| Turkey | -0.72 | [-1.94, 0.23] |
| Lesotho | -0.65 | [-1.89, 0.23] |
| Japan | -0.63 | [-1.87, 0.23] |
| Iran | -0.56 | [-1.82, 0.27] |
| Albania | -0.54 | [-1.81, 0.28] |
| Italy | -0.50 | [-1.79, 0.35] |
| China | -0.48 | [-1.78, 0.37] |
| United States | -0.46 | [-1.76, 0.40] |
| Spain | -0.44 | [-1.74, 0.42] |
| France | -0.36 | [-1.66, 0.48] |
| Bulgaria | -0.36 | [-1.66, 0.48] |
| South Korea | -0.34 | [-1.63, 0.49] |
| Hungary | -0.29 | [-1.57, 0.52] |
| New Zealand | -0.26 | [-1.54, 0.53] |
| Netherlands | -0.24 | [-1.53, 0.54] |
| Belgium | -0.24 | [-1.53, 0.54] |
| Germany | -0.16 | [-1.47, 0.57] |
| Romania | -0.13 | [-1.45, 0.58] |
| United Kingdom | -0.12 | [-1.45, 0.58] |
| Armenia | -0.10 | [-1.44, 0.59] |
| Ireland | -0.10 | [-1.44, 0.59] |
| Poland | +0.10 | [-1.35, 0.68] |
| Switzerland | +0.19 | [-1.30, 0.72] |
| Austria | +0.27 | [-1.20, 0.78] |
| Lithuania | +0.30 | [-1.16, 0.80] |
| Canada | +0.40 | [-0.95, 0.92] |
| Chile | +0.42 | [-0.91, 0.95] |
| Sweden | +0.58 | [-0.73, 1.19] |
| Finland | +0.64 | [-0.67, 1.33] |
| Iceland | +0.71 | [-0.62, 1.45] |
| Denmark | +0.77 | [-0.50, 2.07] |
| Norway | +0.77 | [-0.58, 1.58] |
| Mongolia | +0.81 | [-0.55, 1.67] |

**Table D2.** Panel coverage: AFG (1963-2022); AGO (1963-2022); ALB (1963-2022); ARE (1963-2022); ARG (1963-2022); ARM (1993-2022); AUS (1963-2022); AUT (1963-2022); BDI (1963-2007); BEL (2001-2022); BEN (1963-2022); BFA (1963-2022); BGD (1963-2022); BGR (1963-2022); BHR (1963-2022); BOL (1963-2022); BRA (1963-2022); BRB (1963-2015); BWA (1963-2022); CAF (1963-2022); CAN (1963-2022); CHE (1963-2022); CHL (1963-2022); CHN (1963-2022); CMR (1963-2022); COD (1963-2022); COG (1963-2022); COL (1963-2022); COM (1963-2022); CPV (1963-2022); CRI (1972-2011); CUB (1963-2022); CYP (1963-2022); DEU (1963-2022); DJI (1963-2022); DMA (1963-2022); DNK (1963-2022); DOM (1963-2022); DZA (1963-2022); ECU (1963-2022); EGY (1963-2022); ESP (1963-2022); FIN (1963-2022); FRA (1963-2022); GAB (1963-2022); GBR (1963-2022); GHA (1963-2022); GIN (1963-2022); GMB (1963-2022); GNB (1963-2022); GNQ (1963-2022); GRC (1963-2022); GTM (1963-2022); HND (1963-2022); HTI (1963-2022); HUN (1963-2022); IDN (1963-2022); IND (1963-2022); IRL (1963-2022); IRN (1963-2022); IRQ (1963-2022); ISL (1963-2022); ISR (1963-2022); ITA (1963-2022); JAM (1963-2022); JOR (1963-2022); JPN (1963-2022); KEN (1963-2022); KHM (1963-2022); KOR (1963-2022); KWT (1963-2022); LAO (1963-2022); LBN (1963-2022); LBR (1963-2022); LBY (1963-2022); LCA (1963-2022); LKA (1963-2022); LSO (1963-2022); LTU (1993-2022); MAR (1963-2022); MDG (1963-2022); MEX (1963-2022); MLI (1963-2022); MLT (1963-2022); MMR (1963-2022); MNG (1963-2022); MOZ (1963-2022); MRT (1963-2022); MUS (1963-2022); MWI (1963-2022); MYS (1963-2022); NAM (1963-2022); NER (1963-2022); NGA (1963-2022); NIC (1963-2022); NLD (1963-2022); NOR (1963-2022); NPL (1963-2022); NZL (1963-2022); OMN (1963-2022); PAK (1963-2022); PAN (1966-2022); PER (1962-2022); PHL (1963-2022); POL (1963-2022); PRT (1963-2022); PRY (1963-2022); QAT (1963-2022); ROU (1963-2022); SAU (1963-2022); SEN (1963-2022); SGP (1965-2022); SLE (1963-2022); SLV (1963-2022); SWE (1963-2022); SWZ (1963-2022); SYC (1963-2022); SYR (1963-2022); TCD (1963-2022); TGO (1963-2022); THA (1963-2022); TTO (1963-2022); TUN (1963-2022); TUR (1963-2022); TWN (1963-2022); TZA (1963-2022); UGA (1963-2022); URY (1963-2022); USA (1963-2022); VEN (1963-2022); VNM (1963-2022); ZAF (1963-2022); ZMB (1963-2022); ZWE (1963-2022).
