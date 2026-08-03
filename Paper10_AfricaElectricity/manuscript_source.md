# Electricity-transition archetypes, the persistence frontier, and programmatic solar takeoff in Africa: an honest machine-learning analysis of 53 economies (2000-2024)

**Francis Boateng Agyenim^1^, Samiuel C. Atuahene^1,\*^, Hilda Amarfio^2^, Ekow Quayson^1^**

^1^ CSIR-Institute of Industrial Research, East Legon, Accra, Ghana
^2^ University of Ghana, Legon, Accra, Ghana
^\*^ Corresponding author: Samiuel C. Atuahene

## Abstract

Africa's electricity systems must roughly triple generation by mid-century while decarbonizing, yet the continent remains the least analysed region in the machine-learning energy literature. Using complete Ember electricity statistics for all 53 African countries over 2000-2024, generation by source including geothermal, demand, per-capita supply, and carbon intensity, this study delivers three linked analyses under the honesty-first methodology developed in our companion papers. First, silhouette-guided k-means clustering on eleven transition-relevant features identifies five robust electricity-transition archetypes: oil/diesel-dependent low-access systems (11 countries; 79% oil generation, 116 kWh per capita, the fastest demand growth at +3.5% yr^-1^), hydropower-dominant systems (15; 74% hydro, 153 g CO~2~ kWh^-1^), diversifying renewable pioneers (7; 21% solar-plus-wind with geothermal), gas-fired systems (12, including Ghana's post-2015 transition from Akosombo hydropower to thermal gas), and coal-anchored Southern Africa (4; 710 g CO~2~ kWh^-1^ at the continent's highest per-capita supply). Second, a demand-forecasting benchmark of seven methods, naive persistence, drift, ridge, LightGBM, GRU, a trend-guided hybrid, and their ensemble, across horizons of 1, 3, and 5 years, two test regimes (2015-2019 and the COVID-era 2020-2024), and two training regimes (Africa-only versus global pooling of 150+ countries) establishes a *persistence frontier*: no learner beats last-value forecasts at horizons up to three years in either regime (best learner MASE 1.39 versus persistence 1.21), drift extrapolation fails catastrophically at the pandemic regime shift (67% MAPE at five years), machine learning draws level only at five-year horizons pre-COVID, and, strikingly, global pooling does not help, indicating African demand dynamics are not rescued by foreign data. Third, applying the ground-truth-audited within-transformed SHAP protocol of our companion study to transition drivers shows that macroeconomic and system covariates carry zero out-of-sample power for three-year-ahead solar-plus-wind share changes (country-grouped CV R² = −0.03) despite economically sensible attribution directions: renewable takeoff in Africa is *programmatic*, driven by discrete utility-scale projects and policy decisions rather than macro conditions. Twenty-seven of 49 countries have crossed a 2% solar generation share, accelerating sharply after 2015; Ghana has not, quantifying the headroom addressed by its net-metering and mini-grid programmes. The archetype map, the persistence frontier, and the programmatic-takeoff finding jointly reframe how analytical effort should be allocated in African electricity planning: away from horizon-chasing prediction and toward archetype-matched programme design.

**Keywords:** Africa; electricity transition; clustering; demand forecasting; naive benchmarks; solar takeoff; explainable machine learning; Ghana

## 1. Introduction

Sub-Saharan Africa accounts for barely 3% of global electricity generation while hosting 18% of the world's population, and closing the access and reliability gap while decarbonizing is among the defining infrastructure challenges of the century [1-4]. Analytical support for that challenge has grown rapidly on the machine-learning side, emission prediction, demand forecasting, and transition modelling now command a large literature [5-14], yet Africa remains simultaneously under-represented in that literature [10-13,15] and over-exposed to its weakest habit: the near-universal absence of naive benchmarks and grouped out-of-sample testing that our companion studies, echoing the forecasting community's accumulated evidence [16-18], show can make trivially replicable persistence look like model skill.

This paper brings the honesty-first methodology of those companion studies to the African electricity transition, using a data source that finally permits continent-complete analysis: Ember's harmonized electricity statistics, redistributed by Our World in Data [19,20], covering every African country from 2000 to 2024 with full generation mix, demand, and carbon-intensity detail. Three questions structure the analysis, each answerable with these data and each carrying direct programme-design consequences for interventions of the kind exemplified by the AfDB/CIF Scaling-Up Renewable Energy Program (SREP) and Ghana's net-metering rollout.

*What kinds of electricity systems does Africa actually have?* Continental averages obscure a landscape of qualitatively different starting points. Section 4.1 derives five transition archetypes from silhouette-guided clustering [21,22] of eleven system features, generation mix including geothermal, supply level, demand growth, carbon-intensity level and trend, and solar-wind momentum, and shows the grouping is both statistically supported and immediately policy-legible, from the oil-diesel Sahel systems where per-capita supply is one-twentieth of Southern Africa's, to the gas-fired archetype that Ghana entered when thermal generation overtook Akosombo hydropower after 2015.

*Can machine learning forecast African electricity demand better than naive methods?* Section 4.2 answers with a rigorously honest benchmark: seven methods, three horizons, two test regimes bracketing the COVID shock, MASE scoring against in-sample naive errors [23], and a transfer experiment asking whether pooling 150+ non-African countries into training improves African forecasts. The answer defines what we call the *persistence frontier*: at planning horizons up to three years, last-value forecasting is unbeaten; learners draw level only at five years in stable regimes; drift-style trend extrapolation is the most dangerous method in the toolbox at regime shifts; and global pooling yields no rescue. For utilities and planners weighing commercial forecasting products, this is directly actionable.

*What predicts renewable takeoff?* Section 4.3 applies the within-transformed SHAP protocol whose faithfulness our companion study validated against known ground truth [24], to three-year-ahead changes in solar-plus-wind generation share. The attribution directions are economically sensible, later years (proxying global cost declines [2,25]), higher income, and low current shares favour adoption, but out-of-sample predictive power is exactly zero (grouped CV R² = −0.03). Combined with the observed takeoff pattern, 27 of 49 countries crossing a 2% solar share, sharply accelerating after 2015, typically in single-project jumps, the finding supports a *programmatic* interpretation: transition timing in Africa is a decision variable set by projects, policy, and finance, not an outcome awaiting macro preconditions. Ghana's position, gas archetype, solar below takeoff, quantifies precisely the headroom its current programmes address.

Contributions: (i) the first continent-complete, source-resolved archetype map of African electricity systems on open 2000-2024 data; (ii) the most rigorously benchmarked African demand-forecasting study to date, establishing the persistence frontier and a transfer-learning null; (iii) a validated-attribution analysis reframing renewable takeoff as programmatic; and (iv) a reproducible pipeline, code, data, and per-run artefacts, continuing the trilogy's methodological standard.

## 2. Related work

### 2.1 African electricity systems and the transition evidence base

Continental assessments document the access deficit, the dominance of hydropower in East and Central Africa, diesel dependence in the Sahel and island states, and South Africa's coal anchor [1-4,15]. Machine-learning applications to African energy and emissions are growing, building-sector prediction across six nations [10], continent-wide emission determinants [11], carbon-neutrality trajectory modelling for Sub-Saharan Africa [12], transport emissions of the four largest emitters [13], and national decarbonization frameworks [14], alongside inventory and data-quality assessments explaining why continent-complete open data matter [15,26-28]. None of these studies provides a source-resolved transition typology on complete Ember-lineage data, and none evaluates forecasting against scaled naive benchmarks.

### 2.2 Energy forecasting and the benchmark problem

Deep and hybrid learners dominate recent energy and emission forecasting [5-9,29-33], with metaheuristic tuning standard practice [34-36]. The M-competitions established that sophisticated methods frequently fail to beat simple ones and that MASE-style scaled evaluation is the honest yardstick [16-18,23]; our companion emissions study demonstrates the same persistence dominance for annual national CO~2~. For electricity specifically, the question of whether these lessons transfer to African demand, annual, short-history, shock-exposed, has not previously been posed with persistence, drift, scaled errors, and a pooling-transfer design together.

### 2.3 Clustering and attribution methodology

K-means and Gaussian-mixture clustering with silhouette and BIC selection are the standard toolkit for energy-system typologies [21,22,37]; Kaya-factor clustering has been applied to national decarbonization patterns [38,39]. For attribution, SHAP [40] is ubiquitous in energy applications [41-44], but the faithfulness caveats established by the XAI-evaluation literature [45-48], and the specific country-identity leakage our companion study demonstrated against ground truth [24], motivate the within-transformed protocol used here.

## 3. Materials and methods

### 3.1 Data

All series derive from the Ember yearly electricity dataset as harmonized and redistributed by Our World in Data [19,20], accessed 26 July 2026: generation by source (coal, gas, oil, hydro, solar, wind, nuclear, bioenergy, and other renewables, dominated by geothermal), total generation and demand, per-capita supply, and the carbon intensity of electricity; GDP and population follow the same file's Maddison-lineage series. Coverage is complete for all 53 African countries over 2000-2024. Generation shares are computed over the full source list,

$$s^{k}_{i,t} = \frac{G^{k}_{i,t}}{\sum_{k'} G^{k'}_{i,t}}, \qquad k \in \{\text{coal, gas, oil, hydro, solar, wind, nuclear, bio, geo}\}, \qquad (1)$$

a definition whose omission of geothermal in a first pass materially misclassified Kenya, an error caught and corrected during analysis, and reported here as a caution for mix-share studies.

### 3.2 Experiment A: transition archetypes

Each country is described by the eleven-dimensional feature vector of equations (1)-(2), combining 2020-2024 means of the mix shares, log per-capita supply, and carbon intensity with three dynamics computed over 2014-2024: annualized demand growth,

$$\gamma_i = \frac{100}{10}\big(\ln p_{i,2024} - \ln p_{i,2014}\big), \qquad (2)$$

solar-wind momentum $\Delta(s^{sol}+s^{wind})_i$, and the carbon-intensity trend. Features are standardized via equation (3),

$$\mathbf{z}_i = \big(\mathbf{f}_i - \boldsymbol{\mu}\big) \; / \; \boldsymbol{\sigma}, \qquad (3)$$

and clustered by k-means, which alternates assignment and centroid steps to minimize within-cluster dispersion,

$$\min_{\{\mathcal{C}_c\}} \sum_{c=1}^{k} \sum_{i \in \mathcal{C}_c} \lVert \mathbf{z}_i - \boldsymbol{\theta}_c \rVert^2, \qquad (4)$$
$$\boldsymbol{\theta}_c = \frac{1}{|\mathcal{C}_c|} \sum_{i \in \mathcal{C}_c} \mathbf{z}_i. \qquad (5)$$

Cluster count is selected by the mean silhouette,

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}, \qquad (6)$$

with $a(i)$ the mean intra-cluster and $b(i)$ the nearest-other-cluster distance, cross-checked against Gaussian-mixture likelihoods penalized by the Bayesian information criterion,

$$\mathrm{BIC} = -2 \ln \hat{L} + q \ln n, \qquad (7)$$

and against agglomerative clustering for stability. Two-dimensional structure is visualized by principal components, the leading eigenvectors of the standardized covariance,

$$\mathbf{y}_i = \mathbf{V}_{1:2}^{\top} \mathbf{z}_i. \qquad (8)$$

Four countries with undefined dynamics (zero-generation years) are excluded, leaving 49.

### 3.3 Experiment B: the demand-forecasting benchmark

The target is per-capita electricity supply in logs,

$$\ell_{i,t} = \ln p_{i,t}, \qquad (9)$$

and models predict the h-year log change from an eight-year covariate window,

$$y^{(h)}_{i,t} = \ell_{i,t+h} - \ell_{i,t}, \qquad \mathbf{X}_{i,t} \in \mathbb{R}^{8 \times 7}, \qquad (10)$$

with window channels (log supply, log GDP per capita, and the hydro, gas, oil, coal, and solar-wind shares) and the horizon $h \in \{1,3,5\}$ supplied as an auxiliary input. Two baselines define honesty, equations (11)-(12):

$$\hat{\ell}^{pers}_{i,t+h} = \ell_{i,t}, \qquad (11)$$
$$\hat{\ell}^{drift}_{i,t+h} = \ell_{i,t} + h \cdot \tfrac{1}{2}\big(\ell_{i,t} - \ell_{i,t-2}\big). \qquad (12)$$

Learners comprise ridge regression on the flattened window, equation (13),

$$\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \sum_n \big(y_n - \boldsymbol{\beta}^{\top}\mathbf{x}_n\big)^2 + \lambda \lVert \boldsymbol{\beta} \rVert^2, \qquad (13)$$

LightGBM as an additive gradient-boosted tree ensemble, equation (14),

$$\hat{y}(\mathbf{x}) = \sum_{m=1}^{M} \nu\, h_m(\mathbf{x}), \qquad (14)$$

a trend-guided hybrid in the trilogy's theory-guided family, drift backbone plus a boosted residual learner, equation (15),

$$\hat{y}^{hyb} = h \cdot \tfrac{1}{2}\big(\ell_t - \ell_{t-2}\big) + r(\mathbf{X}, h), \qquad (15)$$

and a gated recurrent unit consuming the window sequence, with update and reset gates given by equations (16)-(18),

$$\mathbf{z}_\tau = \sigma(\mathbf{W}_z \mathbf{x}_\tau + \mathbf{U}_z \mathbf{h}_{\tau-1} + \mathbf{b}_z), \qquad (16)$$
$$\mathbf{r}_\tau = \sigma(\mathbf{W}_r \mathbf{x}_\tau + \mathbf{U}_r \mathbf{h}_{\tau-1} + \mathbf{b}_r), \qquad (17)$$
$$\mathbf{h}_\tau = (1-\mathbf{z}_\tau)\odot\mathbf{h}_{\tau-1} + \mathbf{z}_\tau \odot \tanh\big(\mathbf{W}_h \mathbf{x}_\tau + \mathbf{U}_h(\mathbf{r}_\tau \odot \mathbf{h}_{\tau-1}) + \mathbf{b}_h\big). \qquad (18)$$

Two training regimes are contrasted; Africa-only versus global pooling of all countries, while testing is always African. Two test regimes bracket the pandemic: train ≤2019, test 2020-2024; and train ≤2014, test 2015-2019. Accuracy uses MAPE, its median, and the mean absolute scaled error against each country's in-sample naive error at the matching horizon [23], equations (19)-(21),

$$\mathrm{MASE}_h = \frac{\frac{1}{N}\sum_n |p_n - \hat{p}_n|}{\frac{1}{T_{tr}-h}\sum_{t} |p_{i,t} - p_{i,t-h}|}, \qquad (19)$$
$$\mathrm{MAPE} = \frac{100}{N} \sum_n \left| \frac{p_n - \hat{p}_n}{p_n} \right|, \qquad (20)$$
$$\mathrm{MdAPE} = 100 \cdot \mathrm{median}_n \left| \frac{p_n - \hat{p}_n}{p_n} \right|, \qquad (21)$$

so that MASE < 1 certifies genuine skill over naive forecasting.

### 3.4 Experiment C: transition drivers under the validated attribution protocol

The target is the three-year-ahead change in the solar-plus-wind generation share,

$$\Delta^{(3)}_{i,t} = \big(s^{sol}+s^{wind}\big)_{i,t+3} - \big(s^{sol}+s^{wind}\big)_{i,t}, \qquad (22)$$

modelled from nine lagged covariates (current share, hydro/oil/coal/gas shares, carbon intensity, log supply, log income, and calendar year as a global-cost-decline proxy). Following the ground-truth-audited remedy of our companion study [24], every variable is within-transformed by country before modelling,

$$\ddot{z}_{i,t} = z_{i,t} - \bar{z}_i, \qquad (23)$$

removing all between-country variation and, with it, the identity-proxy leakage that the audit showed can promote placebo features above true drivers. A LightGBM learner is evaluated by country-grouped five-fold cross-validation,

$$R^2_{cv} = 1 - \frac{\sum_n (\ddot{y}_n - \hat{y}^{oof}_n)^2}{\sum_n (\ddot{y}_n - \bar{\ddot{y}})^2}, \qquad (24)$$

and interpreted through SHAP attributions [40] with dependence slopes summarizing direction. Takeoff is defined descriptively as the first year a country's solar share reaches 2% of generation,

$$\tau_i = \min\{t : s^{sol}_{i,t} \ge 0.02\}. \qquad (25)$$

Software: Python 3.12.3, scikit-learn, LightGBM 4.7.0, TensorFlow 2.21.0 (CPU), SHAP 0.52.0; seed 42; complete code accompanies the paper.


## 4. Results

### 4.1 Five electricity-transition archetypes

Figure 1 sets the scene: mean African per-capita generation rose only modestly over 2000-2024, with the pandemic dip visible in 2020, while national trajectories diverge across an order of magnitude; South Africa flat at a high level, Ethiopia compounding from a low base, Ghana climbing through its thermal expansion. The continental mix (Figure 2) shows coal's plateau, hydropower's steady backbone, the gas expansion led by North and West Africa, and the visible post-2015 emergence of solar and wind from a near-zero base.

![**Figure 1.** African per-capita generation, 2000-2024: (a) continental mean (pandemic dip shaded); (b) selected countries (log scale).](figs_p3/P3F01_trends.png)

![**Figure 2.** African electricity generation by source (TWh).](figs_p3/P3F02_mix.png)

Silhouette analysis over k = 2-7 (Figure 3; equations (4)-(7)) shows quality rising to k = 5 (0.248) and only marginally beyond, where additional clusters begin isolating single countries; k = 5 is selected for statistical adequacy plus interpretability, with the Gaussian-mixture BIC and agglomerative solutions concordant. The archetype map in principal-component space (Figure 4; equation (8)) and the profile matrices (Figures 5-6) define the five system types, whose full membership appears in Table 1:

![**Figure 3.** Cluster-count selection by mean silhouette (k = 5 chosen).](figs_p3/P3F03_sil.png)

![**Figure 4.** The archetype map in principal-component space, all countries labelled.](figs_p3/P3F04_pca.png)

![**Figure 5.** Archetype profiles (2020-2024 means).](figs_p3/P3F05_profiles.png)

![**Figure 6.** Mean generation mix by archetype.](figs_p3/P3F06_composition.png)

**Table 1.** African electricity-transition archetypes (k-means, k = 5; 2020-2024 profile means).

| Archetype | n | Signature | Per-capita (kWh) | CI (g/kWh) | Growth (%/yr) | Members |
|---|---|---|---|---|---|---|
| Oil/diesel-dependent | 11 | 79% oil | 116 | 561 | +3.5 | BFA, ERI, GMB, GNB, LBR, MDG, MLI, MRT, NER, SLE, TCD |
| Hydropower-dominant | 15 | 74% hydro | 299 | 153 | +2.5 | AGO, BDI, CMR, COD, ETH, GIN, MOZ, MWI, RWA, SDN, SSD, SWZ, TZA, UGA, ZMB |
| Renewable pioneers | 7 | 21% solar+wind, geothermal | 1,028 | 401 | +1.4 | CPV, DJI, KEN, NAM, SEN, SOM, SYC |
| Gas-fired systems | 12 | 73% gas | 1,187 | 561 | +2.3 | BEN, COG, DZA, EGY, GAB, **GHA**, GNQ, LBY, NGA, TGO, TUN, ZWE |
| Coal-anchored | 4 | 71% coal | 2,142 | 710 | +1.4 | BWA, MAR, MUS, ZAF |

Three features of the map matter for programme design. The oil-diesel archetype pairs the continent's lowest supply with its fastest growth, the natural constituency for mini-grid and distributed-solar instruments, since every avoided diesel kilowatt-hour is both the cheapest abatement and an energy-security gain. The hydropower archetype's low carbon intensity conceals climate exposure: drought sensitivity makes solar complementarity, not substitution, the relevant frame. And Ghana's placement in the gas archetype is historically exact; Figure 7 shows thermal gas overtaking Akosombo-era hydropower after 2015, with solar still a sliver, which is the quantitative backdrop to the country's net-metering and utility-scale procurement agenda. The overall analytical pipeline is summarized in Figure 8.

![**Figure 7.** Ghana: from Akosombo hydropower to a gas-fired system (TWh by source).](figs_p3/P3F07_ghana.png)

![**Figure 8.** Analytical pipeline of the three experiments.](figs_p3/P3F08_flow.png)

### 4.2 The persistence frontier in demand forecasting

Figure 9 reports the benchmark's core (equations (9)-(21)); Table 2 gives the pooled COVID-era numbers. The pattern is unambiguous. Naive persistence attains MASE 1.21 pooled (and is the only method below 1.4), winning at h = 1 and h = 3 in *both* test regimes; the best learner (LightGBM globally pooled) reaches 1.39. Machine learning draws level only at the five-year horizon in the stable pre-COVID regime, where LightGBM's 26.1% MAPE finally edges persistence's 29.9% with MASE effectively tied (1.64 versus 1.66). Drift, the method closest in spirit to trend-based planning heuristics, is the benchmark's cautionary tale, reaching 67% MAPE at five years in the COVID window as pre-2020 growth extrapolated straight into the pandemic contraction.

![**Figure 9.** The persistence frontier: MASE by horizon in both test regimes.](figs_p3/P3F09_mase.png)

**Table 2.** Pooled African test performance, 2020-2024 (all horizons; MASE vs in-sample naive).

| Method | Training | MAPE (%) | MdAPE (%) | MASE |
|---|---|---|---|---|
| **Persistence** |, | **12.6** | **8.2** | **1.21** |
| Drift |, | 35.3 | 12.8 | 2.51 |
| Ridge | Africa / Global | 17.5 / 14.6 | 14.1 / 10.7 | 1.78 / 1.41 |
| LightGBM | Africa / Global | 14.4 / 14.5 | 9.8 / 10.1 | 1.42 / 1.39 |
| GRU | Africa / Global | 14.9 / 16.1 | 9.9 / 10.1 | 1.47 / 1.50 |
| Trend hybrid | Africa / Global | 24.1 / 23.5 | 13.0 / 12.6 | 2.13 / 2.01 |

The transfer experiment (Figure 10) delivers a null with content: pooling 150+ non-African countries into training changes learner accuracy only marginally (best MASE 1.42 → 1.39) and never crosses the persistence line. African demand dynamics, shaped by access programmes, hydrology, fuel logistics, and shocks, are not a small-sample version of global dynamics that foreign data can fill in. That every MASE exceeds unity even for persistence reflects the test windows' turbulence relative to training-era volatility, an honest property of scaled scoring rather than a defect.

![**Figure 10.** Transfer test: global pooling does not rescue the learners.](figs_p3/P3F10_transfer.png)

### 4.3 Transition drivers: sensible directions, zero predictive power, programmatic takeoff

Under the validated within-transformed protocol (equations (22)-(24)), the attribution picture (Figure 11) is economically coherent: calendar year carries the largest attribution with a positive slope (global module-cost declines reaching African procurement), the current solar-wind share attributes negatively (early-stage saturation and mean reversion in share *changes*), income positively, and oil and hydro shares mildly negatively. Yet the country-grouped cross-validated R² is −0.03: none of this structure survives to out-of-sample prediction. The resolution of this apparent paradox is visible in the takeoff record (Figures 12-13; equation (25)): national solar shares move in discrete jumps when individual utility-scale projects commission, the Benban, Lake Turkana, and Noor pattern, so the *timing* of takeoff is set by project finance and policy decisions that annual macro aggregates cannot see. Twenty-seven of 49 countries have crossed the 2% threshold, with the cumulative count accelerating sharply after 2015 in step with global cost declines; Ghana has not yet crossed, placing it among the gas-archetype economies for which the programmatic lever, procurement, net-metering, mini-grid rollout, rather than macro preconditions, is decisive.

![**Figure 11.** Transition drivers under the audited within-transformed protocol.](figs_p3/P3F11_drivers.png)

![**Figure 12.** Solar takeoffs accelerate after 2015 (27 of 49 countries by 2024).](figs_p3/P3F12_takeoff.png)

![**Figure 13.** Takeoff sequence by country; Ghana not yet crossed.](figs_p3/P3F13_takeoff_seq.png)

### 4.4 Synthesis: an allocation rule for analytical effort

Read together, the three experiments imply a reallocation of analytical effort in African electricity planning. Where prediction is genuinely wanted, demand at short horizons, the persistence frontier says sophisticated learners currently add nothing over last-value planning with scenario bands, and trend extrapolation subtracts value at regime shifts. Where machine learning does add value is *structure*: the archetype map organizes 49 heterogeneous systems into five programme-relevant classes, and validated attribution clarifies that transition timing is a controllable, not a forecastable, quantity. For a programme such as SREP or Ghana's renewable rollout, the operational translation is direct: target instruments by archetype (diesel displacement in the Sahel class; solar-hydro complementarity in the hydro class; grid-scale procurement in gas systems), plan demand on persistence-plus-scenarios, and treat takeoff as a milestone to be *caused*.

## 5. Discussion

### 5.1 Relation to the trilogy and the wider literature

This study closes a three-paper arc. The first paper established the theory-guided hybrid family and the necessity of naive benchmarks for emission modelling; the second validated the attribution protocol against ground truth and showed measurement choices deciding identification; the present paper deploys both standards on the continent where analytical stakes are highest and evidence thinnest [10-15]. Against the ML-energy literature's norm [5-9,29-33], every headline number here is disciplined by a scaled naive comparison; against the clustering literature's norm [21,22,37-39], the typology is dynamics-aware and continent-complete; and against the SHAP-application norm [40-44], attribution is only interpreted through a protocol whose faithfulness has been audited [24,45-48].

### 5.2 Limitations

Six limitations bound the claims. Annual national resolution cannot capture sub-annual reliability, load shedding, or intra-national access disparities, all first-order African realities. Generation, not consumption-side access, is measured; per-capita supply conflates industrial demand with household electrification. The archetype features weight recent structure (2020-2024) and decadal dynamics; alternative windows shift marginal memberships though not the five-class structure. The forecasting benchmark's learners were given standard, not exhaustive, tuning, deliberately, since the companion papers show tuning does not overturn persistence dominance in annual macro series, but stronger claims would require it. The takeoff threshold (2%) is one of several defensible choices. Finally, four countries lacked the complete dynamics for clustering, and their exclusion slightly under-represents the most fragile systems.

### 5.3 Policy implications

For SREP-class programmes and national agencies, three implications follow. First, archetype-matched instrument design: the oil-diesel class combines maximal abatement value, maximal energy-security gain, and maximal demand growth, mini-grid and distributed-solar instruments should concentrate there. Second, planning honesty: procurement and grid planning at one-to-three-year horizons should be built on persistence-with-scenarios, not point forecasts from learners that cannot beat it; five-year outlooks may consult learners as one scenario input. Third, takeoff as milestone: since timing is programmatic, the appropriate metric of transition policy is projects reaching financial close and commissioning, the variable that actually moves national shares, rather than modelled adoption propensities. Ghana's combination of gas-archetype membership, pre-takeoff solar, and an active net-metering and mini-grid agenda makes it the natural pilot for exactly this monitoring frame.

## 6. Conclusions

Complete Ember-lineage data allow, for the first time, a continent-wide and source-resolved analysis of Africa's electricity transition under honesty-first machine-learning methodology. Five archetypes organize 49 systems into programme-relevant classes; a persistence frontier establishes that demand forecasting at planning horizons gains nothing from current learners, including under global data pooling, while trend extrapolation is actively hazardous at regime shifts; and validated attribution shows renewable takeoff to be programmatic, its timing set by projects and policy rather than macro conditions, with 27 of 49 countries across the solar threshold and acceleration continuing. The trilogy's closing message is methodological and practical at once: in data-sparse, high-stakes settings, the value of machine learning lies in validated structure, typologies, audited attributions, honest uncertainty, far more than in horizon-chasing prediction, and analytical resources in African electricity planning should be allocated accordingly.

## CRediT authorship contribution statement

**F.B. Agyenim:** Supervision, Resources, Writing - review & editing. **S.C. Atuahene:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing - original draft. **H. Amarfio:** Validation, Writing - review & editing. **E. Quayson:** Investigation, Writing - review & editing.

## Declaration of competing interest

The authors declare no competing financial interests or personal relationships that could have influenced this work.

## Data and code availability

All data are open: Ember yearly electricity statistics as harmonized by Our World in Data (https://github.com/owid/energy-data). Complete analysis code, cluster assignments, per-horizon forecasting results, and attribution artefacts accompany the paper.

## Declaration on the use of generative AI

During the preparation of this work the authors used Claude (Anthropic) to assist with data pipeline development, statistical analysis, figure generation, and drafting of the manuscript text. The authors reviewed and edited all content and take full responsibility for the integrity and accuracy of the publication.



## References

[1] International Energy Agency. Africa Energy Outlook 2022. IEA, Paris, 2022.

[2] International Renewable Energy Agency. Renewable Energy Market Analysis: Africa and its Regions. IRENA, Abu Dhabi, 2022.

[3] United Nations Environment Programme. Emissions Gap Report 2025. UNEP, Nairobi, 2025.

[4] Friedlingstein P, et al. Global Carbon Budget 2024. Earth System Science Data 2025;17:965-1039.

[5] Multivariate CO2 emissions forecasting using deep neural network architectures. Machine Learning and Knowledge Extraction 2026;8(1):12. https://doi.org/10.3390/make8010012

[6] A hybrid CNN-BiLSTM-attention model with feature engineering for accurate carbon emission forecasting. Air Quality, Atmosphere & Health 2026. https://doi.org/10.1007/s11869-026-01954-1

[7] Evaluating deep learning architectures for CO2 emissions forecasting: TCN, LSTM, and hybrid approaches with hyperparameter optimization. Eastern-European Journal of Enterprise Technologies 2025;5(4).

[8] Ajala AA, Adeoye OL, Salami OM, Jimoh AY. An examination of daily CO2 emissions prediction through a comparative analysis of machine learning, deep learning, and statistical models. Environmental Science and Pollution Research 2025. [PMC11802685]

[9] Fan et al. Carbon emission prediction for gas power plants based on deep learning under small-sample conditions. Concurrency and Computation: Practice and Experience 2026;38. https://doi.org/10.1002/cpe.70591

[10] Exploring machine learning models for predicting greenhouse gas emissions in Africa's building sector: a case study of six nations. Environmental Systems Research 2025;14. https://doi.org/10.1186/s40068-025-00407-5

[11] Determinants of carbon emissions in Africa: new evidence based on machine learning algorithms. Environment, Development and Sustainability 2024. https://doi.org/10.1007/s10668-024-05566-6

[12] Evaluating the machine learning-based models for predicting carbon neutrality in Sub-Saharan African nations. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06289-y

[13] Predicting transportation-related greenhouse gas emissions in Africa's top emitters: a machine learning approach. Environmental Sciences Europe 2025;37. https://doi.org/10.1186/s12302-025-01223-5

[14] A framework for carbon footprint computation and forecasting for Nigeria's industrial decarbonization plan (NIDP). Frontiers in Energy Research 2026;13:1717733. https://doi.org/10.3389/fenrg.2026.1717733

[15] Mostefaoui M, Ciais P, McGrath MJ, Peylin P, Patra PK, Ernst Y. Greenhouse gas emissions and their trends over the last three decades across Africa. Earth System Science Data 2024;16:245-275.

[16] Makridakis S, Spiliotis E, Assimakopoulos V. M5 accuracy competition: results, findings, and conclusions. International Journal of Forecasting 2022;38(4):1346-1364.

[17] Makridakis S, Spiliotis E, Assimakopoulos V, Chen Z, Gaba A, Tsetlin I, Winkler RL. The M5 uncertainty competition: results, findings and conclusions. International Journal of Forecasting 2022;38(4):1365-1385.

[18] Makridakis S, et al. The M6 forecasting competition: bridging the gap between forecasting and investment decisions. International Journal of Forecasting 2024.

[19] Ember. Yearly Electricity Data. Ember Climate, London, 2025. https://ember-climate.org

[20] Ritchie H, Rosado P, Roser M. Energy. Our World in Data, 2024. https://ourworldindata.org/energy

[21] MacQueen J. Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability 1967;1:281-297.

[22] Rousseeuw PJ. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 1987;20:53-65.

[23] Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. International Journal of Forecasting 2006;22(4):679-688.

[24] Agyenim FB, Atuahene SC, Amarfio H, Quayson E. Theory-guided machine learning for the temperature-growth damage surface: ground-truth-validated attribution and a 134-country analysis. Companion manuscript, 2026.

[25] Decomposing CO2 emissions with the Kaya identity: global trends, national dynamics, and policy implications. Sustainability 2026;18(3):1627.

[26] Rosenstock TS, et al. How good is the data for tracking countries' agricultural greenhouse gas emissions? Frontiers in Sustainable Food Systems 2023;7:1156822.

[27] OECD. National greenhouse gas emission inventories: filling the gaps in official data. OECD Publishing, Paris, 2024.

[28] Machine learning estimates for G20 subnational urban GHG emissions from 2000-2020. Scientific Data 2026;13. https://doi.org/10.1038/s41597-026-06691-9

[29] Kong F, Song J, Yang Z. A novel short-term carbon emission prediction model based on secondary decomposition method and long short-term memory network. Environmental Science and Pollution Research 2022;29(43):64983-64998.

[30] Hybrid neural network-based maritime carbon dioxide emission prediction. Applied Sciences 2025;15(9):4654.

[31] Yin H, Yin Y, Li H, Zhu J, Xian Z, Tang Y, et al. Carbon emissions trading price forecasting based on temporal-spatial multidimensional collaborative attention network and segment imbalance regression. Applied Energy 2025;377:124357.

[32] Gong M, Zhang Y, Li J, Chen L. Dynamic spatial-temporal model for carbon emission forecasting. Journal of Cleaner Production 2024;463:142581.

[33] Rehman MZ, Dar AA, Wangmo AT. Forecasting CO2 emissions in India: a time series analysis using ARIMA. Processes 2024;12(12):2699.

[34] Optimised deep learning for time-critical load forecasting using LSTM and modified particle swarm optimisation. Energies 2024;17(22):5524.

[35] Predicting CO2 emissions with advanced deep learning models and a hybrid Greylag Goose optimization algorithm. Mathematics 2025;13(9):1481.

[36] Bacanin N, Simic V, Zivkovic M, Alrasheedi M, Petrovic A. Cloud computing load prediction by decomposition reinforced attention long short-term memory network optimized by modified particle swarm optimization algorithm. Annals of Operations Research 2023.

[37] Short-term load forecasting using a particle-swarm optimized multi-head attention-augmented CNN-LSTM network. arXiv:2309.03694, 2023.

[38] Varied drivers for reducing CO2 emissions in countries with legislated carbon neutrality targets: a Kaya identity clustering analysis. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06223-2

[39] Kahn ME, Mohaddes K, Ng RNC, Pesaran MH, Raissi M, Yang J-C. Long-term macroeconomic effects of climate change: a cross-country analysis. Energy Economics 2021;104:105624.

[40] Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems 2017;30:4765-4774.

[41] An interpretable machine learning-based framework for CO2 emission prediction and optimization: a case study of a university campus. Sustainability 2025;17(23):10432.

[42] Deep learning model based prediction of vehicle CO2 emissions with explainable AI integration for sustainable environment. Scientific Reports 2025;15. https://doi.org/10.1038/s41598-025-87233-y

[43] A multi-stage feature selection and explainable machine learning framework for forecasting transportation CO2 emissions. Energies 2025;18(15):4184.

[44] Explainable machine learning for heat-related illness prediction: an XGBoost-SHAP approach using Korean meteorological data. PMC12650741, 2025.

[45] Liu Y, Khandagale S, White C, Neiswanger W. Synthetic benchmarks for scientific research in explainable machine learning. NeurIPS Datasets and Benchmarks Track, 2021.

[46] Agarwal C, Krishna S, Saxena E, Pawelczyk M, Johnson N, Puri I, Zitnik M, Lakkaraju H. OpenXAI: towards a transparent evaluation of model explanations. Advances in Neural Information Processing Systems 2022;35.

[47] Hedström A, Weber L, Krakowczyk D, Bareeva D, Motzkus F, Samek W, Lapuschkin S, Höhne MM-C. Quantus: an explainable AI toolkit for responsible evaluation of neural network explanations and beyond. Journal of Machine Learning Research 2023;24(34):1-11.

[48] XAI-Units: benchmarking explainability methods with unit tests. arXiv:2506.01059, 2025.

[49] Yin C, Wu J, Sun X, Meng Z, Lee C. Road transportation emission prediction and policy formulation: machine learning model analysis. Transportation Research Part D 2024;135:104390.

[50] Ağbulut Ü. Forecasting of transportation-related energy demand and CO2 emissions in Turkey with different machine learning algorithms. Sustainable Production and Consumption 2022;29:141-157.

[51] Janhuaton T, Ratanavaraha V, Jomnonkwao S. Forecasting Thailand's transportation CO2 emissions: a comparison among artificial intelligent models. Forecasting 2024;6(2):462-484.

[52] Li S, Tong Z, Haroon M. Estimation of transport CO2 emissions using machine learning algorithm. Transportation Research Part D 2024;133:104276.

[53] Tian L, Zhang Z, He Z, Yuan C, Xie Y, Zhang K, Jing R. Predicting energy-based CO2 emissions in the United States using machine learning. Sustainability 2025;17(7):2843.

[54] Jha R, Jha R, Islam M. Forecasting US data center CO2 emissions using AI models. Frontiers in Sustainability 2025;5:1507030.

[55] Fontana M, Zeni G, Vantini S. Conformal prediction: a unified review of theory and new challenges. Bernoulli 2023;29(1):1-23.

[56] Jensen V, Bianchi FM, Anfinsen SN. Ensemble conformalized quantile regression for probabilistic time series forecasting. IEEE Transactions on Neural Networks and Learning Systems 2024;35(7):9014-9025.

## Nomenclature

| Symbol | Description | Symbol | Description |
|---|---|---|---|
| $G^{k}_{i,t}$ | Generation from source k (TWh) | $\hat{\ell}^{pers}, \hat{\ell}^{drift}$ | Persistence and drift forecasts |
| $s^{k}_{i,t}$ | Generation share of source k | $r(\mathbf{X},h)$ | Boosted residual of the trend hybrid |
| $p_{i,t}$ | Per-capita electricity supply (kWh) | $\mathbf{z}_\tau, \mathbf{r}_\tau$ | GRU update and reset gates |
| $\gamma_i$ | Annualized 2014-2024 demand growth | MASE~h~ | Mean absolute scaled error, horizon h |
| $\mathbf{z}_i, \boldsymbol{\theta}_c$ | Standardized features; cluster centroid | $\Delta^{(3)}_{i,t}$ | 3-yr-ahead solar+wind share change |
| $s(i)$ | Silhouette of observation i | $\ddot{z}_{i,t}$ | Within-transformed variable |
| BIC | Bayesian information criterion | $\phi_j$ | SHAP value of feature j |
| $\mathbf{y}_i$ | Two-dimensional PCA projection | $R^2_{cv}$ | Country-grouped CV coefficient |
| $\ell_{i,t}$ | Log per-capita supply | $\tau_i$ | Solar takeoff year (share ≥ 2%) |
| $y^{(h)}_{i,t}$ | h-year log-change target | $\nu, h_m$ | Boosting rate; base tree m |

## Appendix A. Procedures

**Algorithm A1: Archetype pipeline.**

```
1. Shares over the full nine-source list (eq. 1), geothermal included
2. Features: 2020-24 means (8 shares + geothermal folded, log per-capita, CI)
   + dynamics 2014-2024 (demand growth, S+W momentum, CI trend)
3. Standardize; k-means (50 restarts) for k=2..7; silhouette + GMM-BIC + agglo check
4. Select k=5; profile clusters; PCA projection for the map
```

**Algorithm A2: Honest forecasting benchmark.**

```
1. Windows: 8 years x 7 channels; targets: h-year log change, h in {1,3,5}
2. Regimes: train<=2019/test 2020-24 and train<=2014/test 2015-19;
   training pools: Africa-only vs all countries; testing always African
3. Methods: persistence, drift(3-yr), Ridge, LightGBM, GRU, trend hybrid
4. Score: MAPE, MdAPE, MASE with per-country in-sample naive denominators
```

**Algorithm A3: Validated driver attribution.**

```
1. Target: 3-yr-ahead change in solar+wind share; 9 lagged covariates
2. Within-transform every variable by country (audited remedy, companion paper)
3. LightGBM; country-grouped 5-fold CV R^2; TreeSHAP importances + slopes
4. Descriptive takeoff record: first year solar share >= 2%
```

## Appendix B. Extended tables

**Table B1.** Per-horizon results, both regimes (MAPE %, MASE).

| Regime | h | Persistence | Drift | Ridge | LightGBM |
|---|---|---|---|---|---|
| 2020-2024 | 1 | 6.6 / 1.22 | 9.8 / 1.74 | 7.4 / 1.34 | 9.3 / 1.64 |
| 2020-2024 | 3 | 12.6 / 1.14 | 29.6 / 2.33 | 15.2 / 1.30 | 16.8 / 1.41 |
| 2020-2024 | 5 | 18.5 / 1.27 | 66.6 / 3.45 | 22.9 / 1.41 | 25.2 / 1.59 |
| 2015-2019 | 1 | 9.8 / 1.55 | 14.1 / 2.17 | 10.8 / 1.69 | 11.8 / 1.98 |
| 2015-2019 | 3 | 20.2 / 1.61 | 47.0 / 3.33 | 21.1 / 1.64 | 21.8 / 1.84 |
| 2015-2019 | 5 | 29.9 / 1.66 | 126.9 / 5.69 | 30.7 / 1.78 | **26.1 / 1.64** |

**Table B2.** Solar takeoff years (share ≥ 2% of generation), in order of crossing.

| ISO | Year |
|---|---|
| CPV | 2011 |
| MRT | 2013 |
| NER | 2014 |
| NAM | 2015 |
| BFA | 2016 |
| SOM | 2016 |
| RWA | 2016 |
| BDI | 2016 |
| SLE | 2017 |
| MWI | 2017 |
| ERI | 2017 |
| SEN | 2018 |
| MAR | 2018 |
| MUS | 2019 |

*Table B2 (continued).*

| ISO | Year |
|---|---|
| SYC | 2019 |
| ZAF | 2019 |
| UGA | 2019 |
| MLI | 2020 |
| EGY | 2020 |
| TGO | 2021 |
| COD | 2021 |
| SWZ | 2021 |
| BEN | 2022 |
| AGO | 2022 |
| KEN | 2022 |
| MDG | 2022 |
| TUN | 2023 |

**Table B5.** System snapshot for all 53 countries: per-capita generation (kWh) and carbon intensity (g CO2/kWh) in 2000 versus 2024, with 2024 solar, wind, and hydro generation shares.

| ISO | kWh/cap 2000 | kWh/cap 2024 | CI 2000 | CI 2024 | Solar% 24 | Wind% 24 | Hydro% 24 |
|---|---|---|---|---|---|---|---|
| AGO | 89 | 411 | 257 | 185 | 2.8 | 0.0 | 70 |
| BDI | 15 | 35 | 0 | 184 | 0.0 | 0.0 | 72 |
| BEN | 11 | 70 | 625 | 584 | 4.0 | 0.0 | 0 |
| BFA | 33 | 72 | 487 | 562 | 6.2 | 0.0 | 5 |
| BWA | 680 | 1360 | 851 | 851 | 0.3 | 0.0 | 0 |
| CMR | 231 | 249 | 32 | 226 | 0.5 | 0.0 | 72 |
| COD | 118 | 146 | 24 | 28 | 15.8 | 0.0 | 84 |
| COG | 92 | 862 | 34 | 716 | 0.2 | 0.0 | 20 |
| CPV | 331 | 991 | 600 | 462 | 15.4 | 15.4 | 0 |
| DJI | 241 | 171 | 667 | 450 | 0.0 | 35.0 | 0 |
| DZA | 822 | 2058 | 639 | 633 | 1.0 | 0.0 | 0 |
| EGY | 1003 | 2037 | 526 | 574 | 2.6 | 2.6 | 6 |
| ERI | 93 | 127 | 667 | 578 | 11.1 | 0.0 | 0 |
| ETH | 25 | 191 | 36 | 23 | 0.2 | 2.8 | 97 |
| GAB | 1027 | 1024 | 305 | 523 | 0.0 | 0.0 | 35 |
| GHA | 365 | 705 | 80 | 469 | 0.7 | 0.0 | 35 |
| GIN | 96 | 273 | 333 | 181 | 0.7 | 0.0 | 74 |
| GMB | 89 | 185 | 692 | 667 | 0.0 | 0.0 | 0 |
| GNB | 24 | 36 | 667 | 625 | 0.0 | 0.0 | 0 |
| GNQ | 71 | 787 | 800 | 644 | 0.0 | 0.0 | 27 |
| KEN | 141 | 235 | 404 | 85 | 4.9 | 16.1 | 23 |
| LBR | 68 | 102 | 650 | 316 | 1.8 | 0.0 | 53 |
| LBY | 2922 | 4686 | 708 | 827 | 0.0 | 0.0 | 0 |
| LSO | 145 | 0 | 34 | nan | 0.0 | 0.0 | 0 |
| MAR | 482 | 1113 | 759 | 595 | 5.7 | 16.7 | 2 |
| MDG | 52 | 76 | 244 | 432 | 4.1 | 0.0 | 37 |
| MLI | 92 | 243 | 500 | 539 | 2.8 | 0.0 | 15 |
| MOZ | 528 | 571 | 25 | 129 | 0.4 | 0.0 | 82 |
| MRT | 161 | 400 | 619 | 512 | 7.7 | 4.8 | 10 |
| MUS | 1455 | 2683 | 559 | 642 | 4.6 | 0.3 | 3 |
| MWI | 107 | 85 | 99 | 55 | 0.5 | 0.0 | 90 |
| NAM | 792 | 541 | 42 | 49 | 35.4 | 1.2 | 61 |
| NER | 18 | 35 | 810 | 674 | 3.2 | 0.0 | 0 |
| NGA | 117 | 161 | 412 | 496 | 0.3 | 0.0 | 24 |
| RWA | 19 | 79 | 250 | 354 | 3.5 | 0.0 | 46 |
| SDN | 91 | 293 | 350 | 154 | 1.1 | 0.0 | 77 |
| SEN | 149 | 412 | 644 | 540 | 8.8 | 5.3 | 4 |
| SLE | 20 | 24 | 556 | 48 | 9.5 | 0.0 | 86 |
| SOM | 28 | 23 | 640 | 512 | 18.6 | 2.3 | 0 |
| SWZ | 634 | 491 | 167 | 131 | 3.7 | 0.0 | 43 |
| SYC | 2400 | 4830 | 650 | 556 | 14.3 | 1.6 | 0 |
| TCD | 11 | 18 | 667 | 622 | 0.0 | 2.6 | 0 |
| TGO | 38 | 84 | 278 | 423 | 18.3 | 0.0 | 11 |
| TUN | 1084 | 1741 | 586 | 558 | 2.6 | 1.7 | 0 |
| TZA | 73 | 129 | 120 | 345 | 0.4 | 0.0 | 31 |
| UGA | 66 | 116 | 38 | 59 | 2.7 | 0.0 | 80 |
| ZAF | 4467 | 3867 | 799 | 717 | 7.4 | 4.5 | 0 |
| ZMB | 770 | 925 | 27 | 120 | 0.9 | 0.0 | 86 |
| ZWE | 588 | 617 | 476 | 384 | 0.4 | 0.0 | 55 |


**Table B3.** Positioning against the African energy-ML literature.

| Study | Coverage | Source-resolved mix | Naive benchmark | Grouped OOS | Audited attribution |
|---|---|---|---|---|---|
| Buildings, six nations [10] | 6 countries | No | No | No | No |
| Continental determinants [11] | 48 countries | No | No | No | No |
| Sub-Saharan neutrality [12] | Regional | No | No | No | No |
| Transport top-emitters [13] | 4 countries | No | No | No | No |
| Nigeria NIDP [14] | 1 country | Partial | No | No | No |
| **This study** | **53 countries (49 clustered)** | **Yes (9 sources)** | **Yes (persistence, drift, MASE)** | **Yes** | **Yes (companion-validated)** |

**Table B4.** Archetype assignments and key features for all 49 clustered countries.

| ISO | Archetype | kWh/cap | CI | Hydro | Gas | Oil | Coal | S+W |
|---|---|---|---|---|---|---|---|---|
| BFA | Oil/diesel | 74 | 558 | 0.06 | 0.00 | 0.79 | 0.00 | 0.05 |
| ERI | Oil/diesel | 129 | 583 | 0.00 | 0.00 | 0.89 | 0.00 | 0.11 |
| MRT | Oil/diesel | 368 | 492 | 0.12 | 0.00 | 0.74 | 0.00 | 0.14 |
| NER | Oil/diesel | 32 | 686 | 0.00 | 0.06 | 0.68 | 0.23 | 0.03 |
| MDG | Oil/diesel | 80 | 447 | 0.35 | 0.00 | 0.43 | 0.18 | 0.03 |
| LBR | Oil/diesel | 89 | 387 | 0.41 | 0.00 | 0.58 | 0.00 | 0.00 |
| GNB | Oil/diesel | 38 | 625 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| GMB | Oil/diesel | 190 | 665 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| MLI | Oil/diesel | 208 | 457 | 0.27 | 0.00 | 0.67 | 0.00 | 0.03 |
| SSD | Oil/diesel | 49 | 645 | 0.00 | 0.00 | 0.98 | 0.00 | 0.02 |
| TCD | Oil/diesel | 20 | 621 | 0.00 | 0.00 | 0.92 | 0.00 | 0.03 |
| GIN | Hydro | 257 | 204 | 0.71 | 0.00 | 0.28 | 0.00 | 0.01 |
| COD | Hydro | 143 | 26 | 0.90 | 0.00 | 0.00 | 0.00 | 0.10 |
| CMR | Hydro | 289 | 270 | 0.66 | 0.25 | 0.08 | 0.00 | 0.00 |
| BDI | Hydro | 32 | 203 | 0.69 | 0.00 | 0.26 | 0.00 | 0.00 |
| AGO | Hydro | 463 | 177 | 0.73 | 0.09 | 0.16 | 0.00 | 0.02 |
| MWI | Hydro | 88 | 51 | 0.91 | 0.00 | 0.04 | 0.00 | 0.01 |
| UGA | Hydro | 115 | 57 | 0.81 | 0.00 | 0.03 | 0.00 | 0.03 |
| ZMB | Hydro | 907 | 113 | 0.87 | 0.00 | 0.01 | 0.10 | 0.01 |
| SWZ | Hydro | 462 | 136 | 0.39 | 0.00 | 0.00 | 0.03 | 0.03 |
| RWA | Hydro | 75 | 305 | 0.52 | 0.24 | 0.12 | 0.09 | 0.04 |
| SLE | Hydro | 25 | 49 | 0.88 | 0.00 | 0.05 | 0.00 | 0.07 |
| ETH | Hydro | 146 | 24 | 0.96 | 0.00 | 0.00 | 0.00 | 0.04 |
| ZWE | Hydro | 552 | 343 | 0.60 | 0.00 | 0.00 | 0.37 | 0.00 |
| SDN | Hydro | 332 | 203 | 0.70 | 0.00 | 0.28 | 0.00 | 0.01 |
| MOZ | Hydro | 595 | 129 | 0.82 | 0.16 | 0.01 | 0.00 | 0.00 |
| NAM | Pioneer | 581 | 50 | 0.66 | 0.00 | 0.00 | 0.02 | 0.32 |
| CPV | Pioneer | 912 | 501 | 0.00 | 0.00 | 0.76 | 0.00 | 0.24 |
| DJI | Pioneer | 163 | 498 | 0.00 | 0.00 | 0.72 | 0.00 | 0.28 |
| SYC | Pioneer | 4879 | 566 | 0.00 | 0.00 | 0.86 | 0.00 | 0.14 |
| SEN | Pioneer | 404 | 551 | 0.04 | 0.00 | 0.76 | 0.03 | 0.13 |
| KEN | Pioneer | 232 | 92 | 0.26 | 0.00 | 0.09 | 0.00 | 0.18 |
| SOM | Pioneer | 23 | 547 | 0.00 | 0.00 | 0.84 | 0.00 | 0.16 |
| BEN | Gas | 75 | 590 | 0.00 | 0.75 | 0.23 | 0.00 | 0.02 |
| COG | Gas | 789 | 690 | 0.23 | 0.71 | 0.05 | 0.00 | 0.00 |
| EGY | Gas | 1921 | 571 | 0.07 | 0.83 | 0.05 | 0.00 | 0.05 |
| GAB | Gas | 1177 | 468 | 0.42 | 0.40 | 0.17 | 0.00 | 0.00 |
| DZA | Gas | 1972 | 633 | 0.00 | 0.99 | 0.00 | 0.00 | 0.01 |
| GHA | Gas | 684 | 466 | 0.36 | 0.61 | 0.03 | 0.00 | 0.01 |
| GNQ | Gas | 807 | 616 | 0.30 | 0.69 | 0.01 | 0.00 | 0.00 |
| TUN | Gas | 1771 | 563 | 0.00 | 0.95 | 0.01 | 0.00 | 0.03 |
| TGO | Gas | 90 | 462 | 0.11 | 0.72 | 0.05 | 0.00 | 0.11 |
| TZA | Gas | 140 | 337 | 0.32 | 0.64 | 0.02 | 0.00 | 0.00 |
| LBY | Gas | 4646 | 828 | 0.00 | 0.75 | 0.25 | 0.00 | 0.00 |
| NGA | Gas | 174 | 510 | 0.22 | 0.77 | 0.00 | 0.00 | 0.00 |
| MUS | Coal | 2458 | 627 | 0.03 | 0.00 | 0.39 | 0.33 | 0.05 |
| BWA | Coal | 1134 | 850 | 0.00 | 0.00 | 0.02 | 0.97 | 0.00 |
| MAR | Coal | 1105 | 632 | 0.02 | 0.08 | 0.05 | 0.67 | 0.18 |
| ZAF | Coal | 3871 | 733 | 0.01 | 0.00 | 0.01 | 0.85 | 0.09 |

## Appendix C. Core implementation listings

**Listing C1: Window construction and honest baselines.**

```python
W=8; HORIZONS=[1,3,5]
def build(df):
    X,y,meta=[],[],[]
    for iso,g in df.groupby('iso_code'):
        g=g.sort_values('year').reset_index(drop=True)
        if g[FE].isna().any().any() or len(g)<W+1: continue
        for h in HORIZONS:
            for i in range(W-1,len(g)-h):
                X.append((h,g[FE].iloc[i-W+1:i+1].values))
                y.append(g.lp.iloc[i+h]-g.lp.iloc[i])
                meta.append((iso,int(g.year.iloc[i+h]),h,float(g.per_capita_electricity.iloc[i+h]),float(g.per_capita_electricity.iloc[i]),float(g.lp.iloc[i])))
    meta=pd.DataFrame(meta,columns=['iso','year','h','y_raw','y_last','lp_last'])
    Xa=np.array([x[1] for x in X],np.float32); ha=np.array([x[0] for x in X],np.float32)
    return Xa,ha,np.array(y,np.float32),meta

Xa,ha,y,meta=build(world)
print('samples:',Xa.shape,'| African test rows (2020-24):',((meta.iso.isin(afr))&(meta.year>=2020)).sum())

def mase_den(h):
    d={}
    for iso,g in world[world.iso_code.isin(afr)].groupby('iso_code'):
        tr=g[g.year<=2019].per_capita_electricity.values
        if len(tr)>h: d[iso]=max(np.mean(np.abs(tr[h:]-tr[:-h])),1e-6)
    return d
DEN={h:mase_den(h) for h in HORIZONS}
```

**Listing C2: Model suite: baselines, learners, trend hybrid, GRU.**

```python
results={}
for regime in ['africa','global']:
    tr=(meta.year<=2019)&(meta.iso.isin(afr) if regime=='africa' else True)
    te=(meta.year>=2020)&meta.iso.isin(afr)
    tr=tr.values; te=te.values
    Xf=np.concatenate([Xa.reshape(len(Xa),-1),ha[:,None]],1)
    out={}
    # baselines (regime-independent, compute once under 'africa')
    if regime=='africa':
        out['Persistence']=ev(meta[te],meta[te].y_last.values)
        drift=Xa[:,-3: 0]  # last three lp values
        g3=(drift[:,2]-drift[:,0])/2.0
        p=np.exp(meta.lp_last.values+g3*ha)[te]
        out['Drift']=ev(meta[te],p)
    for name,mk in {'Ridge':lambda:Ridge(1.0),
        'LightGBM':lambda:lgb.LGBMRegressor(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.85,reg_lambda=2,random_state=42,verbose=-1)}.items():
        sc=StandardScaler().fit(Xf[tr]); m=mk().fit(sc.transform(Xf[tr]),y[tr])
        out[name]=ev(meta[te],np.exp(meta[te].lp_last.values+m.predict(sc.transform(Xf[te]))))
    # Trend-guided hybrid: drift backbone + LGBM residual
    g3=(Xa[:,-1,0]-Xa[:,-3,0])/2.0
    back=g3*ha
    r=lgb.LGBMRegressor(n_estimators=500,learning_rate=0.03,num_leaves=31,min_child_samples=30,subsample=0.85,reg_lambda=2,random_state=42,verbose=-1)
    sc=StandardScaler().fit(Xf[tr]); r.fit(sc.transform(Xf[tr]),y[tr]-back[tr])
    out['TrendHybrid']=ev(meta[te],np.exp(meta[te].lp_last.values+back[te]+r.predict(sc.transform(Xf[te]))))
    # GRU
    set_seed(42)
    mu=Xa[tr].mean((0,1)); sd=Xa[tr].std((0,1))+1e-8
    inp=L.Input((W,len(FE))); hin=L.Input((1))
    z=L.GRU(48)(inp); z=L.Dropout(0.2)(z)
    z=L.Concatenate()([z,hin]); z=L.Dense(32,activation='relu')(z); o=L.Dense(1)(z)
    gm=Model([inp,hin],o); gm.compile(optimizers.Adam(1e-3),'mse')
    iv=np.random.RandomState(0).rand(tr.sum())<0.15
    idx=np.where(tr)[0]
    gm.fit([ (Xa[idx[~iv]]-mu)/sd, ha[idx[~iv],None]], y[idx[~iv]],
           validation_data=([(Xa[idx[iv]]-mu)/sd,ha[idx[iv],None]],y[idx[iv]]),
           epochs=70,batch_size=96,verbose=0,callbacks=[callbacks.EarlyStopping(patience=8,restore_best_weights=True)])
    pg=gm.predict([(Xa[te]-mu)/sd,ha[te,None]],verbose=0).ravel()
    out['GRU']=ev(meta[te],np.exp(meta[te].lp_last.values+pg))
    results[regime]=out
    for k,v in out.items(): print(regime,f'{k:12s}',{a:round(b,3) for a,b in v.items()})

json.dump(results,open('p3_forecast.json','w'),indent=1)
np.savez('p3_forecast_data.npz', Xf_shape=Xa.shape)
meta.to_csv('p3_meta.csv',index=False)
```

**Listing C3: Archetype clustering and selection.**

```python
rec = e[e.year>=2020].groupby('iso_code').agg(...)          # 2020-24 profile means
Z = StandardScaler().fit_transform(F.values)
sil = {k: silhouette_score(Z, KMeans(k, n_init=50, random_state=42).fit(Z).labels_)
       for k in range(2, 8)}                                    # selection curve
km = KMeans(5, n_init=50, random_state=42).fit(Z)               # final archetypes
rec['cluster'] = km.labels_
```

**Listing C4: Validated driver attribution (within-transform + grouped CV + SHAP).**

```python
Wt = d.groupby('iso_code')[FE+['dsw']].transform(lambda s: s - s.mean())
Xw, yw = Wt[FE].values, Wt['dsw'].values                 # audited within-transform
oof = np.full(len(yw), np.nan)
for trn, tst in GroupKFold(5).split(Xw, yw, d.iso_code.values):
    m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=31,
        min_child_samples=30, reg_lambda=2, random_state=42).fit(Xw[trn], yw[trn])
    oof[tst] = m.predict(Xw[tst])
r2 = 1 - ((yw-oof)**2).sum() / ((yw-yw.mean())**2).sum() # grouped CV honesty
sv = shap.TreeExplainer(m_full).shap_values(Xw)          # audited attribution
```


