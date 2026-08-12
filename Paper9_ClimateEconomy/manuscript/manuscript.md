# Theory-guided machine learning for the temperature–growth damage surface: a specification audit and ground-truth-validated attribution across 133 countries

**Samiuel C. Atuahene**^1,2,\*, **Hilda Amarfio**^3, **Ekow Yaleh Quayson**^4, **Adwoa Kwegyiriba**^5, **Francis Boateng Agyenim**^1

^1 Emerging Engineering Technologies Division, CSIR Institute of Industrial Research, Accra, Ghana
^2 Research and Development Department, Premium Intelligence Networks and Systems Co. Ltd., Accra, Ghana
^3 *[affiliation to be confirmed by author]*
^4 *[affiliation to be confirmed by author]*
^5 Takoradi Technical University, Takoradi, Ghana *[to be confirmed]*

\* Corresponding author. Email: *[insert institutional email]*
ORCID: SCA *[insert]*; HA *[insert]*; EYQ *[insert]*; AK *[insert]*; FBA *[insert]*

---

## Abstract

We show that the identification of the temperature–growth damage function in country panels turns on a design choice that is usually reported selectively, and that the leading alternative explanation — mismeasured exposure — does not survive a complete test. Estimates of climate damage carry enormous policy weight, yet headline figures have repeatedly proved fragile to choices that are rarely disclosed in full. We therefore ask what such a panel can and cannot identify, and build a workflow in which every claim is accompanied by the evidence that would falsify it. Using 133 countries over 1962–2022 (7,782 country-years), we combine an econometric anchor with a theory-guided hybrid learner whose quadratic backbone encodes the interaction-moderated response and whose gradient-boosted branch is free to depart from it.

Three results follow. First, a complete specification map crossing two exposure measures with three trend structures shows that country-specific trend controls, not exposure weighting, decide whether the concave relationship is detectable: the coefficient on T² is indistinguishable from zero without trends (p = 0.74–0.89) and significant with them (p = 0.011–0.019), almost identically under area-averaged and city-centred exposure. Exposure weighting instead reorders damage *incidence*, shifting individual countries by up to 69 rank places. Second, the hybrid marginal-effect curve is negative above roughly 11 °C and reaches −2.1 pp per °C at 30 °C, but a 500-replicate country-block bootstrap places the growth-optimal climate anywhere in [1.7, 18.3] °C. What is stable is the sign in the hottest economies: 99.6% of replicates are negative at 27 °C and every replicate is negative at 29 °C and above. Third, on a synthetic panel with a fully specified generative process, pooled SHAP ranks pure-geography placebos above the true temperature driver in 100% of replications; within-transformation eliminates this in 0%.

No model explains meaningful out-of-sample variance in residual growth. We therefore report identification without prediction, and treat the estimates as an ordering of exposure rather than a forecast of levels.

**Keywords:** climate econometrics; damage function; theory-guided machine learning; explainable AI; specification uncertainty; panel data; Africa

---

> **AUTHOR ACTION REQUIRED — REMOVE THIS BOX BEFORE SUBMISSION**
>
> 1. ~~Verify the status of Kotz, Levermann & Wenz (2024)~~ **RESOLVED.** Confirmed directly against Nature's own Retraction Note (DOI 10.1038/s41586-025-09726-0, published 3 December 2025), PubMed, and Retraction Watch: the paper was formally retracted, not merely challenged. The text and references below now state this and cite the actual retraction notice and the specific Matters Arising commentary on spatial correlation (Schötz, *Nature* 2025;644:E27–E30).
> 2. **Verify every reference against its DOI.** The reference list has been rebuilt around canonical works, but no citation here has been machine-verified.
> 3. **Confirm the author list, affiliations, ORCIDs and corresponding email.** The previous draft existed in four-author and five-author versions.
> 4. **Data and code are now linked**, not a placeholder: https://github.com/samfozzy/kg-damage-surface-reproducibility. Still open: this is a GitHub link, not yet a DOI-bearing deposit (Zenodo/OSF) — stronger for a permanent citation, since a GitHub repo can be renamed or moved in a way a DOI can't. Zenodo has a one-click GitHub-archiving integration that works directly against the link above.

---

## Nomenclature

| Symbol | Meaning |
|---|---|
| $g_{i,t}$ | GDP per-capita growth of country $i$ in year $t$ (percentage points) |
| $T_{i,t}$ | Annual mean temperature of country $i$ in year $t$ (°C) |
| $\bar{T}_i$ | Baseline climate of country $i$, 1951–1980 mean (°C) |
| $\Delta T_{i,t}$ | Temperature anomaly relative to the 1951–1980 baseline (°C) |
| $\tilde{T}_{i,t}$ | Within-country temperature deviation after partialling out fixed effects and trends |
| $\tilde{g}_{i,t}$ | Residual growth after partialling out fixed effects and trends |
| $\beta_1,\beta_2$ | Linear and quadratic coefficients on temperature |
| $T^\ast$ | Growth-optimal baseline climate, where the marginal effect crosses zero (°C) |
| $\mu_i,\pi_t,\gamma_i t$ | Country effect, year effect, country-specific linear trend |
| $m(\bar{T})$ | Marginal effect of a +1 °C shock at baseline climate $\bar{T}$ (pp per °C) |
| $D_i(2)$ | Curve-integrated growth impact of +2 °C warming for country $i$ (pp per year) |
| $B$ | Country-block bootstrap replicates ($B = 500$) |
| $\phi_j$ | SHAP attribution to feature $j$ |
| $\rho$ | Spearman correlation between attribution and known ground truth |

---

## 1. Introduction

Few empirical objects carry more policy weight than the temperature–growth damage function. It sets the social cost of carbon [25], it underwrites integrated assessment models, and it determines how the burden of warming is understood to fall across countries. It is also unusually fragile. The influential finding of a concave relationship between annual temperature and GDP per-capita growth [1] has been shown to depend on choices — the trend structure, the lag specification, the functional form — that are individually defensible and collectively decisive [2, 3]. More recently, a widely reported projection of large committed global damages was retracted by the journal in December 2025, after published Matters Arising commentaries identified a data anomaly in one country's underlying economic series and an underestimate of statistical uncertainty from unaccounted-for spatial correlation [4, 5]. The authors agreed the required corrections were too substantial for an ordinary correction notice. Whatever one makes of the underlying economics, the episode has made an old point urgent: in this literature, the headline number is often less informative than the set of specifications under which it survives.

Machine learning is frequently offered as the remedy. Flexible learners relax functional-form assumptions, and post-hoc attribution methods promise to explain what the learner found. Both promises are conditional in ways that matter here. Flexibility without theoretical structure invites extrapolation into regions of the covariate space where no data exist. Attribution without validation invites confident explanation of a model that has learned country identity rather than climate response — a hazard that is acute in panels where a handful of static geographic variables uniquely fingerprint each unit.

This paper takes the opposite starting point. Rather than asking how much predictive accuracy a flexible learner can add, we ask what a country-level growth panel can identify at all, and we build a workflow in which every claim is reported alongside the evidence that would falsify it.

We make three contributions.

**A specification audit that reverses a plausible hypothesis.** It is natural to suspect that area-averaged temperature, by weighting uninhabited territory equally with population centres, attenuates the estimated response — and that correcting exposure would sharpen identification. We test this directly by crossing two exposure measures with three trend structures and reporting all six cells, rather than a preferred cell with robustness checks appended. The hypothesis fails. Country-specific trend controls determine whether the concave relationship is detectable; the exposure measure barely moves the coefficient. What exposure weighting does move is *incidence*: which countries are ranked as most damaged, by up to 69 places. We report the negative result and the positive one together, because the negative result is what a reader needs in order to know which of two commonly conflated design choices actually binds.

**An honesty layer that separates what is identified from what is merely estimated.** We report a 500-replicate country-block bootstrap, grouped out-of-sample performance, and explicit support diagnostics for every region of the damage surface. The result is uncomfortable and, we argue, correct: the growth-optimal climate is not identified by this panel, while the sign of the response in the hottest economies is — negative in 99.6% of replicates at 27 °C and in all 500 at 29 °C and above.

**A ground-truth attribution audit on a self-specified generative process.** We simulate a panel in which the true causal structure is written down by construction rather than described in documentation, and we test whether SHAP recovers it. Pooled attribution promotes pure-geography placebos above the true temperature driver in every replication. Within-transformation removes this failure entirely — at a cost, which we also quantify, of making genuinely causal time-invariant drivers unattributable.

### 1.1 What is new here

For readers and referees, the five specific respects in which this paper departs from existing practice, each stated at the strength the evidence supports:

1. **The decisive specification cell is identified and reported.** Crossing two exposure measures with three trend structures and reporting all six cells shows that the concave relationship is invisible without country-specific trends (p = 0.74–0.89) and significant with them (p = 0.011–0.019), *regardless of exposure measure*. The cell most easily omitted — area-averaged exposure with trend controls — is the one that settles the interpretation. We know of no study that reports this crossing complete.

2. **A plausibility screen for constructed climate variables, which caught a live error.** Regressing national climatology on a quadratic in absolute latitude and flagging four-sigma residuals is cheap, general, and immediately useful: it identified that a widely used compilation's series for Denmark aggregates the Kingdom of Denmark including Greenland, giving a 1951–1980 national mean of −17.9 °C. Excluding it moves the estimated optimum from 11.85 °C to 13.31 °C and the significance of the concavity from p = 0.023 to p = 0.013 — a single mis-specified country materially altering a headline parameter. We recommend the screen as routine practice.

3. **Identification and prediction are separated and both reported, including when the second is negative.** Under country-grouped cross-validation, five of six models score below the sample mean on residual growth. Papers claiming that machine learning "recovers the damage function" rarely report this quantity. We report it as a headline result rather than an appendix embarrassment, because it is what distinguishes an identified parameter from a predictive claim.

4. **A SHAP faithfulness audit against a generative process we specify ourselves, with the cost of the remedy measured.** In 100% of 20 replications, pure-geography placebos that enter no equation outrank the true temperature driver in the pooled panel; in 0% after within-transformation. Crucially, the pooled model has the *better* grouped-CV fit (R² = 0.739 against 0.028). Predictive performance is not evidence of attributional validity and here is evidence against it. We also quantify what within-transformation costs: genuinely causal time-invariant drivers become unattributable.

5. **Identification and incidence are shown to be sensitive to different things.** Exposure weighting barely moves the damage curve but moves individual countries by up to 69 rank places out of 131. Damage rankings from national panels are therefore fragile to a choice that is usually made silently and never reported — a distinction, as far as we are aware, not previously drawn in this literature.

Points 2, 3 and 4 are portable: they apply to any panel study combining flexible learners with post-hoc attribution, irrespective of the climate application.

Section 2 situates the work. Section 3 describes data and methods. Section 4 reports results. Section 5 discusses interpretation and limitations, and Section 6 concludes with a checklist that we believe should accompany damage estimates of this kind.

---

## 2. Related work

### 2.1 The temperature–growth literature and its specification sensitivity

The modern literature dates from panel studies establishing that temperature affects economic output and, in poorer countries, output *growth* rather than only its level [6, 7]. The concave global specification of [1] made the relationship canonical: growth rises with temperature up to an optimum near 13 °C and falls thereafter, implying that the burden of warming falls overwhelmingly on already-hot, mostly poor economies.

The subsequent replication literature has been unusually direct. [2] show that the growth-effects result is not robust across the reasonable specification space, and that levels and growth specifications cannot be distinguished by the data. [3] document how model-selection choices propagate into damage estimates that differ by an order of magnitude. The methodological exchange surrounding recent large-damage projections [4, 5] concerns the same underlying issue in a different guise: whether reported uncertainty intervals reflect the dependence structure actually present in the data.

Our reading of this literature is that the marginal return to another point estimate is low and the marginal return to a well-specified map of where the estimate does and does not survive is high. Section 4.1 supplies such a map.

### 2.2 Exposure measurement

Country-level temperature series are usually area-averaged, which weights uninhabited interior and high-altitude terrain equally with the places where output is produced. Population weighting is standard practice in the sub-national impacts literature [8], but it is less common at the national level, where data availability rather than principle often decides the measure.

The natural conjecture is that this mismeasurement attenuates estimates toward zero. We test the conjecture rather than assuming it. We also stress a limitation that applies to any correction built from major-city station data: because such series are drawn from gridded reconstructions, they inherit gridcell smoothing and can be poor representations of the cities they name, particularly in mountainous terrain. Section 4.1 reports an independent plausibility screen showing that our correction does not improve the climatology on that criterion, which is a reason to present both exposure measures throughout rather than to select one.

### 2.3 Machine learning and attribution in economics

Flexible learners are now routine in applied economics [9, 10], and post-hoc attribution — SHAP in particular [11, 12] — is the standard interpretive layer for tree ensembles [13, 14]. The known pathologies are well documented: attribution is a statement about the fitted model, not about the world [15]; partial-dependence-style summaries extrapolate silently outside the support of the data [16]; and correlated features distribute credit in ways that do not correspond to any causal quantity [17].

What is comparatively rare is validation of attribution against a known answer. Where synthetic benchmarks are used, the generative process is often supplied as documentation rather than specified by the analyst, which leaves the "ground truth" itself unverified. Section 3.6 therefore writes the generative process down in full, and Section 4.5 reports the audit across independent draws from it.

### 2.4 Theory-guided learning

Embedding domain structure into a learner rather than relying on the learner to rediscover it improves sample efficiency and, more importantly here, keeps the fitted object interpretable in the units of the theory [18]. Our hybrid follows this logic: a quadratic backbone in the within-country temperature deviation, interacted with baseline climate, carries the Burke-type response; a gradient-boosted branch is free to depart from it wherever the data demand.

---

## 3. Data and methods

### 3.1 Data

**Temperature.** Annual national temperature anomalies for 1961–2022 come from the FAOSTAT Temperature Change domain, which is derived from the GISTEMP reconstruction and reports anomalies relative to a 1951–1980 baseline. **Baseline climatology.** Absolute 1951–1980 country means come from the Berkeley Earth land-temperature compilation [19]; absolute temperature levels are formed as Tᵢ,ₜ = T̄ᵢ + ΔTᵢ,ₜ. **Economic data.** GDP per capita in constant international dollars comes from Our World in Data, harmonising World Bank and Maddison Project series; growth is the annual log difference in percentage points. **Geography.** Capital-city latitude supplies $|\text{lat}|$.

The panel covers 1962–2022. Regressions that require no lagged term use 8,852 country-years across 134 countries; the machine-learning sample, which requires one lag and capital-city latitude, uses 7,782 country-years across **133** countries, Côte d'Ivoire dropping for want of latitude data. We report 133 as the headline figure because it is the sample on which every result after Table 1 is estimated. Figure 1 summarises the panel.

**[Figure 1 here]**

### 3.2 Exposure measures and the climatology screen

We construct two exposure measures. The **area-averaged** baseline $\bar{T}^{\text{area}}_i$ is the Berkeley country mean. The **city-centred** baseline $\bar{T}^{\text{city}}_i$ replaces it, where available, with the unweighted mean of the 1951–1980 climatologies of that country's major cities in the Berkeley major-city compilation. The compilation covers 100 cities in 49 countries, of which **42** intersect our estimation panel; the remaining 91 countries retain area baselines. We label this measure *city-centred* rather than *population-weighted*, because equal weights across a small number of listed cities is not a population weighting and should not be described as one.

Before estimation we apply a plausibility screen. Country annual-mean temperature is, to first order, a smooth function of absolute latitude. We regress the 1951–1980 climatology on a quadratic in $|\text{lat}|$ and flag countries whose residual exceeds four standard deviations. Exactly one country is flagged: **Denmark**, at $z = -5.5$, with a reported 1951–1980 mean of **−17.9 °C** against a Danish national mean near +8 °C. The Berkeley country series for Denmark aggregates the Kingdom of Denmark including Greenland and is unusable as a national climatology. Denmark is excluded and the exclusion is documented; all other flagged residuals have physical explanations (continentality in Mongolia and China, maritime moderation in Iceland). Figure 3(b) reports the screen.

### 3.3 Identification

The estimating equation is

$$g_{i,t} = \beta_1 T_{i,t} + \beta_2 T_{i,t}^2 + \mu_i + \pi_t + \gamma_i t + \varepsilon_{i,t} \tag{1}$$

Country effects $\mu_i$ absorb time-invariant determinants of growth including institutions, geography and initial income. Year effects $\pi_t$ absorb global shocks. Country-specific linear trends $\gamma_i t$ absorb divergent long-run growth paths that would otherwise be correlated with slow warming. Standard errors are clustered by country throughout, which is the appropriate level given that the treatment varies at the country-year level and the errors are serially correlated within countries [21].

Identification therefore rests on **within-country deviations of temperature from a country's own trend**, not on cross-country temperature differences. This is the central restriction of the design and it is what makes the exercise credible; it is also what limits it, since the estimand is the response to weather variation rather than to sustained climate change.

The implied growth-optimal climate is

$$T^\ast = -\frac{\beta_1}{2\beta_2} \tag{2}$$

which is interpretable only where $\beta_2 < 0$ and significantly so. We report $T^\ast$ only under that condition and mark other cells as not significant.

### 3.4 The specification map

Rather than presenting one preferred specification with robustness checks appended, we estimate the complete crossing of

- exposure ∈ {area-averaged, city-centred}, and
- trends ∈ {none, country-linear, country-quadratic},

six cells in total, each on the identical sample, and report all of them with equal prominence. This design isolates the marginal contribution of each choice. Reporting a subset of this grid can be badly misleading: in our case the cell most easily omitted — area-averaged exposure *with* trend controls — is the one that determines the interpretation.

**[Figure 2 here]**

### 3.5 The theory-guided hybrid

We first residualize by Frisch–Waugh–Lovell, regressing growth and temperature separately on the full fixed-effect and trend structure:

$$\tilde{g}_{i,t} = g_{i,t} - \widehat{g}_{i,t}^{\,FE}, \qquad \tilde{T}_{i,t} = T_{i,t} - \widehat{T}_{i,t}^{\,FE} \tag{3}$$

so that the learner operates on exactly the variation the econometric model uses. In the final sample $\text{sd}(\tilde{g}) = 5.88$ pp and $\text{sd}(\tilde{T}) = 0.354$ °C. The narrowness of the temperature deviation relative to the growth residual is the fundamental constraint on this exercise and is why predictive gains are, and should be expected to be, negligible.

The hybrid is

$$\hat{\tilde{g}} = \underbrace{\alpha_0 + \alpha_1\tilde{T} + \alpha_2\tilde{T}^2 + \alpha_3\,\tilde{T}\bar{T}}_{\text{theory backbone}} \;+\; \underbrace{f_{\text{GBM}}(\tilde{T},\tilde{T}_{-1},\bar{T},|\text{lat}|,\ln y_{-1})}_{\text{residual branch}} \tag{4}$$

The backbone is fitted by least squares; the boosted branch is fitted to the backbone's residual. The interaction $\tilde{T}\bar{T}$ is the theoretical content: it encodes the hypothesis that the marginal effect of a temperature shock depends on how hot the country already is.

### 3.6 The marginal-effect curve, support, and damages

The object of interest is the marginal effect of a +1 °C shock as a function of baseline climate,

$$m(\bar{T}) = \frac{1}{2h}\,\mathbb{E}\big[\hat{f}(\tilde{T}+h,\bar{T},\cdot) - \hat{f}(\tilde{T}-h,\bar{T},\cdot)\big], \quad h = 0.5 \tag{5}$$

evaluated on a 31-point grid at 1 °C spacing over 0–30 °C. We report this in two forms. The **partial-dependence** form overwrites $\bar{T}$ on a common evaluation sample, which is comparable across grid points but extrapolates where no country has that baseline climate. The **locally supported** form averages only over observations whose own baseline lies within 2 °C of the grid point, and is returned as missing where fewer than 100 observations qualify. Both are plotted, together with the support histogram, so that extrapolation is visible rather than silent.

The zero crossing $T^\ast$ is obtained by linear interpolation between adjacent grid points, not by grid-cell assignment.

The curve-integrated impact of a +2 °C warming for country $i$ is

$$D_i(2) = \int_{T_i^{\text{now}}}^{T_i^{\text{now}}+2} m(u)\,du \tag{6}$$

where $T_i^{\text{now}} = \bar{T}_i + \overline{\Delta T}_{i,2013\text{–}2022}$. Integration along the estimated curve, rather than a direct +2 °C counterfactual shift of the within-country deviation, is essential: $\text{sd}(\tilde{T}) = 0.354$ °C, so a +2 °C shift of that variable would be a five-standard-deviation extrapolation with no support. We compute $D_i(2)$ under both exposure measures in order to quantify how much the exposure choice moves incidence.

Uncertainty comes from a **country-block bootstrap** with $B = 500$ replicates, resampling whole countries with replacement, refitting the hybrid, and recomputing the curve. Pointwise 5th and 95th percentiles give the band; the distribution of interpolated crossings gives the interval for $T^\ast$. We report how many replicates yield a crossing at all rather than silently discarding those that do not.

### 3.7 Out-of-sample evaluation

We compare ridge regression, a random forest [22], two gradient-boosted ensembles [13, 14], a multilayer perceptron and the hybrid. Models are compared under **country-grouped** 5-fold cross-validation, so that no country appears in both training and test folds. We report $R^2$ on residual growth and the incremental $\Delta R^2$ from the climate features. The ablation withholds the climate features from *every* model including the hybrid, whose backbone reduces to the largest representable subset of equation (4) when its theory inputs are removed. (An earlier version of this analysis inadvertently exempted the hybrid from the ablation, which forced its $\Delta R^2$ to zero by construction; the corrected implementation is in the released code.)

### 3.8 The ground-truth attribution audit

We simulate a panel of 150 countries over 40 years in which the generative process is specified in full:

$$
\begin{aligned}
v_i &\sim N(0,1) && \text{latent, time-invariant vulnerability}\\
\bar{T}_i &= 27 - 0.30|\text{lat}_i| + N(0,1.5) && \text{baseline climate}\\
\tilde{T}_{i,t} &\sim N(0,0.40) && \text{weather deviation}\\
C_i &= 0.9\,v_i + N(0,0.4) && \text{coastal risk (true, static)}\\
D_{i,t} &= 0.7\,v_i + 0.5\,\tilde{T}_{i,t} + N(0,0.6) && \text{drought (true, time-varying)}\\
H_{i,t},W_{i,t} &= \text{lin}(\tilde{T}_{i,t}) + \text{noise} && \text{partial drivers}\\
R_{i,t} &\sim \text{AR}(1),\ \rho=0.8 && \text{placebo (time-varying)}\\
Y_{i,t} &= \theta_1 \tilde{T}_{i,t}(\bar{T}_i - 13) + \theta_2 v_i + \theta_3 D_{i,t} + N(0,\sigma)
\end{aligned}
\tag{7}
$$

with θ₁ = −0.030, θ₂ = 2.00, θ₃ = 0.45 and σ = 0.80. Longitude and land area are supplied to the learner as **pure placebos**: they enter no equation. The latent factor $v_i$ is *not* supplied, so the only route to it is through country identity — which longitude and area, being unique per country, provide. $\theta_2$ is set large relative to $\theta_1$ so that latent country heterogeneity dominates the weather signal by roughly the ratio observed in the real panel; this is the regime in which identity leakage is a live hazard.

Two design points distinguish this from a trivial demonstration. First, the placebo set includes a *time-varying* member ($R_{i,t}$), so within-transformation is not mechanically advantaged. Second, the true-driver set includes a *static* member ($C_i$), so the cost of within-transformation is measured rather than hidden.

We fit an identical gradient-boosted model to the pooled and within-transformed panels, compute mean $|\phi_j|$, and score attribution against the known truth using: the rank of the temperature driver; the share of replications in which a placebo outranks it; the Spearman correlation with the true driver classification; and the driver-versus-placebo AUC. The audit is replicated over 20 independent draws.

---

## 4. Results

### 4.1 Trend controls, not exposure weighting, decide identification

Table 1 and Figure 4 report the complete specification map.

**Table 1.** Specification map. Coefficient on $T^2$ with country-clustered standard errors; $n = 8{,}852$ country-years, 134 countries, 1962–2022. $T^\ast$ reported only where $\beta_2 < 0$ at $p < 0.05$.

| Exposure | Country trends | $\beta_2$ | SE | $p$ | $T^\ast$ (°C) |
|---|---|---|---|---|---|
| Area-averaged | none | −0.0031 | 0.0092 | 0.738 | not significant |
| Area-averaged | linear | −0.0367 | 0.0144 | 0.011 | 12.99 |
| Area-averaged | quadratic | −0.0304 | 0.0126 | 0.016 | 12.99 |
| City-centred | none | −0.0014 | 0.0099 | 0.891 | not significant |
| City-centred | linear | −0.0389 | 0.0156 | 0.013 | 13.31 |
| City-centred | quadratic | −0.0317 | 0.0136 | 0.019 | 13.27 |

The pattern is unambiguous and it is not the one we expected. Moving from no trends to country-linear trends changes $\beta_2$ by an order of magnitude and moves $p$ from 0.74 to 0.011. Moving from area-averaged to city-centred exposure, holding trends fixed, changes $\beta_2$ by 6% and $T^\ast$ by 0.3 °C. **The identification of the concave relationship in this panel is a property of the trend structure, not of the exposure measure.**

We stress that this reverses a plausible and widely voiced conjecture, including the one with which we began. The attenuation hypothesis — that area averaging weights uninhabited terrain and thereby biases the response toward zero — is not supported here. Without trend controls, area-averaged and city-centred exposure are *equally* uninformative ($p = 0.74$ and $p = 0.89$). With trend controls, they are *equally* informative. Reporting only the area/no-trend and city/trend cells, as would be natural if one were seeking to demonstrate the value of an exposure correction, produces a contrast that is real but entirely attributable to the trend controls.

Two further diagnostics support presenting both exposure measures rather than selecting one. First, the correction reaches only 42 of 133 panel countries. Second, on the independent latitude screen of Section 3.2, the correction makes the climatology *worse*: the residual standard deviation rises from 3.12 °C under area averaging to 3.39 °C under city-centring. Inspection identifies the mechanism — Berkeley major-city series are read from gridded reconstructions, so Santiago appears at 5.85 °C and Bogotá at 20.24 °C, values that reflect the surrounding gridcell rather than the city. Figure 3 reports both the exposure gaps and the screen.

**[Figure 3 here]** **[Figure 4 here]**

The gaps themselves are large and bidirectional: Canada +10.5 °C, China +5.3 °C and Pakistan +4.2 °C on the one hand; Kenya −8.0 °C, Australia −6.5 °C and Iran −5.1 °C on the other. The direction is set by topography as much as by latitude, and any narrative in which the correction uniformly warms large high-latitude economies is incomplete.

Figure 5 shows the underlying within-country evidence non-parametrically. Binned residual growth against binned within-country temperature deviation, split by baseline-climate tercile, slopes downward in the hot tercile and is flat to mildly positive in the cold tercile, which is the qualitative content of the quadratic before any functional form is imposed.

**[Figure 5 here]**

Our preferred specification for what follows is city-centred exposure with country-linear trends on the lagged sample ($n = 7{,}782$): β₁ = 0.743 (SE 0.330), β₂ = −0.0336 (SE 0.0119), p = 0.005, implying T* = 11.0 °C. Under area-averaged exposure the same sample gives T* = 10.6 °C.

### 4.2 The damage surface, and what the bootstrap does and does not identify

Figure 6 presents the estimated marginal-effect curve with its 500-replicate country-block bootstrap band and the support histogram beneath it.

**[Figure 6 here]**

The hybrid curve is positive at low baseline climate (+0.67 pp per °C at 0 °C, +0.40 at 5 °C), crosses zero at **11.2 °C** — close to the econometric anchor's 11.0 °C — and becomes increasingly negative thereafter: −0.25 pp per °C at 15 °C, −0.49 at 20 °C, −1.58 at 25 °C and −2.07 at 30 °C. At 28 °C the 90% band is [−3.31, −0.61].

The curve is **not monotonic**. It steps upward at three grid points — 18, 22 and 28 °C — and the unguided LightGBM curve does so at twelve. These are not features of the climate–growth relationship, and it would be wrong to attribute them simply to thin data: the 22 and 28 °C points sit in the densest part of the sample, with 1,467 and 2,242 observations within 2 °C. They are artefacts of the partial-dependence construction. Overwriting baseline climate on a common evaluation sample places observations in feature combinations the ensemble never saw, and the boosted branch's piecewise-constant structure then produces steps.

Two diagnostics confirm this. The locally supported curve, which respects each observation's own baseline climate, is markedly smoother — mean absolute second difference 0.081 against 0.158 for the partial-dependence form — and shows no departure at all at 22 or 28 °C. And the theory backbone plainly disciplines the fit: three departures for the hybrid against twelve for the unguided learner on identical data. Genuine sparse support is a separate and smaller problem, confined to the tails: fewer than 400 observations lie within 2 °C of any grid point below 8 °C or at 30 °C, which is where the bootstrap band is correspondingly widest.

We report all of this rather than smoothing it away, because a step of this kind is exactly what a flexible learner will generate and an unwary analyst will interpret as an adaptation threshold.

The bootstrap is where honesty costs the most. Of 500 replicates, **471 (94%)** produce a downward zero crossing; the remaining 29 do not cross within the 0–30 °C grid and are reported rather than discarded. Among those that cross, the distribution of $T^\ast$ has a median of 11.0 °C — encouragingly close to the point estimate — but a 90% interval of **[1.7, 18.3] °C**. That interval spans most of the inhabited temperature range. **The growth-optimal climate is not identified by this panel.** Any paper reporting $T^\ast$ from a specification of this kind without an interval of comparable width is, in our view, reporting a number it cannot support.

What *is* identified is the sign in the hottest economies. Figure 7(b) plots, for each grid point, the share of bootstrap replicates in which the marginal effect is negative. That share rises through the mid-range — 0.84 at 15 °C, 0.99 at 20 °C — dips to **0.88 at 23 °C**, recovers to 0.97 at 25 °C and 0.996 at 27 °C, and reaches **1.00 at 29 °C and above**.

Two things follow. The sign of the response in the hottest economies is as close to unanimous as a bootstrap can deliver: no replicate in 500 disagrees that a further degree of warming reduces growth above 29 °C. And the dip at 22–24 °C falls in the same region that produces the steps in the point estimate, so the instability of the partial-dependence construction is visible in the uncertainty as well as in the curve. The two diagnostics agree about where the estimate is weak, which is the behaviour one wants from an honesty layer. This is a much weaker claim than a damage function, and it is the claim the data support.

**[Figure 7 here]**

### 4.3 Identification without prediction

Table 2 and Figure 8 report country-grouped cross-validated performance.

**Table 2.** Country-grouped 5-fold cross-validated $R^2$ on residual growth, and the increment from the climate features.

| Model | $R^2$ | $\Delta R^2$ from climate features |
|---|---|---|
| Ridge | +0.0004 | −0.0001 |
| Random forest | −0.0036 | +0.0078 |
| XGBoost | −0.0372 | −0.0007 |
| LightGBM | −0.0326 | +0.0041 |
| MLP | −0.0963 | −0.0899 |
| **Burke-guided hybrid** | −0.0250 | **+0.0110** |
| Ensemble | −0.0155 | — |

Read plainly: **no model explains meaningful out-of-sample variance in residual growth, and five of the six individual models explain less than the sample mean does.** Residual growth after removing country effects, year effects and country trends is very close to noise, with a standard deviation of 5.88 pp against a temperature deviation whose standard deviation is 0.354 °C. Nothing about this is surprising and nothing about it invalidates the econometric result; it simply means that identification and prediction are different objectives, and that this design delivers the first and not the second.

The theory-guided hybrid earns the largest incremental $\Delta R^2$ from the climate features (+1.10 percentage points of $R^2$), ahead of the random forest (+0.78) and LightGBM (+0.41). This is the sense in which the theory backbone helps: not by predicting growth, which nothing does, but by extracting more of whatever climate signal is present than an unguided learner of the same family. The multilayer perceptron's large negative increment reflects instability rather than information.

**[Figure 8 here]**

We regard this table as the single most important robustness statement in the paper. A reader who is told only that a machine-learning model "recovers the damage function" should ask what that model's out-of-sample $R^2$ is. Here it is negative.

### 4.4 Incidence: who is exposed, and how much the exposure measure matters

Integrating the marginal-effect curve over a +2 °C warming from each country's 2013–2022 position gives the impacts in Figure 9. Of 131 countries with sufficient recent data, **120 face negative impacts and 11 positive ones**. The most exposed are Djibouti (−4.14 pp per year), Mali (−4.13), Mauritania, Equatorial Guinea and Burkina Faso (−4.12 each); the least exposed are Mongolia (+1.09), Norway (+1.03), Iceland (+0.94), Finland (+0.86) and Sweden (+0.76).

**[Figure 9 here]**

The ordering is consistent with the distributional pattern established in the projection literature, in which warming widens rather than narrows cross-country income gaps [23, 24]. Continental means are −3.26 pp for North America (a figure driven by Central American and Caribbean states, not by Canada or the United States), −3.15 pp for Africa, −2.57 pp for Asia, −1.72 pp for South America, −0.43 pp for Oceania and −0.04 pp for Europe (Figure 12).

**These are not forecasts.** They are the ordering implied by the estimated curve under a counterfactual uniform warming, holding constant everything the design holds constant — adaptation, migration, technology, trade, and the possibility that growth effects are in truth level effects. The interval for Ghana, for example, is [−6.83, −1.32] pp, which is wide enough that only the sign and the relative position should be taken seriously. We report the numbers because relative exposure is policy-relevant; we report the interval because the level is not.

Twenty-one of the hottest countries require the curve above 30 °C, where the integration holds the last estimated value flat. This is conservative — the curve is declining at the boundary, so flat extrapolation understates rather than overstates their impact — but it is extrapolation and is flagged in the released table.

Figure 10 addresses the question Section 4.1 left open. Recomputing every country's impact under area-averaged rather than city-centred exposure, with the *same* curve, gives a rank correlation of 0.93 — but individual countries move a great deal. Pakistan shifts **69 rank places** of 131, Colombia 64, Brazil 60, Tanzania 47 and Kenya 43. This is the practical significance of the exposure measure: it does not decide whether damages exist, but it substantially decides who is reported to bear them. Damage rankings from national panels should therefore be reported under both measures, or with an explicit statement of which was used and why.

**[Figure 10 here]**

For Ghana specifically (Figure 11), baseline climate is 26.8 °C and the recent position is 27.9 °C, placing the country far into the declining region. The integrated impact is **−3.99 pp per year [−6.83, −1.32]**. Ghana's city-centred and area-averaged baselines coincide, so its ranking is not sensitive to the exposure choice.

**[Figure 11 here]** **[Figure 12 here]**

### 4.5 The ground-truth audit: pooled attribution recovers geography, not climate

Table 3 and Figure 13 report the audit over 20 independent draws from the generative process of equation (7).

**Table 3.** Attribution faithfulness against a known generative process; means over 20 replications.

| Metric | Pooled panel | Within-transformed |
|---|---|---|
| Median rank of the true temperature driver (of 8) | 5 | 2 |
| Share of replications in which a placebo outranks it | **1.00** | **0.00** |
| Spearman $\rho$ with true driver classification | 0.369 (SD 0.055) | 0.513 (SD 0.118) |
| Driver-vs-placebo AUC, time-varying features | 1.000 | 0.925 |
| Share with correct sign of the temperature effect | 1.00 | 1.00 |
| Grouped-CV $R^2$ | **0.739** | **0.028** |

In the pooled panel, longitude and land area — variables that enter no equation of the data-generating process — outrank the true temperature driver in **every one of 20 replications**. The mechanism is exactly as designed: the latent country factor $v_i$ dominates the outcome, and static geography uniquely identifies countries, so the learner reaches $v_i$ through coordinates. Within-transformation removes the failure completely: in **none** of the 20 replications does a placebo outrank the true driver.

The juxtaposition of the last two rows is the point of the exercise. The pooled model has an excellent grouped-CV $R^2$ of 0.74; the within model's is 0.03. **The better-fitting model is the unfaithful one.** Predictive performance is not evidence of attributional validity, and in panels with strong unit heterogeneity it can be evidence against it. This mirrors precisely the pattern in our real-data results, where the identified specification has negative out-of-sample $R^2$.

We also report the cost of the remedy, which a less careful design would conceal. Demeaning annihilates time-invariant variables, so the genuinely causal static driver $C_i$ becomes unattributable: the driver-versus-placebo AUC computed over all features barely moves (0.778 to 0.794), and only when restricted to time-varying features does the pooled arm's apparent advantage (1.000) give way to the correct interpretation. Within-transformation buys protection against identity leakage at the price of silence about time-invariant causes. That trade-off should be stated whenever the technique is used.

The sign of the temperature effect is recovered correctly in all replications under both arms, which is consistent with our real-data finding that signs are far more robust than magnitudes or rankings.

**[Figure 13 here]**

---

## 5. Discussion

### 5.1 What this panel can support

Three claims survive our own auditing.

The **sign** of the temperature–growth response in the hottest economies is robust: negative in 99.6% of bootstrap replicates at 27 °C and in 100% at 29 °C and above, stable across exposure measures, and consistent between the econometric anchor and an unguided learner. It is markedly less stable in the sparsely populated 22–24 °C region, where only 88–92% of replicates agree on the sign. The **relative ordering** of exposure across countries is robust in broad terms, with a rank correlation of 0.93 across exposure measures, though individual countries move substantially. The **shape** of the response — concave, with a growth optimum in the low-to-mid teens — is consistent across specifications that include country trends.

Two claims do not survive. The **location** of the optimum is not identified: [1.7, 18.3] °C at 90%. And **predictive skill** is absent: negative out-of-sample $R^2$ for nearly every model considered.

We note that our point estimate of $T^\ast$ = 13.0–13.3 °C on the full sample sits almost exactly on the canonical benchmark [1]. We do not present this as confirmation. The bootstrap interval is wide enough that agreement to a tenth of a degree is coincidence, and reporting it as corroboration would be precisely the error this paper is arguing against.

### 5.2 Machine learning's actual contribution here

The hybrid does not out-predict a quadratic, and no learner we tested predicts residual growth at all. What flexible modelling contributes is threefold: a shape estimate that does not impose the quadratic and which nonetheless recovers its qualitative features; a diagnostic that makes sparse support visible, in the form of curve wiggles that a parametric fit would have smoothed over silently; and an attribution layer that, once validated, tells us which features the model is actually using.

The last of these is the contribution we would most emphasise. The audit in Section 4.5 is not a formality. A pooled model with an $R^2$ of 0.74 that attributes climate damage to longitude is a plausible artefact of this literature's standard toolkit, and nothing in a conventional workflow would catch it.

### 5.3 Limitations

**Weather, not climate.** Identification rests on year-to-year deviations. Whether the response to sustained warming resembles the response to weather is the central open question in this literature [2, 20], and our design cannot answer it. Long-difference and adaptation-explicit approaches address a different and arguably more policy-relevant estimand.

**Growth versus levels.** We estimate a growth specification. The data cannot distinguish it from a level specification with persistent dynamics, and the two imply very different long-run damages. Our damage integrals should be read as growth-rate impacts under the maintained assumption, not as a resolution of that debate.

**Omitted climate variables.** Precipitation, intra-annual variability and extremes are absent. We do not assert a direction for this omission: correlated omitted regressors can bias in either direction, and without estimating the extended specification we cannot say which obtains here. This is a first-order extension.

**The exposure correction is imperfect.** As Section 4.1 documents, it reaches 42 of 133 countries, uses equal weights over a small set of listed cities, inherits gridcell smoothing from the underlying reconstruction, and does not improve the climatology on an independent screen. A genuine population-weighted climatology built from gridded population and gridded temperature would be materially better, and we recommend it to anyone extending this work.

**Partial-dependence extrapolation.** The comparable-across-grid-points form of the marginal-effect curve assigns baseline climates to observations that do not have them. We mitigate this by reporting the locally supported curve and the support histogram alongside, but the mitigation is diagnostic rather than a repair.

**The audit is a simulation.** It establishes that pooled attribution *can* fail in the way described, under a generative process we chose. It does not establish the magnitude of that failure in any particular real dataset.

**No causal identification of adaptation.** Countries at 28 °C today have had a long time to adapt to being hot. The cross-sectional moderation we estimate confounds the physical response with accumulated adaptive capital.

### 5.4 A checklist

We suggest that damage estimates from country panels report, as a minimum: the complete specification grid rather than a preferred cell with appended robustness checks; a block bootstrap that respects the dependence structure, with the number of replicates and the number of degenerate replicates stated; grouped out-of-sample performance, including when it is negative; explicit support diagnostics wherever a nonlinear response is extrapolated; a plausibility screen on constructed climate variables; and, where post-hoc attribution is used, a ground-truth validation on a generative process the authors specify themselves.

None of these is expensive. All of them were, in this study, load-bearing: each one changed a conclusion we would otherwise have reported.

---

## 6. Conclusion

We set out to estimate a temperature–growth damage surface with machine learning and to test whether correcting exposure measurement would sharpen identification. The exposure hypothesis failed: country-specific trend controls, not exposure weighting, determine whether the concave relationship is detectable, and we report the complete specification grid that demonstrates this. Exposure weighting matters instead for incidence, moving individual countries by up to 69 rank places out of 131.

The damage surface itself is negative above roughly 11 °C and steeply so in the hottest economies, with Ghana at −3.99 pp per year under +2 °C. But the growth-optimal climate is not identified — a 500-replicate country-block bootstrap places it anywhere in [1.7, 18.3] °C — and no model tested achieves positive out-of-sample $R^2$ on residual growth. What is identified is the sign in the hottest economies, negative in 99.6% of bootstrap replicates at 27 °C and in every one of 500 at 29 °C and above.

Finally, on a panel whose generative process we specify in full, pooled SHAP attributes climate damage to longitude and land area ahead of the true temperature driver in every replication, while achieving an $R^2$ of 0.74. Within-transformation eliminates the failure and reduces $R^2$ to 0.03. The better-fitting model is the unfaithful one.

For Ghana and its Sahelian neighbours, the policy content is the sign and the ordering, not the level: these economies sit deep in the declining region of every specification we estimated, and that conclusion is the one part of this analysis that no robustness check disturbed.

The wider significance is methodological and portable. Three of the diagnostics developed here — the latitude plausibility screen for constructed climate variables, the reporting of grouped out-of-sample performance alongside identified parameters, and the ground-truth faithfulness audit for post-hoc attribution — cost little, apply to any panel study that couples flexible learners with explanation methods, and each one changed a conclusion we would otherwise have published. A literature that has twice in a decade had to revise a headline damage number has, we think, more to gain from diagnostics of this kind than from another point estimate.

---

## Declarations

**CRediT author statement.** *Samiuel C. Atuahene:* Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Writing – review & editing, Visualization, Project administration. *Hilda Amarfio:* Methodology, Validation, Writing – review & editing. *Ekow Yaleh Quayson:* Data curation, Validation, Writing – review & editing. *Adwoa Kwegyiriba:* Investigation, Writing – review & editing. *Francis Boateng Agyenim:* Supervision, Writing – review & editing.
*[Authors must confirm these assignments individually before submission.]*

**Funding.** *[Insert. If none: "This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors."]*

**Competing interests.** The authors declare no competing interests.

**Ethics approval.** Not applicable. This study uses only publicly available aggregate country-level data and involves no human or animal subjects.

**Data availability.** All input data are public: FAOSTAT Temperature Change, Berkeley Earth land temperature compilations, and Our World in Data GDP per capita. The constructed panel, the complete analysis pipeline, all intermediate results and the figure-generation code are archived at https://github.com/samfozzy/kg-damage-surface-reproducibility under a CC-BY licence.

**Code availability.** The pipeline runs as five sequential scripts and reproduces every number and figure in this paper from the raw inputs. The bootstrap is checkpointed and resumable.

**Declaration on the use of generative AI.** The authors used generative AI tools to assist with code development, drafting and editing of this manuscript. All analytical decisions, all interpretation of results, and all conclusions are the authors' own. The authors reviewed and verified all AI-assisted output and take full responsibility for the content of this article.

---

## References

> **Note to authors:** this list has been rebuilt around canonical works in the field. Every entry must nonetheless be verified against its DOI before submission, and reference [4]/[5] must be checked for current status. Citation numbers are placeholders keyed to the text and should be renumbered to the target journal's style.

[1] Burke M, Hsiang SM, Miguel E. Global non-linear effect of temperature on economic production. *Nature* 2015;527:235–239.

[2] Newell RG, Prest BC, Sexton SE. The GDP–temperature relationship: implications for climate change damages. *Journal of Environmental Economics and Management* 2021;108:102445.

[3] Kalkuhl M, Wenz L. The impact of climate conditions on economic production: evidence from a global panel of regions. *Journal of Environmental Economics and Management* 2020;103:102360.

[4] Kotz M, Levermann A, Wenz L. The economic commitment of climate change. *Nature* 2024;628:551–557. https://doi.org/10.1038/s41586-024-07219-0 [Retracted; see Kotz M, Levermann A, Wenz L. Retraction Note: The economic commitment of climate change. *Nature* 2025;648:764. https://doi.org/10.1038/s41586-025-09726-0]

[5] Schötz C. Matters Arising: Spatial correlation in economic analysis of climate change. *Nature* 2025;644:E27–E30. https://doi.org/10.1038/s41586-025-09206-5

[6] Dell M, Jones BF, Olken BA. Temperature shocks and economic growth: evidence from the last half century. *American Economic Journal: Macroeconomics* 2012;4(3):66–95.

[7] Dell M, Jones BF, Olken BA. What do we learn from the weather? The new climate–economy literature. *Journal of Economic Literature* 2014;52(3):740–798.

[8] Carleton TA, Hsiang SM. Social and economic impacts of climate. *Science* 2016;353(6304):aad9837.

[9] Mullainathan S, Spiess J. Machine learning: an applied econometric approach. *Journal of Economic Perspectives* 2017;31(2):87–106.

[10] Athey S, Imbens GW. Machine learning methods that economists should know about. *Annual Review of Economics* 2019;11:685–725.

[11] Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems* 2017;30:4765–4774.

[12] Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence* 2020;2:56–67.

[13] Chen T, Guestrin C. XGBoost: a scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* 2016:785–794.

[14] Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems* 2017;30:3146–3154.

[15] Rudin C. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence* 2019;1:206–215.

[16] Apley DW, Zhu J. Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society Series B* 2020;82(4):1059–1086.

[17] Molnar C. *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable.* 2nd ed. 2022.

[18] Karpatne A, Atluri G, Faghmous JH, et al. Theory-guided data science: a new paradigm for scientific discovery from data. *IEEE Transactions on Knowledge and Data Engineering* 2017;29(10):2318–2331.

[19] Rohde RA, Hausfather Z. The Berkeley Earth land/ocean temperature record. *Earth System Science Data* 2020;12(4):3469–3479.

[20] Hsiang S. Climate econometrics. *Annual Review of Resource Economics* 2016;8:43–75.

[21] Cameron AC, Miller DL. A practitioner's guide to cluster-robust inference. *Journal of Human Resources* 2015;50(2):317–372.

[22] Breiman L. Random forests. *Machine Learning* 2001;45:5–32.

[23] Burke M, Davis WM, Diffenbaugh NS. Large potential reduction in economic damages under UN mitigation targets. *Nature* 2018;557:549–553.

[24] Diffenbaugh NS, Burke M. Global warming has increased global economic inequality. *Proceedings of the National Academy of Sciences* 2019;116(20):9808–9813.

[25] Nordhaus WD. Revisiting the social cost of carbon. *Proceedings of the National Academy of Sciences* 2017;114(7):1518–1523.

---

## Appendix A. Algorithms

**Algorithm A1 — Panel construction and screening.**
Merge FAOSTAT anomalies, Berkeley climatologies and OWID GDP per capita on ISO3 and year. Form Tᵢ,ₜ = T̄ᵢ + ΔTᵢ,ₜ and gᵢ,ₜ = 100·Δln yᵢ,ₜ. Construct city-centred baselines where major-city coverage exists. Regress $\bar{T}_i$ on a quadratic in $|\text{lat}_i|$; exclude countries with $|z| > 4$ and document each exclusion. Retain countries with at least 40 usable years.

**Algorithm A2 — Specification map.** For each of the six exposure × trend cells, estimate equation (1) on the common sample with country-clustered standard errors; record $\beta_1,\beta_2$, SE, $p$, and report $T^\ast$ only where $\beta_2 < 0$ at $p < 0.05$.

**Algorithm A3 — Hybrid fitting.** Residualize $g$ and $T$ on the fixed-effect and trend structure by FWL. Fit the backbone [ 1, T̃, T̃², T̃·T̄ ] by least squares. Fit a 300-tree LightGBM (learning rate 0.04, 15 leaves, minimum 40 samples per leaf, subsample 0.8, L2 penalty 2) to the backbone residual.

**Algorithm A4 — Bootstrap.** For $b = 1,\dots,500$: resample the 133 countries with replacement; concatenate all observations of the drawn countries; refit the hybrid; evaluate the marginal-effect curve on the 31-point grid; record the interpolated first downward zero crossing, or a missing value if none exists. Report pointwise 5th and 95th percentiles of the curve, the percentile interval of the crossings, and the count of replicates that produced no crossing.

**Algorithm A5 — Ground-truth audit.** For each of 20 seeds: simulate equation (7); fit an identical gradient-boosted model to the pooled and within-transformed panels; compute mean $|\phi_j|$ by TreeSHAP; score the rank of the true temperature driver, the placebo-outranks-driver indicator, Spearman $\rho$ against the truth classification, and the driver-versus-placebo AUC over all features and over time-varying features only.

## Appendix B. Supplementary tables

**Table B1.** Full cross-validation results including both ablation arms (weather features only; weather plus baseline climate). *[Generated as `out/cv.json`.]*

**Table B2.** Country-level +2 °C impacts with bootstrap envelopes, under both exposure measures, with rank shifts and support flags. *[Generated as `out/damages2C.csv`; 131 rows.]*

**Table B3.** Climatology plausibility screen: residual and $z$-score for every country. *[Generated as `out/climatology_screen.csv`.]*

**Table B4.** Support diagnostics: observations within 2 °C of each grid point, partial-dependence and locally supported marginal effects. *[Generated as `out/support.csv`.]*

**Table B5.** Per-replication audit metrics across the 20 simulation seeds. *[Generated as `out/audit_reps.csv`.]*

## Appendix C. Software environment

Python 3.12 with NumPy 2.4, pandas 3.0, statsmodels 0.14, scikit-learn 1.8, LightGBM 4.7, XGBoost 3.4, SHAP 0.52 and Matplotlib 3.10. All random seeds are fixed at 42 except the bootstrap, which uses seeds 1000 + *b*, and the simulation, which uses seeds 42 + *r*. The complete source is released with the data deposit; code listings are not reproduced here.

## Appendix D. Country coverage

Country counts differ by stage and each difference is accounted for. The regression sample of Table 1 comprises **134** countries (8,852 country-years); Denmark is already excluded by the climatology screen of Section 3.2. The machine-learning sample comprises **133** countries (7,782 country-years), Côte d'Ivoire dropping for want of capital-city latitude. The +2 °C impact table comprises **131** countries: Burundi (series ends 2007) and Costa Rica (series ends 2011) have no observations after 2013 and therefore no current-position estimate. The full country list with coverage years is released with the data deposit.
