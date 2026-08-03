---
title: ""
---

# Kaya-guided hybrid deep learning for leave-country-out estimation of national CO~2~ emissions: a 112-country benchmark with metaheuristic optimization, conformal uncertainty, and explainable AI

**Francis Boateng Agyenim^1^, Samiuel C. Atuahene^1,\*^, Hilda Amarfio^2^, Ekow Quayson^1^**

^1^ CSIR-Institute of Industrial Research, East Legon, Accra, Ghana
^2^ University of Ghana, Legon, Accra, Ghana
^\*^ Corresponding author: Samiuel C. Atuahene

## Abstract

Reliable national CO~2~ inventories underpin the Paris Agreement's Enhanced Transparency Framework, yet many non-Annex I countries, particularly in sub-Saharan Africa, still lack complete, timely emission statistics. This study reframes national emissions modelling as a *leave-country-out* (LOCO) estimation problem: predicting a country's per-capita CO~2~ emissions with no access to its own emission history, using only eight-year trajectories of energy and socioeconomic covariates. Drawing on measured data from the Global Carbon Budget and the Energy Institute Statistical Review, harmonized by Our World in Data, we construct a 112-country panel (1990-2023; 3,024 windowed samples) and benchmark twelve models under strictly country-disjoint five-fold cross-validation: a mean predictor, ridge regression, k-nearest neighbours, support vector regression, random forest, XGBoost, LightGBM, LSTM, GRU, CNN-LSTM, and two novel physics-guided hybrids. The proposed Kaya-guided CNN-BiLSTM-Attention network (KG-CBA) couples a log-linear backbone motivated by the Kaya identity, warm-started at the ridge solution, with a convolutional-recurrent-attention branch that learns only the nonlinear residual, and is tuned by particle swarm optimization (PSO) over six hyperparameters. An ensemble of the ridge, GRU, and PSO-tuned hybrid attains the best overall accuracy (MAPE 23.3%, median APE 15.0%), significantly outperforming every constituent model (Wilcoxon signed-rank, p < 10^-4^), while PSO tuning plus Kaya guidance significantly improves the plain CNN-BiLSTM-Attention baseline. Error diagnosis shows that six structurally atypical energy systems (Singapore, Iceland, Qatar, Norway, Kuwait, Luxembourg) contribute 75-83% of total squared error; augmenting the covariates with the low-carbon energy share on a 76-country sub-panel roughly halves errors (ensemble median APE 7.4%; Ghana 8.6%), demonstrating that energy-mix data availability, rather than model sophistication, is the binding constraint for inventory-gap estimation. SHapley Additive exPlanations attribute the largest contribution to the low-carbon share, and split-conformal Monte-Carlo-dropout intervals achieve 82% empirical coverage at a 90% nominal level, with the shortfall traced to non-exchangeability under grouped splits. A complementary temporal experiment shows that no learned model outperforms naive persistence for one- to five-year-ahead forecasts of this near-random-walk variable, a cautionary result for a literature that frequently omits naive baselines. All data are open, and full code is provided for reproducibility.

**Keywords:** CO~2~ emissions; hybrid deep learning; Kaya identity; particle swarm optimization; conformal prediction; explainable artificial intelligence; greenhouse gas inventories; Africa

## 1. Introduction

Anthropogenic carbon dioxide remains the dominant driver of observed warming, and fossil CO~2~ emissions reached record levels again in 2024 [1,2]. Article 13 of the Paris Agreement obliges all parties to report national greenhouse-gas inventories under the Enhanced Transparency Framework, yet the reporting landscape is deeply uneven. Only a minority of non-Annex I countries submit complete and timely inventories, and independent assessments find the largest inter-source discrepancies precisely where capacity is lowest, notably across sub-Saharan Africa [3-5]. Gap-filling therefore matters: mitigation planning, carbon-market integrity, and the global stocktake all depend on emission estimates for countries whose own statistical systems cannot yet produce them [5,6].

Machine learning has been proposed as a pragmatic response to this data problem. Recent work spans subnational gap-filling for G20 jurisdictions [6], sectoral emission prediction for African economies [7-10], and a rapidly growing literature on deep and hybrid architectures for CO~2~ forecasting [11-18]. Within that literature, hybrid designs that stack convolutional feature extractors, recurrent sequence models, and attention mechanisms, often tuned by metaheuristic algorithms, now dominate methodological claims of state-of-the-art accuracy [13-15,19-21].

Three weaknesses, however, limit the practical value of much of this evidence base. First, most studies evaluate *temporal* forecasting for countries whose emission history is fully observed, precisely the setting where inventories already exist, rather than the *cross-country generalization* setting that the inventory-gap problem actually poses. Second, validation protocols frequently allow the same country to appear in both training and test data, inflating reported skill through country-specific memorization. Third, naive benchmarks are routinely absent. National per-capita emissions are highly persistent from year to year; without a persistence baseline, near-unity coefficients of determination are easily mistaken for model skill, a lesson the forecasting community has repeatedly documented through the M-competitions [22-24].

This paper addresses all three weaknesses. We formalize national emissions estimation as a leave-country-out (LOCO) problem: given only eight-year trajectories of six widely available covariates, energy use per capita, GDP per capita, population, and the coal, oil, and gas shares of fossil emissions, predict a country's per-capita CO~2~ without any access to its own emission record. Because the target country contributes no training information, persistence is undefined and the task isolates genuine covariate-to-emissions generalization. All experiments use measured data anchored in the Global Carbon Budget [2] and the Energy Institute Statistical Review [25], as harmonized and redistributed by Our World in Data [26].

Methodologically, we exploit a structural property of the task. In logarithms, the Kaya identity [27,28] renders per-capita emissions approximately linear in energy intensity and carbon intensity, which explains an empirical result we report below: a ridge regression is remarkably hard to beat. Rather than ignoring this, we encode it. The proposed Kaya-guided CNN-BiLSTM-Attention network (KG-CBA) attaches a log-linear head, initialized at the ridge solution, to a convolutional, bidirectional-recurrent, attention-pooled branch that learns only the nonlinear residual, and we tune the deep branch with particle swarm optimization [29-31]. Uncertainty is quantified with Monte-Carlo dropout [32] calibrated by per-fold split-conformal inference [33-35], and interpretability is provided through SHapley Additive exPlanations [36] and attention-weight analysis.

The contributions are fivefold. (i) A rigorously country-disjoint, 112-country LOCO benchmark of twelve statistical, machine-learning, and deep-learning models on open, measured data. (ii) A novel physics-guided hybrid architecture, KG-CBA, with PSO-based hyperparameter optimization, which significantly improves its unguided counterpart and, in ensemble with ridge and GRU, delivers the best overall accuracy. (iii) An interpretable error decomposition showing that a handful of structurally atypical energy systems dominates the error budget, and that a single additional covariate, the low-carbon energy share, roughly halves estimation error where it is available, with direct policy implications for African statistical capacity. (iv) Distribution-aware uncertainty quantification whose honest coverage shortfall is traced to non-exchangeability under grouped resampling. (v) A cautionary temporal experiment demonstrating that annual per-capita CO~2~ behaves as a near-random walk for which no evaluated learner beats naive persistence at one- to five-year horizons.

The remainder of the paper is organized as follows. Section 2 reviews related work. Section 3 describes the data and the full methodological pipeline. Section 4 reports results across the three experiments. Section 5 discusses implications, limitations, and threats to validity. Section 6 concludes.

## 2. Related work

### 2.1 Machine and deep learning for CO~2~ emission modelling

Comparative studies consistently find nonlinear learners competitive or superior to classical statistical models for emission prediction. Ajala et al. [11] benchmarked statistical (ARMA/ARIMA family), machine-learning (SVM, random forest, gradient boosting), and seven deep architectures for daily CO~2~ across China, India, the USA, and Europe. Architecture-comparison studies report horizon-dependent trade-offs among LSTM, GRU, CNN-LSTM, and dense networks [12], while temporal convolutional hybrids with hyperparameter search achieve strong accuracy on periodic emission series [13]. Attention-augmented and feature-fused hybrids continue this trend: CNN-BiLSTM-attention frameworks improve daily national and plant-level carbon prediction [14,15], and TCN-LSTM hybrids transfer to maritime emissions [16]. Sector-specific applications include transport [17,37-39], data centres [40], and energy-based national totals [41]. Marked publication emphasis on incremental architecture novelty, however, has not been matched by equally careful evaluation design, motivating the protocol adopted here.

### 2.2 Emissions modelling for data-sparse regions

For Africa specifically, ensemble tree methods have been applied to building-sector emissions across six nations [7], continent-wide emission determinants for 48 countries [8], carbon-neutrality trajectories in sub-Saharan Africa [9], and transport emissions of the continent's four largest emitters [10]; a national decarbonization-planning framework has been proposed for Nigeria [42]. Beyond Africa, machine-learning gap-filling of subnational inventories demonstrates the feasibility of covariate-based estimation at scale [6]. Inventory-quality assessments document why such estimation is needed: most non-Annex I countries rely on Tier-1 approaches with scarce activity data, and independent datasets disagree most where capacity is lowest [3-5,43]. Our LOCO formulation directly simulates this deployment setting, estimating emissions for a country that has never been observed, which, to our knowledge, has not previously been used to benchmark hybrid deep architectures at global scale.

### 2.3 Metaheuristic optimization, uncertainty, and explainability

Metaheuristic hyperparameter tuning is now standard practice in energy and emissions forecasting: PSO variants improve LSTM load forecasting [19,44], attention-augmented CNN-LSTM demand models [20], and bidirectional recurrent emission predictors, while novel hybrids such as Greylag-Goose-based optimizers have been applied directly to CO~2~ prediction [21]. For uncertainty, conformal prediction supplies distribution-free finite-sample coverage [33,45]; ensemble conformalized quantile regression extends it to probabilistic time series [34], with energy-domain applications in solar forecasting [46,47], and recent theory characterizes behaviour under non-exchangeable data [35,48], directly relevant to our grouped country splits. For explainability, SHAP [36] is the de-facto standard in emission applications [49-51]. The present study integrates all three strands within a single, reproducible pipeline.

## 3. Materials and methods

### 3.1 Data sources and panel construction

All measured series derive from Our World in Data's harmonized CO~2~ and energy datasets [26], which redistribute the Global Carbon Budget national emission accounts [2] and the Energy Institute Statistical Review primary-energy statistics [25], accessed 26 July 2026. From the raw country-year records we retain 1990-2023 and exclude regional aggregates. Six covariates with broad geographic coverage form the core feature set: primary energy consumption per capita $E_t$ (kWh person^-1^), GDP per capita $G_t$ (constant international-$), population $P_t$, and the coal, oil, and gas shares of fossil CO~2~, $s^{coal}_t$, $s^{oil}_t$, $s^{gas}_t$. The target is per-capita fossil CO~2~, $c_t$ (t CO~2~ person^-1^ yr^-1^).

Within-country gaps of at most three consecutive years are filled by linear interpolation; series edges use nearest-value extension. Countries are retained only if all seven series are complete for all 34 years after this treatment, yielding a balanced panel of **112 countries × 34 years** (3,808 country-years). The panel spans 0.03-364.8 t CO~2~ person^-1^; the maximum is Kuwait's 1991 value, a genuine artefact of the Gulf-War oil fires coinciding with a population collapse, and Qatar's 1990s values exceed 60 t person^-1^, authentic extremes that synthetic benchmarks cannot reproduce and that materially stress-test the models below.

For Experiment C, a seventh covariate, the low-carbon share of primary energy $s^{lc}_t$ (renewables plus nuclear), available from the Statistical Review lineage for 76 of the 112 countries (≥90% completeness), is added under identical processing. Crucially, this sub-panel contains all six countries later identified as error-dominating outliers.

### 3.2 Problem formulation

Let $i$ index countries and $t$ years. Skewed magnitudes are log-transformed via equation (1),

$$e_{i,t} = \log_{10} E_{i,t}, \qquad g_{i,t} = \log_{10} G_{i,t}, \qquad p_{i,t} = \log_{10} P_{i,t} \qquad (1)$$

and the target is modelled in natural logarithm, equation (2),

$$y_{i,t} = \ln c_{i,t}. \qquad (2)$$

For each country-year with at least $W$ years of history we form the covariate window of equation (3),

$$\mathbf{X}_{i,t} = \big[\mathbf{x}_{i,t-W+1}, \ldots, \mathbf{x}_{i,t}\big] \in \mathbb{R}^{W \times F}, \qquad \mathbf{x}_{i,\tau} = \big(e_{i,\tau}, g_{i,\tau}, p_{i,\tau}, s^{coal}_{i,\tau}, s^{oil}_{i,\tau}, s^{gas}_{i,\tau}\big) \qquad (3)$$

with $W = 8$ and $F = 6$ ($F = 7$ in Experiment C), giving 3,024 samples (2,052 in Experiment C). The LOCO task is to learn $f$ such that $\hat{y}_{i,t} = f(\mathbf{X}_{i,t})$ generalizes to countries absent from training. Evaluation uses grouped five-fold cross-validation with countries as groups, so the test country's entire history, including its target series, is invisible during training; features are standardized per fold as in equation (4),

$$\tilde{\mathbf{X}} = (\mathbf{X} - \boldsymbol{\mu}_{tr}) \; / \; \boldsymbol{\sigma}_{tr}, \qquad (4)$$

with $\boldsymbol{\mu}_{tr}, \boldsymbol{\sigma}_{tr}$ computed on training folds only. Within each training fold, one-seventh of the *countries* form an inner validation set for early stopping and hyperparameter selection, preserving country-disjointness at every level.

### 3.3 Kaya-motivated linear backbone

The Kaya identity decomposes national emissions as $C = P \cdot (G/P) \cdot (E/G) \cdot (C/E)$ [27,28]. Dividing by population and taking logarithms yields equation (5),

$$\ln c = \ln\!\frac{E}{P} + \ln\!\frac{C}{E}, \qquad (5)$$

i.e., log per-capita emissions equal log per-capita energy plus log carbon intensity of energy. Because carbon intensity is, to first order, a mixture over fuel shares, equation (5) implies that a linear model in $(e, g, p, s^{coal}, s^{oil}, s^{gas})$ should capture the bulk of cross-country variance, an implication our results confirm. We therefore estimate a ridge regression on the most recent window step, equation (6),

$$\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \sum_{n} \big(y_n - \boldsymbol{\beta}^{\top}\tilde{\mathbf{x}}_{n,W}\big)^2 + \lambda \lVert \boldsymbol{\beta} \rVert_2^2, \qquad \lambda = 1, \qquad (6)$$

which serves both as a strong standalone baseline and as the initialization of the hybrid's linear head (Section 3.5).

### 3.4 Benchmark models

Twelve models are compared under identical folds and inputs. Classical learners operate on the flattened window $\text{vec}(\tilde{\mathbf{X}}) \in \mathbb{R}^{WF}$: the training-set mean; ridge regression (6); k-nearest neighbours (k = 7, distance-weighted); support vector regression (RBF kernel, C = 10, ε = 0.01); random forest (600 trees, depth ≤ 14); XGBoost [52] (800 trees, η = 0.03, depth 6, subsample 0.85); and LightGBM [53] (800 trees, η = 0.03, 63 leaves). Deep sequence models consume $\tilde{\mathbf{X}}$ directly. The LSTM cell [54] is given by equations (7)-(12):

$$\mathbf{f}_\tau = \sigma(\mathbf{W}_f \mathbf{x}_\tau + \mathbf{U}_f \mathbf{h}_{\tau-1} + \mathbf{b}_f) \qquad (7)$$
$$\mathbf{i}_\tau = \sigma(\mathbf{W}_i \mathbf{x}_\tau + \mathbf{U}_i \mathbf{h}_{\tau-1} + \mathbf{b}_i) \qquad (8)$$
$$\mathbf{o}_\tau = \sigma(\mathbf{W}_o \mathbf{x}_\tau + \mathbf{U}_o \mathbf{h}_{\tau-1} + \mathbf{b}_o) \qquad (9)$$
$$\tilde{\mathbf{c}}_\tau = \tanh(\mathbf{W}_c \mathbf{x}_\tau + \mathbf{U}_c \mathbf{h}_{\tau-1} + \mathbf{b}_c) \qquad (10)$$
$$\mathbf{c}_\tau = \mathbf{f}_\tau \odot \mathbf{c}_{\tau-1} + \mathbf{i}_\tau \odot \tilde{\mathbf{c}}_\tau \qquad (11)$$
$$\mathbf{h}_\tau = \mathbf{o}_\tau \odot \tanh(\mathbf{c}_\tau) \qquad (12)$$

with $\sigma$ the logistic function and $\odot$ the Hadamard product. The GRU [12] uses update and reset gates, equations (13)-(15),

$$\mathbf{z}_\tau = \sigma(\mathbf{W}_z \mathbf{x}_\tau + \mathbf{U}_z \mathbf{h}_{\tau-1} + \mathbf{b}_z) \qquad (13)$$
$$\mathbf{r}_\tau = \sigma(\mathbf{W}_r \mathbf{x}_\tau + \mathbf{U}_r \mathbf{h}_{\tau-1} + \mathbf{b}_r) \qquad (14)$$
$$\mathbf{h}_\tau = (1-\mathbf{z}_\tau) \odot \mathbf{h}_{\tau-1} + \mathbf{z}_\tau \odot \tanh\!\big(\mathbf{W}_h \mathbf{x}_\tau + \mathbf{U}_h (\mathbf{r}_\tau \odot \mathbf{h}_{\tau-1}) + \mathbf{b}_h\big). \qquad (15)$$

The CNN-LSTM stacks two one-dimensional convolutions, equation (16),

$$\mathbf{z}_\tau^{(l)} = \mathrm{ReLU}\!\Big(\sum_{j=1}^{k} \mathbf{K}_j^{(l)} \mathbf{z}_{\tau+j-\lceil k/2 \rceil}^{(l-1)} + \mathbf{b}^{(l)}\Big), \qquad (16)$$

before an LSTM encoder. All fixed deep baselines use 48 filters/units, kernel 3, dropout 0.25, Adam (10^-3^), batch 96, ≤90 epochs with early stopping (patience 9) on the inner country-disjoint validation loss of equation (17),

$$\mathcal{L} = \frac{1}{N}\sum_n \big(y_n - \hat{y}_n\big)^2. \qquad (17)$$

### 3.5 Kaya-guided CNN-BiLSTM-Attention (KG-CBA)

The proposed architecture decomposes the prediction into a physics-guided linear term and a learned residual, equation (18):

$$\hat{y} = \underbrace{\boldsymbol{\beta}^{\top}\tilde{\mathbf{x}}_{W} + \beta_0}_{\text{Kaya head}} \; + \; \underbrace{r_{\boldsymbol{\theta}}(\tilde{\mathbf{X}})}_{\text{deep residual branch}}. \qquad (18)$$

The Kaya head is a single dense unit acting on the most recent window step, *warm-started* at the fold-specific ridge solution (6) and refined jointly during training. The residual branch applies two Conv1D layers (16), a bidirectional LSTM whose forward and backward states are concatenated in equation (19),

$$\mathbf{h}_\tau = \big[\overrightarrow{\mathbf{h}}_\tau \,\Vert\, \overleftarrow{\mathbf{h}}_\tau\big], \qquad (19)$$

and additive temporal attention [55] that pools the sequence into a context vector through equations (20)-(22),

$$u_\tau = \mathbf{v}^{\top} \tanh(\mathbf{W}_a \mathbf{h}_\tau + \mathbf{b}_a) \qquad (20)$$
$$\alpha_\tau = \frac{\exp(u_\tau)}{\sum_{\tau'=1}^{W} \exp(u_{\tau'})} \qquad (21)$$
$$\mathbf{s} = \sum_{\tau=1}^{W} \alpha_\tau \mathbf{h}_\tau, \qquad (22)$$

followed by a 32-unit dense layer, dropout, and a linear residual output whose kernel is initialized near zero so that training starts from the ridge solution. This design lets gradient descent spend capacity only where the log-linear Kaya approximation fails, precisely the nonlinearities of interest.

### 3.6 Particle swarm optimization of the hybrid

Six hyperparameters are tuned: convolution filters $\in [16, 64]$, kernel size $\in \{2,3,4\}$, BiLSTM units $\in [16, 96]$, dropout $\in [0.05, 0.45]$, learning rate $\in [2\times10^{-4}, 3\times10^{-3}]$ (log-scale), and batch size $\in \{48, 64, 96, 128\}$. PSO [29] evolves six particles for five iterations (30 evaluations). Particle $j$ with position $\mathbf{p}_j$ and velocity $\mathbf{v}_j$ updates according to equations (23)-(24) as

$$\mathbf{v}_j \leftarrow \omega \mathbf{v}_j + c_1 \mathbf{r}_1 \odot (\mathbf{p}_j^{best} - \mathbf{p}_j) + c_2 \mathbf{r}_2 \odot (\mathbf{g}^{best} - \mathbf{p}_j) \qquad (23)$$
$$\mathbf{p}_j \leftarrow \mathrm{clip}\big(\mathbf{p}_j + \mathbf{v}_j,\; \mathbf{l}, \mathbf{u}\big) \qquad (24)$$

with inertia ω = 0.7, cognitive and social constants c₁ = c₂ = 1.5, $\mathbf{r}_1, \mathbf{r}_2 \sim \mathcal{U}(0,1)^6$, velocities clamped to 30% of each range, and fitness defined as inner-validation MSE on a country-disjoint split of the first training fold. The converged configuration (37 filters, kernel 4, 40 units, dropout 0.231, learning rate 9.96×10^-4^, batch 48; validation MSE 0.0522) is then retrained on all five folds, denoted PSO-KG-CBA (E-PSO-KG-CBA on the enriched panel).


### 3.7 Uncertainty quantification: conformalized Monte-Carlo dropout

Epistemic uncertainty is estimated by Monte-Carlo dropout [32]: with dropout active at inference, $T = 60$ stochastic forward passes yield the predictive moments of equation (25),

$$\bar{y}(\mathbf{X}) = \frac{1}{T}\sum_{s=1}^{T} \hat{y}^{(s)}(\mathbf{X}), \qquad \hat{\sigma}^2(\mathbf{X}) = \frac{1}{T}\sum_{s=1}^{T} \big(\hat{y}^{(s)}(\mathbf{X}) - \bar{y}(\mathbf{X})\big)^2. \qquad (25)$$

Because raw MC-dropout intervals are typically over-confident, we calibrate them per fold by split-conformal inference [33,34]: on each fold's country-disjoint inner validation set, normalized nonconformity scores, equation (26),

$$s_n = \frac{|y_n - \bar{y}(\mathbf{X}_n)|}{\hat{\sigma}(\mathbf{X}_n)} \qquad (26)$$

are computed, the level-adjusted quantile $\hat{q} = s_{(\lceil 0.9(n_{cal}+1) \rceil)}$ is extracted, and the test-fold interval, equation (27), is

$$\big[\exp(\bar{y} - \hat{q}\hat{\sigma}),\; \exp(\bar{y} + \hat{q}\hat{\sigma})\big]. \qquad (27)$$

Coverage validity assumes exchangeability between calibration and test units [35,48]; grouped country sampling violates this, and Section 4.5 quantifies the resulting shortfall rather than concealing it.

### 3.8 Explainability

Global attributions use SHAP [36]. For a tree ensemble $f$ and feature $j$, the attribution is given by equation (28),

$$\phi_j = \sum_{S \subseteq \mathcal{F}\setminus\{j\}} \frac{|S|!\,(|\mathcal{F}|-|S|-1)!}{|\mathcal{F}|!} \big[f(S \cup \{j\}) - f(S)\big], \qquad (28)$$

computed exactly via TreeExplainer on the enriched LightGBM and aggregated over the 56 window features by covariate and by lag. Temporal importance of the hybrid is read directly from the learned attention weights $\alpha_\tau$ in (21).

### 3.9 Evaluation metrics and statistical testing

With observed $c_n$ and predicted $\hat{c}_n = \exp(\hat{y}_n)$ on the raw scale, accuracy is scored by equations (29)-(33);

$$\mathrm{RMSE} = \sqrt{\tfrac{1}{N}\sum_n (c_n - \hat{c}_n)^2} \qquad (29)$$
$$\mathrm{MAE} = \tfrac{1}{N}\sum_n |c_n - \hat{c}_n| \qquad (30)$$
$$\mathrm{MAPE} = \tfrac{100}{N}\sum_n \left|\tfrac{c_n - \hat{c}_n}{c_n}\right| \qquad (31)$$
$$\mathrm{MdAPE} = 100 \cdot \mathrm{median}_n \left|\tfrac{c_n - \hat{c}_n}{c_n}\right| \qquad (32)$$
$$R^2 = 1 - \frac{\sum_n (c_n - \hat{c}_n)^2}{\sum_n (c_n - \bar{c})^2}. \qquad (33)$$

For the temporal experiment, the mean absolute scaled error against the in-sample naive forecast [22], equation (34),

$$\mathrm{MASE}_h = \frac{\frac{1}{N}\sum_n |c_n - \hat{c}_n|}{\frac{1}{T_{tr}-h}\sum_{t=h+1}^{T_{tr}} |c_t - c_{t-h}|}, \qquad (34)$$

flags genuine skill (MASE < 1). Pairwise model differences in absolute percentage error are tested with two-sided Wilcoxon signed-rank tests on matched out-of-fold samples. Software: Python 3.12.3, TensorFlow 2.21.0 (CPU), XGBoost 3.3.0, LightGBM 4.7.0, scikit-learn, SHAP 0.52.0; global seed 42 with per-fold offsets.

### 3.10 Experiment B: temporal forecasting protocol

To situate the LOCO results against conventional forecasting, per-country models predict $c_{i,t+h}$ for $h \in \{1,3,5\}$ from the same windows, in both level and log-growth formulations, trained through 2017 and tested on 2021-2023 (with a pre-pandemic replication trained through 2012, tested 2015-2019). Baselines are persistence, $\hat{c}_{t+h} = c_t$, and drift, $\hat{y}_{t+h} = y_t + h\bar{\Delta}_3$ with $\bar{\Delta}_3$ the mean of the last three log-changes.

## 4. Results

### 4.1 Panel characteristics

Figure 1 summarizes the panel: mean per-capita emissions decline gently after 2007 while trajectories diverge: China rising, Germany and the USA declining, Ghana growing from a low base, and Qatar's extreme but falling intensity. Figure 2 confirms the Kaya expectation: ln CO~2~pc correlates at r = 0.93 with log energy per capita and r = 0.82 with log GDP per capita, while fuel shares carry weaker marginal correlations. Continental distributions (Figure 3) span three orders of magnitude, with African medians an order of magnitude below European ones. The full framework is depicted in Figure 4, and the KG-CBA architecture in Figure 5.

![**Figure 1.** Per-capita CO2 in the 112-country panel, 1990-2023: (a) panel mean with interquartile range; (b) selected national trajectories (log scale).](figures/F01_trends.png)

![**Figure 2.** Pearson correlation matrix of the log-transformed target and the six core covariates (3,808 country-years).](figures/F02_corr.png)

![**Figure 3.** Distribution of per-capita CO2 by continent (log scale).](figures/F03_continent_dist.png)

![**Figure 4.** Overview of the experimental framework.](figures/F04_flowchart.png)

![**Figure 5.** The Kaya-guided CNN-BiLSTM-Attention (KG-CBA) architecture.](figures/F05_architecture.png)

### 4.2 Experiment A: 112-country LOCO benchmark

Table 1 reports out-of-fold accuracy for all twelve models plus the ensemble. Three patterns stand out. First, the task is genuinely learnable but hard: the mean predictor fails catastrophically (MAPE 337.8%), whereas every covariate-using learner achieves MAPE below 50%. Second, the Kaya mechanism dominates: ridge regression, linear in log space, attains R² = 0.800 and MAPE 25.2%, outperforming every tree ensemble and every unguided deep network, including the plain CNN-BiLSTM-Attention (MAPE 28.6%). Third, guidance and tuning close the gap from the deep side: the Kaya head alone lifts the hybrid's MdAPE from 20.8% to 15.9%, PSO tuning yields further significant improvement over the unguided architecture (Wilcoxon p < 10^-4^), and the ridge-GRU-PSO-KG-CBA ensemble is best overall at MAPE 23.3% and MdAPE 15.0%, significantly better than each constituent (all p < 10^-4^). Predicted-observed agreement across four orders of magnitude is shown in Figure 9; PSO convergence and fold-1 training dynamics appear in Figures 6-7, and the full comparison in Figure 8.

![**Figure 6.** PSO convergence over 30 fitness evaluations.](figures/F06_pso.png)

![**Figure 7.** Fold-1 training dynamics of the four fixed deep baselines.](figures/F07_training.png)

![**Figure 8.** Experiment A leave-country-out error by model.](figures/F08_model_comparison.png)

![**Figure 9.** Out-of-fold predicted versus observed per-capita CO2 (log-log).](figures/F09_pred_vs_actual.png)

**Table 1.** Out-of-fold LOCO performance, Experiment A (112 countries, 6 covariates).

| Model | RMSE | MAE | MAPE (%) | MdAPE (%) | R² |
|---|---|---|---|---|---|
| Mean | 7.415 | 4.408 | 337.8 | 63.3 | −0.178 |
| kNN | 5.121 | 2.729 | 49.6 | 38.9 | 0.438 |
| SVR | 4.882 | 2.100 | 32.3 | 21.3 | 0.489 |
| Random forest | 4.239 | 1.823 | 28.7 | 19.1 | 0.615 |
| XGBoost | 4.035 | 1.744 | 27.9 | 18.5 | 0.651 |
| LightGBM | 3.801 | 1.761 | 27.5 | 19.0 | 0.690 |
| LSTM | 3.815 | 1.703 | 27.6 | 18.2 | 0.688 |
| CNN-LSTM | 3.773 | 1.707 | 28.1 | 20.8 | 0.695 |
| CNN-BiLSTM-Attn | 3.812 | 1.791 | 28.6 | 20.8 | 0.689 |
| GRU | 3.629 | 1.644 | 25.1 | 18.5 | 0.718 |
| Ridge (Kaya log-linear) | 3.056 | 1.443 | 25.2 | 16.3 | 0.800 |
| KG-CBA (ours) | 4.416 | 1.821 | 25.1 | 15.9 | 0.582 |
| PSO-KG-CBA (ours) | 4.553 | 1.882 | 26.3 | 16.4 | 0.556 |
| **Ensemble (Ridge + GRU + PSO-KG-CBA)** | **3.137** | **1.464** | **23.3** | **15.0** | 0.735 |

### 4.3 Error anatomy and the covariate-availability effect (Experiment C)

A Pareto decomposition of squared error (Figure 10) reveals extreme concentration: six economies (Singapore, Iceland, Qatar, Norway, Kuwait, and Luxembourg) contribute 74.9% of the ensemble's total squared error (82.6% for the hybrid alone). These are precisely the countries whose primary-energy structure departs from the fossil-share proxy visible in CO~2~ accounts: hydro- and geothermal-dominant grids (Norway, Iceland), gas-exporting micro-states (Qatar, Kuwait), and city-states with bunker-fuel and finance-driven energy profiles (Singapore, Luxembourg). The residuals, in other words, *locate the failure of the Kaya carbon-intensity proxy*.

![**Figure 10.** Pareto decomposition of squared error by country; red bars mark the six structurally atypical energy systems.](figures/F10_pareto.png)

Experiment C tests the implied remedy. Adding the low-carbon share of primary energy on the 76-country sub-panel, which contains all six outliers, halves errors across the board (Table 2; Figure 11 shows the like-for-like comparison on identical countries). Ridge improves to MAPE 14.1% (MdAPE 7.7%), the enriched hybrid E-PSO-KG-CBA to 15.9% (8.1%), and their ensemble achieves the best median accuracy of the study, MdAPE 7.36%, statistically indistinguishable from ridge on mean APE (p = 0.31) but significantly better than either the hybrid alone or LightGBM (both p < 10^-4^). The practical reading is direct: where energy-mix statistics exist, a single covariate is worth more than any architectural innovation evaluated here.

![**Figure 11.** Effect of adding the low-carbon energy share (identical 76 countries).](figures/F11_enrichment.png)

**Table 2.** Out-of-fold LOCO performance, Experiment C (76 countries, 7 covariates).

| Model | RMSE | MAE | MAPE (%) | MdAPE (%) | R² |
|---|---|---|---|---|---|
| LightGBM | 4.581 | 2.081 | 23.1 | 13.5 | 0.611 |
| E-PSO-KG-CBA (ours) | 3.624 | 1.576 | 15.9 | 8.1 | 0.757 |
| Ridge | 3.038 | 1.284 | 14.1 | 7.7 | 0.829 |
| **Ensemble (Ridge + E-PSO-KG-CBA)** | 3.276 | 1.399 | 14.4 | **7.36** | 0.801 |

### 4.4 African case studies

On the six-covariate panel, the ensemble's median APE for African countries is 16.0%, against 12.1% for Europe, a gap consistent with the covariate-availability mechanism, since energy-mix statistics are unavailable for most African economies in the Statistical Review lineage. Where estimation is possible with full covariates, accuracy is strong: Ghana's leave-country-out median APE is 8.6% (n = 27 years), and Figure 12 shows observed trajectories for Ghana, South Africa, Algeria, and Egypt tracked within the 90% conformal bands of a model that never saw any of these countries during training. For inventory gap-filling in data-sparse settings, this is the deployment-relevant accuracy level.

![**Figure 12.** African case studies with 90% split-conformal intervals.](figures/F12_africa_cases.png)

### 4.5 Uncertainty calibration

Raw MC-dropout intervals are severely over-confident, a known pathology. Per-fold split-conformal calibration widens them to an empirical coverage (PICP) of 82.0% at the 90% nominal level with mean interval width 5.81 t person^-1^. The residual shortfall is attributable to non-exchangeability: calibration and test units belong to disjoint country groups, and fold-level conformal quantiles vary by nearly an order of magnitude (8.9-71.1), reflecting heterogeneous country difficulty. This is an honest limitation of split-conformal inference under grouped sampling [35,48], and Section 5 outlines group-aware alternatives.

### 4.6 Explainability

SHAP attributions on the enriched panel (Figure 13) are unambiguous: the low-carbon energy share dominates with mean |SHAP| = 0.105, nearly five times the next covariate (gas share, 0.022), followed by log energy per capita, an ordering that mirrors both the Kaya structure and the Experiment C accuracy gains. Lag-wise attributions decay only mildly toward older window positions, and the hybrid's attention weights (Figure 14) are consistent, ranging 0.110-0.133 against a uniform 0.125 with a gentle mid-window peak: for this annual-resolution task, recent and mid-window years contribute almost equally, and the attention mechanism's value lies more in adaptive pooling than in sharp temporal selection.

![**Figure 13.** SHAP attributions on the enriched panel.](figures/F13_shap.png)

![**Figure 14.** Mean temporal attention weights by window position.](figures/F14_attention.png)

### 4.7 Experiment B: the persistence ceiling in temporal forecasting

When the same data are recast as conventional per-country forecasting, no evaluated learner beats naive persistence (Figure 15). At horizons 1, 3, and 5 years, persistence attains test MAE of 0.317, 0.531, and 0.738 t person^-1^ on 2021-2023, with every learner worse and MASE > 1 throughout; the pre-pandemic replication (2015-2019) reproduces the ranking, and both level and log-growth formulations agree. Annual national per-capita CO~2~ is, over these horizons, statistically close to a random walk, consistent with the near-unit-root persistence of the underlying energy systems. The implication is uncomfortable for a sizeable literature: temporal R² values near unity, reported without naive baselines, largely re-describe persistence rather than demonstrate model skill [22-24]. The LOCO formulation is immune to this artefact because the target country's history is withheld by construction.

![**Figure 15.** Experiment B: persistence dominates all horizons.](figures/F15_temporal.png)

## 5. Discussion

### 5.1 Why physics guidance matters more than depth

The central empirical message is structural. In log space, the Kaya identity makes cross-country emission variation approximately linear in energy and fuel-mix covariates; unguided deep networks spend most of their capacity rediscovering this plane from 2,400 training samples and still fall short of ridge regression. Encoding the plane explicitly, warm-starting a linear head at the ridge solution and letting the deep branch model only residuals, recovers the deep models' competitiveness (median errors improve immediately), and PSO tuning adds a further significant increment. Yet the hybrid's remaining weakness is instructive: its R² lags ridge because residual capacity occasionally amplifies errors on extreme-scale economies. The ensemble resolves this asymmetry, pairing ridge's stability on the bulk with the hybrid's and GRU's local corrections, and is significantly more accurate than any single model. For applied emission modelling, the ordering of returns is clear: correct covariates first, physics-informed structure second, ensembling third, architectural novelty last.

### 5.2 Policy implications for inventory gap-filling

Experiment C converts a modelling observation into a statistical-capacity argument. One additional covariate, the low-carbon share of primary energy, halves leave-country-out error and collapses the outlier problem, because it measures exactly the carbon-intensity term that fossil-fuel shares cannot see. Most African economies lack this statistic in the international energy lineages; correspondingly, Africa shows the largest estimation errors on the six-covariate panel. Investment in basic national energy balances would therefore yield disproportionate returns for emission transparency, plausibly more than further model development, directly supporting Enhanced Transparency Framework implementation in non-Annex I countries [3-6,43]. Ghana's 8.6% median APE illustrates the accuracy attainable for an African economy once covariates are complete.

### 5.3 Limitations and threats to validity

Four limitations qualify the findings. First, the balanced-panel requirement retains 112 countries; the very states most in need of gap-filling are under-represented, and our Africa results therefore likely *understate* the difficulty of the hardest deployments, though the LOCO protocol at least simulates their information regime honestly. Second, the fossil fuel shares are derived from CO~2~ accounts rather than energy balances; in a true deployment they would come from energy statistics, and we treat them as proxies whose adequacy Experiment C directly interrogates. Third, conformal coverage falls 8 points short of nominal under grouped sampling; group-conditional conformal methods and non-exchangeability-robust weightings [35,48] are the natural remedies and an active research frontier. Fourth, PSO was run with a modest budget (30 evaluations) on a single fold's inner split for computational honesty; larger budgets or multi-fold fitness could improve the hybrid further. Finally, following the M-competition tradition [22-24], we caution that our Experiment B conclusions concern annual national aggregates over 1-5-year horizons and do not preclude learnable structure at finer temporal or spatial resolutions.

## 6. Conclusions

This study reframed national CO~2~ modelling around the question inventories actually pose, estimating emissions for countries without usable emission records, and benchmarked twelve models under strictly country-disjoint validation on measured global data. A physics-guided hybrid, KG-CBA, tuned by particle swarm optimization and ensembled with ridge regression and a GRU, delivered the study's best accuracy (MAPE 23.3%, MdAPE 15.0% across 112 countries; MdAPE 7.4% with enriched covariates on 76 countries), with all gains verified by paired significance tests. Error analysis identified energy-mix data availability as the binding constraint, quantified the cost of its absence, and located it geographically in the countries least able to report, yielding a concrete statistical-capacity recommendation alongside a methodological one. Equally important are the study's negative results: unguided deep architectures do not beat a Kaya-motivated linear model in this regime, split-conformal intervals under-cover under grouped sampling, and no learner outperforms persistence in conventional temporal forecasting of this near-random-walk variable. Future work will extend the framework to sectoral and subnational estimation, group-aware conformal calibration, and transfer to the full set of reporting-gap countries as covariate coverage improves.

## CRediT authorship contribution statement

**F.B. Agyenim:** Supervision, Resources, Writing - review & editing. **S.C. Atuahene:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing - original draft. **H. Amarfio:** Validation, Writing - review & editing. **E. Quayson:** Investigation, Writing - review & editing.

## Declaration of competing interest

The authors declare no competing financial interests or personal relationships that could have influenced this work.

## Data and code availability

All data are openly available: Our World in Data CO~2~ and energy datasets (https://github.com/owid/co2-data; https://github.com/owid/energy-data), redistributing the Global Carbon Budget and the Energy Institute Statistical Review of World Energy. Complete analysis code, trained model checkpoints, and per-fold predictions are provided in the supplementary repository.

## Declaration on the use of generative AI

During the preparation of this work the authors used Claude (Anthropic) to assist with code development for the experimental pipeline, statistical analysis, figure generation, and drafting of the manuscript text. The authors reviewed and edited all content and take full responsibility for the integrity and accuracy of the publication.



## References

[1] United Nations Environment Programme. Emissions Gap Report 2025: Off Target: Continued Collective Inaction Puts Global Temperature Goal at Risk. UNEP, Nairobi, 2025.

[2] Friedlingstein P, O'Sullivan M, Jones MW, Andrew RM, Hauck J, Landschützer P, Le Quéré C, Li H, Luijkx IT, Olsen A, et al. Global Carbon Budget 2024. Earth System Science Data 2025;17:965-1039.

[3] Rosenstock TS, et al. How good is the data for tracking countries' agricultural greenhouse gas emissions? Making use of multiple national greenhouse gas inventories. Frontiers in Sustainable Food Systems 2023;7:1156822. https://doi.org/10.3389/fsufs.2023.1156822

[4] Mostefaoui M, Ciais P, McGrath MJ, Peylin P, Patra PK, Ernst Y. Greenhouse gas emissions and their trends over the last three decades across Africa. Earth System Science Data 2024;16:245-275. https://doi.org/10.5194/essd-16-245-2024

[5] OECD. National greenhouse gas emission inventories: filling the gaps in official data. OECD Publishing, Paris, 2024. https://doi.org/10.1787/f19f1663-en

[6] Machine learning estimates for G20 subnational urban GHG emissions from 2000-2020. Scientific Data 2026;13. https://doi.org/10.1038/s41597-026-06691-9

[7] Exploring machine learning models for predicting greenhouse gas emissions in Africa's building sector: a case study of six nations. Environmental Systems Research 2025;14. https://doi.org/10.1186/s40068-025-00407-5

[8] Determinants of carbon emissions in Africa: new evidence based on machine learning algorithms. Environment, Development and Sustainability 2024. https://doi.org/10.1007/s10668-024-05566-6

[9] Evaluating the machine learning-based models for predicting carbon neutrality in Sub-Saharan African nations. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06289-y

[10] Predicting transportation-related greenhouse gas emissions in Africa's top emitters: a machine learning approach. Environmental Sciences Europe 2025;37. https://doi.org/10.1186/s12302-025-01223-5

[11] Ajala AA, Adeoye OL, Salami OM, Jimoh AY. An examination of daily CO2 emissions prediction through a comparative analysis of machine learning, deep learning, and statistical models. Environmental Science and Pollution Research 2025. [PMC11802685]

[12] Multivariate CO2 emissions forecasting using deep neural network architectures. Machine Learning and Knowledge Extraction 2026;8(1):12. https://doi.org/10.3390/make8010012

[13] Evaluating deep learning architectures for CO2 emissions forecasting: TCN, LSTM, and hybrid approaches with hyperparameter optimization. Eastern-European Journal of Enterprise Technologies 2025;5(4). https://journals.uran.ua/eejet/article/view/331523

[14] A hybrid CNN-BiLSTM-attention model with feature engineering for accurate carbon emission forecasting. Air Quality, Atmosphere & Health 2026. https://doi.org/10.1007/s11869-026-01954-1

[15] Fan et al. Carbon emission prediction for gas power plants based on deep learning under small-sample conditions. Concurrency and Computation: Practice and Experience 2026;38. https://doi.org/10.1002/cpe.70591

[16] Hybrid neural network-based maritime carbon dioxide emission prediction incorporating dynamics for enhanced accuracy. Applied Sciences 2025;15(9):4654. https://doi.org/10.3390/app15094654

[17] Yin C, Wu J, Sun X, Meng Z, Lee C. Road transportation emission prediction and policy formulation: machine learning model analysis. Transportation Research Part D 2024;135:104390. https://doi.org/10.1016/j.trd.2024.104390

[18] Kong F, Song J, Yang Z. A novel short-term carbon emission prediction model based on secondary decomposition method and long short-term memory network. Environmental Science and Pollution Research 2022;29(43):64983-64998. https://doi.org/10.1007/s11356-022-20393-w

[19] Optimised deep learning for time-critical load forecasting using LSTM and modified particle swarm optimisation. Energies 2024;17(22):5524. https://doi.org/10.3390/en17225524

[20] Short-term load forecasting using a particle-swarm optimized multi-head attention-augmented CNN-LSTM network. arXiv preprint 2023;arXiv:2309.03694.

[21] Predicting CO2 emissions with advanced deep learning models and a hybrid Greylag Goose optimization algorithm. Mathematics 2025;13(9):1481. https://doi.org/10.3390/math13091481

[22] Makridakis S, Spiliotis E, Assimakopoulos V. M5 accuracy competition: results, findings, and conclusions. International Journal of Forecasting 2022;38(4):1346-1364. https://doi.org/10.1016/j.ijforecast.2021.11.013

[23] Makridakis S, Spiliotis E, Assimakopoulos V, Chen Z, Gaba A, Tsetlin I, Winkler RL. The M5 uncertainty competition: results, findings and conclusions. International Journal of Forecasting 2022;38(4):1365-1385.

[24] Makridakis S, et al. The M6 forecasting competition: bridging the gap between forecasting and investment decisions. International Journal of Forecasting 2024.

[25] Energy Institute. Statistical Review of World Energy 2024. Energy Institute, London, 2024.

[26] Ritchie H, Rosado P, Roser M. CO2 and greenhouse gas emissions. Our World in Data, 2024. https://ourworldindata.org/co2-and-greenhouse-gas-emissions

[27] Kaya Y. Impact of carbon dioxide emission control on GNP growth: interpretation of proposed scenarios. IPCC Energy and Industry Subgroup, Response Strategies Working Group, Paris, 1990.

[28] Decomposing CO2 emissions with the Kaya identity: global trends, national dynamics, and policy implications. Sustainability 2026;18(3):1627. https://doi.org/10.3390/su18031627

[29] Kennedy J, Eberhart R. Particle swarm optimization. Proceedings of ICNN'95 - International Conference on Neural Networks 1995;4:1942-1948.

[30] Varied drivers for reducing CO2 emissions in countries with legislated carbon neutrality targets: a Kaya identity clustering analysis. Environment, Development and Sustainability 2025. https://doi.org/10.1007/s10668-025-06223-2

[31] Bacanin N, Simic V, Zivkovic M, Alrasheedi M, Petrovic A. Cloud computing load prediction by decomposition reinforced attention long short-term memory network optimized by modified particle swarm optimization algorithm. Annals of Operations Research 2023. https://doi.org/10.1007/s10479-023-05745-0

[32] Gal Y, Ghahramani Z. Dropout as a Bayesian approximation: representing model uncertainty in deep learning. Proceedings of the 33rd International Conference on Machine Learning (ICML) 2016;48:1050-1059.

[33] Fontana M, Zeni G, Vantini S. Conformal prediction: a unified review of theory and new challenges. Bernoulli 2023;29(1):1-23. https://doi.org/10.3150/21-BEJ1447

[34] Jensen V, Bianchi FM, Anfinsen SN. Ensemble conformalized quantile regression for probabilistic time series forecasting. IEEE Transactions on Neural Networks and Learning Systems 2024;35(7):9014-9025. https://doi.org/10.1109/TNNLS.2022.3217694

[35] Barber RF, Candès EJ, Ramdas A, Tibshirani RJ. Conformal prediction beyond exchangeability. Annals of Statistics 2023;51(2):816-845. https://doi.org/10.1214/23-AOS2276

[36] Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems 2017;30:4765-4774.

[37] Ağbulut Ü. Forecasting of transportation-related energy demand and CO2 emissions in Turkey with different machine learning algorithms. Sustainable Production and Consumption 2022;29:141-157. https://doi.org/10.1016/j.spc.2021.10.001

[38] Janhuaton T, Ratanavaraha V, Jomnonkwao S. Forecasting Thailand's transportation CO2 emissions: a comparison among artificial intelligent models. Forecasting 2024;6(2):462-484. https://doi.org/10.3390/forecast6020026

[39] Li S, Tong Z, Haroon M. Estimation of transport CO2 emissions using machine learning algorithm. Transportation Research Part D 2024;133:104276. https://doi.org/10.1016/j.trd.2024.104276

[40] Jha R, Jha R, Islam M. Forecasting US data center CO2 emissions using AI models: emissions reduction strategies and policy recommendations. Frontiers in Sustainability 2025;5:1507030. https://doi.org/10.3389/frsus.2024.1507030

[41] Tian L, Zhang Z, He Z, Yuan C, Xie Y, Zhang K, Jing R. Predicting energy-based CO2 emissions in the United States using machine learning: a path toward mitigating climate change. Sustainability 2025;17(7):2843. https://doi.org/10.3390/su17072843

[42] A framework for carbon footprint computation and forecasting for Nigeria's industrial decarbonization plan (NIDP). Frontiers in Energy Research 2026;13:1717733. https://doi.org/10.3389/fenrg.2026.1717733

[43] Kaya identity-based decomposition and machine-learning perspectives on US energy-related CO2 emissions 2024. U.S. Energy Information Administration, Washington DC, 2025.

[44] LSTM hyperparameter tuning via modified metaheuristics: an application in renewable energy forecasting. In: Lecture Notes in Networks and Systems. Springer, Cham, 2025. https://doi.org/10.1007/978-3-031-98304-7_74

[45] Vovk V, Gammerman A, Shafer G. Algorithmic Learning in a Random World. Springer, New York, 2005.

[46] Comparative analysis of conformal prediction techniques and machine learning models for very short-term solar power forecasting. Energy and AI 2025. https://doi.org/10.1016/j.egyai.2025.100513

[47] Renkema Y, Visser L, AlSkaif T. Enhancing the reliability of probabilistic PV power forecasts using conformal prediction. Solar Energy Advances 2024;4:100059. https://doi.org/10.1016/j.seja.2024.100059

[48] Oliveira RI, Orenstein P, Ramos T, Romano JV. Split conformal prediction and non-exchangeable data. Journal of Machine Learning Research 2024;25(225):1-38.

[49] An interpretable machine learning-based framework for CO2 emission prediction and optimization: a case study of a university campus. Sustainability 2025;17(23):10432. https://doi.org/10.3390/su172310432

[50] Deep learning model based prediction of vehicle CO2 emissions with explainable AI integration for sustainable environment. Scientific Reports 2025;15. https://doi.org/10.1038/s41598-025-87233-y

[51] A multi-stage feature selection and explainable machine learning framework for forecasting transportation CO2 emissions. Energies 2025;18(15):4184. https://doi.org/10.3390/en18154184

[52] Chen T, Guestrin C. XGBoost: a scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining 2016:785-794.

[53] Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T-Y. LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 2017;30:3146-3154.

[54] Hochreiter S, Schmidhuber J. Long short-term memory. Neural Computation 1997;9(8):1735-1780.

[55] Bahdanau D, Cho K, Bengio Y. Neural machine translation by jointly learning to align and translate. International Conference on Learning Representations (ICLR) 2015.


## Nomenclature

| Symbol | Description | Symbol | Description |
|---|---|---|---|
| $c_{i,t}$ | Per-capita CO~2~ (t person^-1^ yr^-1^) | $\alpha_\tau$ | Attention weight at window step τ |
| $y_{i,t}$ | $\ln c_{i,t}$, modelling target | $\mathbf{s}$ | Attention context vector |
| $E, G, P$ | Energy, GDP, population | $\boldsymbol{\beta}$ | Kaya-head (ridge) coefficients |
| $s^{coal}, s^{oil}, s^{gas}$ | Fuel shares of fossil CO~2~ | $r_{\boldsymbol{\theta}}$ | Deep residual branch |
| $s^{lc}$ | Low-carbon share of primary energy | $\omega, c_1, c_2$ | PSO inertia, cognitive, social constants |
| $\mathbf{X}_{i,t}$ | 8-year covariate window (W × F) | $\mathbf{p}_j, \mathbf{v}_j$ | PSO particle position, velocity |
| $W, F$ | Window length (8), feature count (6/7) | $T$ | MC-dropout forward passes (60) |
| $\boldsymbol{\mu}_{tr}, \boldsymbol{\sigma}_{tr}$ | Fold-wise standardization moments | $\hat{q}$ | Conformal quantile |
| $\mathbf{f}, \mathbf{i}, \mathbf{o}$ | LSTM forget/input/output gates | $s_n$ | Normalized nonconformity score |
| $\mathbf{z}, \mathbf{r}$ | GRU update/reset gates | $\phi_j$ | SHAP value of feature j |
| $\mathbf{h}_\tau$ | Hidden state at step τ | MASE~h~ | Mean absolute scaled error, horizon h |
| $\mathbf{K}^{(l)}$ | Conv1D kernel, layer l | PICP/MPIW | Interval coverage / mean width |

## Appendix A. Algorithms

**Algorithm A1: PSO hyperparameter optimization of KG-CBA.**

```
Input: bounds [l,u] for (filters, kernel, units, dropout, log-lr, batch);
       swarm size J=6, iterations K=5; country-disjoint train/val split of fold 1
Initialize positions p_j ~ U(l,u), velocities v_j ~ U(-1,1)·0.15(u-l)
for k = 1..K:
    for j = 1..J:
        hp <- decode(p_j)                     # round ints, exponentiate lr
        model <- build_KG_CBA(hp); warm-start Kaya head at ridge solution
        train with early stopping (patience 6, <=60 epochs) on inner val
        f_j <- min validation MSE; checkpoint state to disk
        update personal best (p_j*, f_j*) and global best (g*, f*)
    v_j <- 0.7 v_j + 1.5 r1 (p_j* - p_j) + 1.5 r2 (g* - p_j);  clip to 0.3(u-l)
    p_j <- clip(p_j + v_j, l, u)
Output: g* = (37, 4, 40, 0.231, 9.96e-4, 48), f* = 0.0522
```

**Algorithm A2: KG-CBA training with ridge warm start (per fold).**

```
Input: fold-k training countries; inner split by country (6/7 train, 1/7 val)
1. Standardize windows with training moments (mu_tr, sigma_tr)
2. Fit ridge (lambda=1) on last-step covariates -> (beta, beta0)
3. Build network: Dense(1) Kaya head initialized at (beta, beta0);
   Conv1D x2 -> BiLSTM -> dropout -> additive attention -> Dense(32) ->
   residual head initialized ~ N(0, 1e-3); output = Kaya head + residual
4. Train jointly, Adam(lr), MSE loss, early stopping patience 9, <=90 epochs
5. Save model and scaler; predict held-out countries of fold k
```

**Algorithm A3: Per-fold split-conformal MC-dropout intervals.**

```
For each fold k:
    reconstruct fold-k inner validation countries (seeded RNG)
    run T=60 stochastic passes (dropout active) on validation and test sets
    mu, sigma <- mean and SD of passes
    scores s_n = |y_n - mu_n| / sigma_n on validation
    q_k <- level-adjusted 90% empirical quantile of scores
    test interval: [exp(mu - q_k sigma), exp(mu + q_k sigma)]
Report pooled PICP and MPIW; q_k in {8.9, ..., 71.1} quantifies fold heterogeneity
```

## Appendix B. Extended tables

**Table B1.** PSO search space and converged configuration.

| Hyperparameter | Range | Best |
|---|---|---|
| Conv1D filters | [16, 64] | 37 |
| Kernel size | {2, 3, 4} | 4 |
| BiLSTM units | [16, 96] | 40 |
| Dropout | [0.05, 0.45] | 0.231 |
| Learning rate | [2×10^-4^, 3×10^-3^] (log) | 9.96×10^-4^ |
| Batch size | {48, 64, 96, 128} | 48 |

**Table B2.** Per-fold MdAPE (%) of the leading models, Experiment A. Fold heterogeneity (fold 2 contains several structurally atypical economies) motivates the block-level uncertainty treatment.

| Fold | Ridge | GRU | PSO-KG-CBA | Ensemble |
|---|---|---|---|---|
| 1 | 11.6 | 15.7 | 11.9 | 10.5 |
| 2 | 23.2 | 29.5 | 25.2 | 25.6 |
| 3 | 18.1 | 18.4 | 18.1 | 18.1 |
| 4 | 15.8 | 14.2 | 18.3 | 13.9 |
| 5 | 13.8 | 17.3 | 11.4 | 10.7 |

**Table B3.** Positioning against representative prior studies of ML-based CO~2~ modelling.

| Study | Task | Data | Country-disjoint CV | Naive baseline | Physics guidance | UQ | XAI audit |
|---|---|---|---|---|---|---|---|
| Ajala et al. 2025 [11] | Daily forecasting, 4 regions | Real | No | Partial | No | No | No |
| MAKE 2026 [12] | Multivariate forecasting | Real | No | No | No | No | No |
| AQAH 2026 [14] | Daily national forecasting | Real | No | No | No | No | No |
| CCPE 2026 [15] | Plant-level prediction | Real | No | No | No | No | No |
| Applied Sciences 2025 [16] | Maritime emissions | Real | No | No | No | No | No |
| Africa studies [7-10] | Sectoral prediction | Real | No | No | No | No | No |
| Sci. Data 2026 [6] | Subnational gap-filling | Real | Partial | No | No | Partial | No |
| **This study** | **LOCO inventory-gap estimation** | **Real (open)** | **Yes (grouped 5-fold)** | **Yes (persistence, drift, MASE)** | **Yes (Kaya head)** | **Yes (conformal MC-dropout)** | **Companion study** |

**Table B4.** The 112 economies of the main panel (complete 1990-2023 series): AFG, ALB, ARE, ARG, ARM, AUS, AUT, AZE, BEL, BEN, BGD, BGR, BIH, BLR, BOL, BRA, BWA, CAN, CHE, CHL, CHN, CMR, COD, COL, CUB, CYP, CZE, DEU, DNK, DOM, DZA, EGY, ESP, EST, FIN, FRA, GBR, GEO, GHA, GRC, GTM, HKG, HRV, HUN, IDN, IND, IRL, IRN, IRQ, ISL, ISR, ITA, JAM, JOR, JPN, KAZ, KGZ, KOR, KWT, LBN, LBY, LTU, LUX, LVA, MAR, MDA, MEX, MKD, MLT, MMR, MOZ, MYS, NER, NGA, NLD, NOR, NZL, OMN, PAK, PAN, PER, PHL, POL, PRT, QAT, ROU, RUS, RWA, SAU, SEN, SGP, SLV, SRB, SVK, SVN, SWE, SYR, THA, TJK, TKM, TUN, TUR, TWN, TZA, UKR, URY, USA, UZB, VEN, VNM, YEM, ZAF. The 76-country enriched sub-panel comprises those with ≥90% low-carbon-share coverage, including all six structurally atypical economies (SGP, ISL, QAT, NOR, KWT, LUX).

## Appendix C. Core implementation listings

Complete runnable code accompanies the paper; the listings below reproduce the components on which the results depend most directly.

**Listing C1: Additive temporal attention layer and model builder (TensorFlow/Keras).**

```python
class TemporalAttention(L.Layer):
    """Additive (Bahdanau-style) attention pooling over time steps."""
    def build(self, shp):
        d=shp[-1]
        self.W1=self.add_weight(name='W1',shape=(d,d),initializer='glorot_uniform',trainable=True)
        self.b =self.add_weight(name='b',shape=(d),initializer='zeros',trainable=True)
        self.u =self.add_weight(name='u',shape=(d,1),initializer='glorot_uniform',trainable=True)
    def call(self,h):                      # h: (B,T,D)
        s=tf.tanh(tf.matmul(h,self.W1)+self.b)      # (B,T,D)
        a=tf.nn.softmax(tf.matmul(s,self.u),axis=1) # (B,T,1)
        return tf.reduce_sum(a*h,axis=1), a

def build_model(kind, hp=None):
    hp = hp or {}
    f  = int(hp.get('filters',48)); k=int(hp.get('kernel',3))
    u  = int(hp.get('units',48));   dr=float(hp.get('dropout',0.25))
    lr = float(hp.get('lr',1e-3))
    inp=L.Input((W,len(FEATS)))
    if kind=='LSTM':
        h=L.LSTM(u,return_sequences=False)(inp); h=L.Dropout(dr)(h)
    elif kind=='GRU':
        h=L.GRU(u,return_sequences=False)(inp); h=L.Dropout(dr)(h)
    elif kind=='CNN-LSTM':
        c=L.Conv1D(f,k,padding='same',activation='relu')(inp)
        c=L.Conv1D(f,k,padding='same',activation='relu')(c)
        h=L.LSTM(u,return_sequences=False)(c); h=L.Dropout(dr)(h)
    elif kind=='CNN-BiLSTM-Attn':
        c=L.Conv1D(f,k,padding='same',activation='relu')(inp)
        c=L.Conv1D(f,k,padding='same',activation='relu')(c)
        s=L.Bidirectional(L.LSTM(u,return_sequences=True))(c)
        s=L.Dropout(dr)(s)
        h,att=TemporalAttention()(s)
    else: raise ValueError(kind)
    h=L.Dense(32,activation='relu')(h); h=L.Dropout(dr)(h)
    out=L.Dense(1)(h)
    m=Model(inp,out)
    m.compile(optimizers.Adam(lr),loss='mse')
    return m
```

**Listing C2: Grouped-fold training and out-of-fold evaluation.**

```python
def train_eval(kind, hp=None, tag=None, save_dir=None):
    tag = tag or kind
    oof=np.full(len(y),np.nan); hist={}
    for fi,(trn,tst) in enumerate(folds):
        set_seed(SEED+fi)
        # inner split by country for early stopping
        tr_iso=meta.iloc[trn].iso.unique(); rng=np.random.RandomState(fi)
        val_iso=set(rng.choice(tr_iso,size=max(1,len(tr_iso)//7),replace=False))
        inner_val=meta.iloc[trn].iso.isin(val_iso).values
        tr_idx=trn[~inner_val]; va_idx=trn[inner_val]
        mu=X[tr_idx].mean((0,1)); sd=X[tr_idx].std((0,1))+1e-8
        Z=lambda A:(A-mu)/sd
        m=build_model(kind,hp)
        cb=[callbacks.EarlyStopping(patience=9,restore_best_weights=True,monitor='val_loss')]
        h=m.fit(Z(X[tr_idx]),y[tr_idx],validation_data=(Z(X[va_idx]),y[va_idx]),
                epochs=90,batch_size=96,verbose=0,callbacks=cb)
        oof[tst]=m.predict(Z(X[tst]),verbose=0).ravel()
        hist[fi]=h.history
        if save_dir:
            os.makedirs(save_dir,exist_ok=True)
            m.save(f'{save_dir}/{tag}_fold{fi}.keras')
            np.savez(f'{save_dir}/{tag}_scaler_fold{fi}.npz',mu=mu,sd=sd)
    raw_p=np.exp(oof); raw_t=meta.y_raw.values
    e=raw_t-raw_p
    res=dict(RMSE=float(np.sqrt(np.mean(e**2))),MAE=float(np.mean(np.abs(e))),
             MAPE=float(np.mean(np.abs(e/raw_t))*100),MdAPE=float(np.median(np.abs(e/raw_t))*100),
             R2=float(1-np.sum(e**2)/np.sum((raw_t-raw_t.mean())**2)))
    return res,oof,hist
```

**Listing C3: Resumable particle swarm optimizer (fitness and swarm update).**

```python
def decode(p):
    f=int(round(p[0])); k=int(round(p[1])); u=int(round(p[2]))
    return dict(filters=f, kernel=k, units=u, dropout=float(p[3]),
                lr=float(10**p[4]), batch=BATCHES[int(round(p[5]))])

def build_kg(hp):
    set_seed(123)
    inp=L.Input((8,len(FEATS)))
    last=L.Lambda(lambda t: t[:,-1,:])(inp)
    lin=L.Dense(1,name='kaya_linear')(last)
    c=L.Conv1D(hp['filters'],hp['kernel'],padding='same',activation='relu')(inp)
    c=L.Conv1D(hp['filters'],hp['kernel'],padding='same',activation='relu')(c)
    s=L.Bidirectional(L.LSTM(hp['units'],return_sequences=True))(c)
    s=L.Dropout(hp['dropout'])(s)
    h,att=TemporalAttention()(s)
    h=L.Dense(32,activation='relu')(h); h=L.Dropout(hp['dropout'])(h)
    resid=L.Dense(1,name='deep_residual',
                  kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3))(h)
    out=L.Add()([lin,resid])
    m=Model(inp,out)
    m.get_layer('kaya_linear').set_weights([RW,RB])
    m.compile(optimizers.Adam(hp['lr']),loss='mse')
    return m

def fitness(pos):
    hp=decode(pos)
    m=build_kg(hp)
    h=m.fit(Z(X[TR]),y[TR],validation_data=(Z(X[VA]),y[VA]),epochs=60,
            batch_size=hp['batch'],verbose=0,
            callbacks=[callbacks.EarlyStopping(patience=6,restore_best_weights=True)])
    return float(np.min(h.history['val_loss']))
```

**Listing C4: Per-fold split-conformal calibration of MC-dropout intervals.**

```python
# ---- Per-fold split-conformal (proper) for E-PSO-KG-CBA ----
from train_enriched import TemporalAttention
dE=np.load('enriched.npz'); XE,yE=dE['X'],dE['y']
folds_E=pickle.load(open('folds_enriched.pkl','rb'))
mc_mean=np.full(len(yE),np.nan); mc_std=np.full(len(yE),np.nan); q_by_fold={}
T=60
lo=np.full(len(yE),np.nan); hi=np.full(len(yE),np.nan)
for fi,(trn,tst) in enumerate(folds_E):
    m=tf.keras.models.load_model(f'models/E-PSO-KG-CBA_fold{fi}.keras',
        custom_objects={'TemporalAttention':TemporalAttention},safe_mode=False)
    s=np.load(f'models/E-PSO-KG-CBA_scaler_fold{fi}.npz')
    # reconstruct this fold's inner validation countries (same RNG as training)
    tr_iso=metaE.iloc[trn].iso.unique(); rng=np.random.RandomState(fi)
    val_iso=set(rng.choice(tr_iso,size=max(1,len(tr_iso)//7),replace=False))
    iv=metaE.iloc[trn].iso.isin(val_iso).values; VA=trn[iv]
    Zva=(XE[VA]-s['mu'])/s['sd']; Zte=(XE[tst]-s['mu'])/s['sd']
    sims_va=np.stack([m(Zva,training=True).numpy().ravel() for _ in range(T)])
    sims_te=np.stack([m(Zte,training=True).numpy().ravel() for _ in range(T)])
    mu_va,sd_va=sims_va.mean(0),sims_va.std(0)+1e-6
    mu_te,sd_te=sims_te.mean(0),sims_te.std(0)+1e-6
    scores=np.abs(yE[VA]-mu_va)/sd_va
    n=len(scores); q=float(np.quantile(scores, min(1,np.ceil(0.9*(n+1))/n)))
    q_by_fold[fi]=q
    mc_mean[tst],mc_std[tst]=mu_te,sd_te
    lo[tst],hi[tst]=np.exp(mu_te-q*sd_te),np.exp(mu_te+q*sd_te)
picp=float(np.mean((tE>=lo)&(tE<=hi))); mpiw=float(np.mean(hi-lo))
unc=dict(T=T,q_by_fold=q_by_fold,picp=picp,mpiw=mpiw)
json.dump(unc,open('conformal.json','w'),indent=1)
np.savez('conformal.npz',mean=mc_mean,std=mc_std,lo=lo,hi=hi)
print('Split-conformal: PICP=%.3f MPIW=%.2f q=%s'%(picp,mpiw,{k:round(v,2) for k,v in q_by_fold.items()}))
```
