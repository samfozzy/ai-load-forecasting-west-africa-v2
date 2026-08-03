const {
  heading1, heading2, para, richPara, eqnBlock, caption, imageParagraph, refItem, simpleTable,
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, PageBreak
} = require('./helpers.js');

const titleBlock = [
  new Paragraph({
    children: [new TextRun({ text: 'FertiGuard-AI: A Unified Explainable Hybrid Artificial Intelligence Framework for Fertilizer Trade Forecasting, Food-Security Vulnerability Assessment, Early-Warning Disruption Detection, and Production-Trade-Use Optimization',
      font: 'Times New Roman', size: 30, bold: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 160 },
  }),
  new Paragraph({
    children: [new TextRun({ text: 'Evidence from a 171-Country FAO Panel with a Ghana-Centred Case Study',
      font: 'Times New Roman', size: 24, italics: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 400 },
  }),
  new Paragraph({
    children: [new TextRun({ text: 'Francis Boateng Agyenim\u00b9, Samiuel C. Atuahene\u00b9, Hilda Amarfio\u00b2, Ekow Quayson\u00b9',
      font: 'Times New Roman', size: 22, bold: true })],
    alignment: AlignmentType.CENTER, spacing: { after: 120 },
  }),
  new Paragraph({
    children: [new TextRun({ text: '\u00b9CSIR, Institute of Industrial Research, East Legon, Accra, Ghana', font: 'Times New Roman', size: 20 })],
    alignment: AlignmentType.CENTER, spacing: { after: 40 },
  }),
  new Paragraph({
    children: [new TextRun({ text: '\u00b2University of Ghana, Legon, Accra, Ghana', font: 'Times New Roman', size: 20 })],
    alignment: AlignmentType.CENTER, spacing: { after: 400 },
  }),
];

const highlightsBlock = [
  heading1('Highlights'),
  ...[
    'FertiGuard-AI: a four-module hybrid AI framework for fertilizer trade forecasting',
    'Nine forecasting techniques benchmarked; hybrids match, not beat, gradient boosting',
    'Entropy-weighted Fertilizer Import Vulnerability Index validated on 2008 crisis',
    'Four-technique disruption early-warning ensemble applied to Ghana\u2019s import series',
    'Linear program quantifies capacity needed for African fertilizer self-sufficiency',
  ].map(t => new Paragraph({
    children: [new TextRun({ text: '\u2022 ' + t, font: 'Times New Roman', size: 22 })],
    spacing: { after: 120, line: 276 },
    indent: { left: 360, hanging: 360 },
  })),
  new Paragraph({ text: '', spacing: { after: 200 } }),
];

const abstractBlock = [
  heading1('Abstract'),
  para('Global fertilizer markets have absorbed a sequence of shocks since 2020 (pandemic-related production disruption, the 2022 Russia-Ukraine war, and persistent price volatility) that have disproportionately exposed import-dependent economies in Sub-Saharan Africa (SSA) to food-security risk. Existing artificial-intelligence applications in this space cluster around two poles: farm-level fertilizer recommendation systems trained on soil and crop data, and macro-financial risk-hedging studies of the 2022 price shock; neither addresses country-level trade-flow forecasting or a validated, data-driven vulnerability index for SSA specifically. This paper proposes FertiGuard-AI, a four-module hybrid AI framework built on the FAOSTAT Fertilizers-by-Product panel (171 countries, 23 products, 6 elements, 2002\u20132017). Module 1 benchmarks nine forecasting techniques, including two custom-built hybrid deep-learning architectures (CNN-BiLSTM-Attention and a stacked LSTM-XGBoost ensemble) and a Takagi-Sugeno ANFIS neuro-fuzzy model implemented from a hand-verified reverse-mode automatic-differentiation engine, within a pooled global-forecasting-model formulation, since each individual country-product series offers only sixteen annual observations. Module 2 constructs a novel entropy-weighted Fertilizer Import Vulnerability Index (FIVI) for a 25-country SSA panel, validated against the independent, out-of-sample signal of an FIVI spike coinciding with the 2008 global food-price crisis. Module 3 (Sentinel) combines four anomaly-detection techniques into an early-warning ensemble for Ghana\u2019s import series. Module 4 (Nexus) formulates a linear program that quantifies, in tonnes, the domestic production capacity four SSA countries would need to build before a 50% import-dependency cap becomes feasible. Results show that gradient-boosted trees statistically match, rather than are beaten by, the proposed deep hybrids (Diebold-Mariano p > 0.27 in all pairwise comparisons), a finding consistent with the broader tabular-data literature and reported transparently rather than suppressed. The framework is offered as a decision-support template for national fertilizer-security monitoring across import-dependent SSA economies.'),
  richPara([
    { text: 'Keywords: ', bold: true },
    { text: 'hybrid artificial intelligence; fertilizer trade forecasting; food security; vulnerability index; Ghana; explainable AI; anomaly detection; linear programming' }
  ]),
  new Paragraph({ children: [new PageBreak()] }),
];

const section1 = [
  heading1('1. Introduction'),
  para('Inorganic fertilizer is the single largest controllable input to cereal yield growth in Sub-Saharan Africa (SSA), and the region remains structurally dependent on imported product: the vast majority of SSA countries have no domestic ammonia, urea, or phosphate manufacturing capacity, and must source nitrogen, phosphorus, and potassium inputs from a small number of exporting countries concentrated in North Africa, the Middle East, Russia, and China. This dependency was exposed sharply between 2020 and 2023, when COVID-19-related production disruption, natural-gas price volatility, and the February 2022 Russian invasion of Ukraine combined to push the Bloomberg Green Markets fertilizer price index to an all-time high in March 2022, surpassing even the previous record set during the 2008 global food-price crisis. The International Fertilizer Development Center estimated that fertilizer consumption in SSA outside South Africa may have fallen by as much as 25% in the 2022 fertilizer year as a direct result, pushing regional consumption back toward levels last seen a decade earlier.'),
  para('Artificial intelligence has been proposed widely as a tool for agricultural resilience in Africa, but the existing literature clusters around two poles that leave a specific, policy-relevant gap unaddressed. The first pole is farm-level: machine-learning systems trained on soil sensor data, weather, and crop type to recommend fertilizer type and dosage to individual farmers. This literature is large, active, and India-heavy, but it operates at the plot level and says nothing about a country\u2019s exposure to a global supply shock. The second pole is macro-financial: a small but growing body of work, catalyzed directly by the 2022 war, applies machine-learning forecasting and hedging models to fertilizer commodity markets, but from the perspective of investors and supply-chain risk managers in developed markets, not from the perspective of an import-dependent government trying to monitor its own exposure. Between these two poles sits an unaddressed problem: country-level, explainable, hybrid-AI forecasting of fertilizer trade flows, coupled to a validated vulnerability index and a decision-support layer for African policymakers. This paper is built to fill that specific gap.'),
  para('We propose FertiGuard-AI, a four-module hybrid artificial-intelligence framework built on the FAOSTAT Fertilizers-by-Product panel: 171 countries, 23 product categories, six trade and production elements, spanning 2002\u20132017. The four modules are designed to work as a pipeline, each consuming the outputs of the one before it:'),
  richPara([{ text: 'Module 1 (Benchmark) ', bold: true }, { text: 'forecasts national fertilizer import quantity one year ahead using a pooled, global panel-forecasting formulation, benchmarking nine techniques spanning classical statistical baselines (persistence, per-country ARIMA), machine-learning ensembles (Random Forest, XGBoost), and three genuinely novel hybrid architectures (a pooled LSTM, a CNN-BiLSTM-Attention network, and a stacked LSTM-XGBoost ensemble), plus a Takagi-Sugeno ANFIS neuro-fuzzy model, all implemented from a hand-built, gradient-checked reverse-mode automatic-differentiation engine rather than a pre-trained library, and validated with Diebold-Mariano statistical significance testing.' }]),
  richPara([{ text: 'Module 2 (FIVI) ', bold: true }, { text: 'constructs a novel, entropy-weighted Fertilizer Import Vulnerability Index for a 25-country SSA panel from five underlying indicators, and demonstrates that the index independently reproduces a vulnerability spike coincident with the 2008 global food-price crisis without that event being encoded anywhere in its construction.' }]),
  richPara([{ text: 'Module 3 (Sentinel) ', bold: true }, { text: 'is an early-warning disruption-detection layer combining four anomaly-detection techniques (Isolation Forest, a robust Hampel/modified-Z statistic, a custom reconstruction-error autoencoder, and CUSUM structural-break detection) applied to Ghana\u2019s national import series.' }]),
  richPara([{ text: 'Module 4 (Nexus) ', bold: true }, { text: 'formulates a linear program over the eleven SSA/North African countries with recorded domestic production capacity, quantifying, in tonnes, the capacity investment each under-producing country would need before a policy target of capping import dependency at 50% of gross supply becomes mathematically feasible.' }]),
  para('The remainder of the paper is organized as follows. Section 2 reviews the relevant literature across five strands and states the gap precisely. Section 3 describes the FAOSTAT panel and a structural property of the data (sixteen annual observations per individual country-product series) that shapes every subsequent methodological choice. Section 4 presents the full methodology and equation set for all four modules. Section 5 reports results. Section 6 discusses the findings, including a result we report without embellishment: the proposed deep hybrid architectures do not statistically outperform strong gradient-boosted baselines on this panel, a finding consistent with, rather than contradicting, the broader tabular-data literature. Section 7 states limitations candidly. Section 8 concludes.'),
];

module.exports = { titleBlock, highlightsBlock, abstractBlock, section1 };
