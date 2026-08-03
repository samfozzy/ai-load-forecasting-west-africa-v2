const { heading1, heading2, para, richPara, caption, imageParagraph, simpleTable } = require('./helpers.js');
const path = require('path');
const D = __dirname;

const table1 = simpleTable(
  ['Rank','Model','RMSE (t)','MAE (t)','MAPE (%)','R\u00b2'],
  [
    ['1','XGBoost','651,449','228,218','51.8','0.971'],
    ['2','Random Forest','651,741','237,749','46.4','0.971'],
    ['3','LSTM-XGBoost (stacked hybrid)','690,632','233,986','49.9','0.968'],
    ['4','Persistence (naive)','714,656','224,018','45.6','0.966'],
    ['5','ARIMA(1,1,0), per-country','747,185','221,748','43.2','0.962'],
    ['6','Ridge Regression','839,742','309,133','58.5','0.953'],
    ['7','LSTM (pooled)','1,192,353','444,669','63.0','0.904'],
    ['8','CNN-BiLSTM-Attention','1,234,745','404,060','53.7','0.898'],
    ['9','ANFIS (neuro-fuzzy hybrid)','1,843,694','730,569','79.5','0.772'],
  ],
  [700,3300,1500,1500,1400,950]
);

const table2 = simpleTable(
  ['Country','Current import share (%)','Scenario B feasible?','Capacity gap (t)'],
  [
    ['Malawi','100.0','No','111,261'],
    ['Sudan','100.0','No','85,862'],
    ['Cameroon','100.0','No','67,789'],
    ['Mali','83.8','No','36,316'],
    ['Nigeria','29.5','Yes','N/A'],
    ['Togo','12.8','Yes','N/A'],
    ['Senegal','10.6','Yes','N/A'],
    ['Tunisia','7.0','Yes','N/A'],
    ['Egypt','5.3','Yes','N/A'],
  ],
  [2200,2600,2200,2350]
);

const section5 = [
  heading1('5. Results'),
  heading2('5.1 Module 1 (Benchmark)'),
  para('Table 1 reports out-of-sample performance for all nine techniques on the 2015\u20132017 test set (n = 495 country-year observations).'),
  caption('Table 1. Module 1 test-set performance, ranked by RMSE.'),
  table1,
  para(''),
  imageParagraph(path.join(D,'fig02_model_comparison.png'), 570, 259),
  caption('Figure 4. Module 1 nine-technique comparison, test-set RMSE and MAPE.'),
  imageParagraph(path.join(D,'fig03_actual_vs_predicted.png'), 570, 251),
  caption('Figure 5. Predicted vs. actual test-set import quantities (log-log axes), XGBoost and Random Forest.'),
  para('Figure 4 presents these results graphically, and Figure 5 shows predicted-versus-actual scatter (log-log axes) for the two leading models, XGBoost and Random Forest, illustrating that both track the heavy-tailed distribution of national import volumes, from small island economies to India- and Brazil-scale importers, with reasonable fidelity across six orders of magnitude, with the largest proportional errors concentrated among the smallest-volume importers.'),
  para('Diebold-Mariano tests (Equation 14) between the leading pairs return: XGBoost vs. Random Forest, DM = \u22120.003 (p = 0.997); XGBoost vs. LSTM-XGBoost stacked hybrid, DM = \u22121.016 (p = 0.310); XGBoost vs. Persistence, DM = \u22120.695 (p = 0.487); Random Forest vs. Persistence, DM = \u22121.099 (p = 0.272). None of these differences are statistically significant at the 5% level. We discuss the interpretation of this finding in Section 6.1.'),
  imageParagraph(path.join(D,'fig08_feature_importance.png'), 490, 324),
  caption('Figure 6. XGBoost relative feature importance. The three own-lag and country-mean-import features together account for over 60% of total importance, consistent with the pooled global-forecasting-model design (Section 4.1).'),
  imageParagraph(path.join(D,'fig09_training_curves.png'), 570, 239),
  caption('Figure 7. Real training-loss convergence curves for the pooled LSTM and CNN-BiLSTM-Attention models, captured directly from the custom autodiff engine\u2019s gradient-descent training loop (train vs. validation MSE on the log-transformed target).'),
  imageParagraph(path.join(D,'fig12_residuals_histogram.png'), 450, 278),
  caption('Figure 8. XGBoost residual distribution on the test set. A small positive mean bias (+123,797 t) indicates a mild tendency to under-predict for the largest importers, consistent with the log-transform compressing, but not eliminating, the heavy right tail.'),

  heading2('5.2 Module 2 (FIVI)'),
  para('The entropy weighting procedure (Equation 19) assigns the following weights across the five vulnerability-oriented indicators: Unit-Value Volatility 32.3%, Trade Balance Exposure 21.3%, inverse Self-Sufficiency Ratio 21.2%, Use-Growth Pressure 12.8%, and Import Dependency Ratio 12.4%, indicating that price volatility exposure, rather than raw import share, contributes the largest share of measured cross-country variation in vulnerability.'),
  imageParagraph(path.join(D,'fig04_ghana_fivi_trend.png'), 570, 296),
  caption('Figure 9. Ghana\u2019s FIVI trajectory, 2002\u20132017, vs. the interquartile range of net-importer SSA peers.'),
  imageParagraph(path.join(D,'fig05_fivi_2017_ranking.png'), 420, 390),
  caption('Figure 10. FIVI cross-country ranking, 2017.'),
  imageParagraph(path.join(D,'fig10_fivi_correlation.png'), 400, 336),
  caption('Figure 11. Pearson correlation matrix across the five FIVI sub-indicators. The strong InvSSR\u2013TBE correlation (r = 0.78) indicates that countries with low self-sufficiency also carry high net trade-cost exposure: two conceptually distinct indicators capturing a shared underlying structural vulnerability, while the remaining indicator pairs are only weakly correlated, supporting their inclusion as largely independent information sources in the entropy-weighted composite (Equation 19).'),
  para('Figure 9 plots Ghana\u2019s FIVI trajectory, 2002\u20132017, against the interquartile range of net-importer SSA peers. Ghana\u2019s index rises independently through 2007\u20132008, coincident with the global food/fertilizer price crisis described in Section 2.6, a pattern the index reproduces without that event being encoded anywhere in its construction, which we treat as an out-of-sample face-validity check on the index rather than a designed-in result. Figure 10 ranks all panel countries by FIVI in the final observed year (2017): among the 17 SSA countries classified as net importers (mean self-sufficiency ratio below 0.3 across the panel), Ghana places 10th: more vulnerable than Ethiopia, Sudan, and Kenya (the three highest) and less vulnerable than Zambia, Malawi, and Zimbabwe (ranks 7\u20139). Major North African net-exporters (Morocco, Tunisia) and countries with substantial domestic blending capacity (Nigeria, Egypt, Senegal) register systematically lower FIVI values, reflecting the index\u2019s scope boundary for producer economies (Section 7).'),

  heading2('5.3 Module 3 (Sentinel)'),
  imageParagraph(path.join(D,'fig06_sentinel_ghana.png'), 570, 413),
  caption('Figure 12. Sentinel composite disruption-alert score, Ghana, 2003\u20132017, with 4-technique agreement count and raw Import-Value YoY growth.'),
  para('Figure 12 presents the composite four-technique alert score for Ghana, 2003\u20132017, alongside raw Import Value year-on-year growth. The ensemble\u2019s four constituent techniques (Equations 21\u201324) do not always agree, and we treat that disagreement as informative: the 2004\u20132005 reporting collapse-and-rebound (Section 3.2) is flagged by two of four techniques in 2004 and three of four in 2005 (Isolation Forest, Hampel, and the autoencoder concur in 2005), while CUSUM, designed to detect sustained regime shifts rather than transient single-year spikes, stays silent throughout this episode, since the anomaly is a one-year point event rather than a persistent mean shift. The onset of the 2008 price shock is captured partially: the Hampel statistic flags 2007 (the year Import Value growth first accelerated to 88%), while the composite alert score for 2008 itself remains moderate and no technique flags it outright, since growth-rate-based features respond to the change in trend rather than to a sustained elevated level. No further disruption is registered for the remainder of the observed window (2009\u20132017).'),

  heading2('5.4 Module 4 (Nexus)'),
  para('Table 2 and Figure 13 report the capacity-gap analysis across the eleven countries with recorded production. Five countries (Nigeria, Togo, Senegal, Tunisia, Egypt) already operate below the 50% import-dependency policy threshold, so Scenarios A and B are numerically identical for them. Four countries (Malawi, Sudan, Cameroon, and Mali) currently source effectively all (Malawi, Sudan, Cameroon: 100%) or the substantial majority (Mali: 84%) of apparent consumption from imports, and Scenario B is mathematically infeasible under their current production ceilings; the shortfall, quantified in Equation (26)\u2019s feasibility condition, ranges from roughly 36,000 tonnes (Mali) to 111,000 tonnes (Malawi) of additional production capacity that would need to come online before the resilience target is achievable at all.'),
  caption('Table 2. Module 4 capacity-gap summary.'),
  table2,
  para(''),
  imageParagraph(path.join(D,'fig07_nexus_capacity_gap.png'), 570, 269),
  caption('Figure 13. Module 4 production-capacity gap analysis, African producer countries.'),
];

module.exports = { section5 };
