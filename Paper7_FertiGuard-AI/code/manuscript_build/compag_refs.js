// Structured reference data. Each author given as "Surname, I.I." already formatted.
// fmt() builds the Elsevier author-date "elsarticle-harv" style string:
// Surname, I., Surname2, I2., Year. Title in sentence case. Journal Vol, pages.
const refs = [
{a:["Gur, Y.E."], y:2024, t:"Development and application of machine learning models in US consumer price index forecasting: analysis of a hybrid approach", j:"Data Science in Finance and Economics", v:"4(4)", p:"469\u2013513"},
{a:["Oukhouya, H.","Kadiri, H.","El Himdi, K.","Guerbaz, R."], y:2024, t:"Forecasting international stock market trends: XGBoost, LSTM, LSTM-XGBoost, and backtesting XGBoost models", j:"Statistics, Optimization & Information Computing", v:"12", p:"200\u2013209"},
{a:["Al-Jamimi, H.A.","BinMakhashen, G.M.","Worku, M.Y.","Hassan, M.A."], y:2023, t:"Advancements in household load forecasting: deep learning model with hyperparameter optimization", j:"Electronics", v:"12(23)", p:"4909"},
{a:["Shi, X.","et al."], y:2023, t:"Short-term load forecasting based on CNN-BiLSTM with Bayesian optimization and attention mechanism", j:"Concurrency and Computation: Practice and Experience", v:"35(24)", p:"e7726"},
{a:["Fu, Y.","Sun, S.","Liu, J.","Xu, W.","Shao, M.","Fan, X.","Lv, J.","Feng, X.","Tang, K."], y:2025, t:"Integrating multi-source data for aviation noise prediction: a hybrid CNN-BiLSTM-attention model approach", j:"Sensors", v:"25(16)", p:"5085"},
{a:["Sathi, K.A.","Hosain, M.K.","Hossain, M.A.","Kouzani, A.Z."], y:2023, t:"Attention-assisted hybrid 1D CNN-BiLSTM model for predicting electric field induced by transcranial magnetic stimulation coil", j:"Scientific Reports", v:"13", p:"2569"},
{a:["Oladipo, S.","Sun, Y.","Adeleke, O."], y:2023, t:"An improved particle swarm optimization and adaptive neuro-fuzzy inference system for predicting the energy consumption of university residence", j:"International Transactions on Electrical Energy Systems", v:"2023", p:"8508800"},
{a:["Hewamalage, H.","Bergmeir, C.","Bandara, K."], y:2022, t:"Global models for time series forecasting: a simulation study", j:"Pattern Recognition", v:"124", p:"108441"},
{a:["Montero-Manso, P.","Hyndman, R.J."], y:2021, t:"Principles and algorithms for forecasting groups of time series: locality and globality", j:"International Journal of Forecasting", v:"37(4)", p:"1632\u20131653"},
{a:["Lovaglio, P.G."], y:2025, t:"Cross-learning with panel data modeling for stacking and forecast time series employment in Europe", j:"Journal of Forecasting", v:"", p:""},
{a:["Bandara, K.","Godahewa, R.","et al."], y:2022, t:"SETAR-tree: a novel and accurate tree algorithm for global time series forecasting", j:"arXiv preprint arXiv:2211.08661", v:"", p:""},
{a:["Makridakis, S.","Spiliotis, E.","Assimakopoulos, V."], y:2022, t:"M5 accuracy competition: results, findings, and conclusions", j:"International Journal of Forecasting", v:"38(4)", p:"1346\u20131364"},
{a:["Grinsztajn, L.","Oyallon, E.","Varoquaux, G."], y:2022, t:"Why do tree-based models still outperform deep learning on tabular data?", j:"arXiv preprint arXiv:2207.08815", v:"", p:""},
{a:["Shwartz-Ziv, R.","Armon, A."], y:2022, t:"Tabular data: deep learning is not all you need", j:"Information Fusion", v:"81", p:"84\u201390"},
{a:["McElfresh, D.","et al."], y:2023, t:"When do neural nets outperform boosted trees on tabular data?", j:"Advances in Neural Information Processing Systems (NeurIPS)", v:"36", p:""},
{a:["Huang, X.","Marques-Silva, J."], y:2024, t:"On the failings of Shapley values for explainability", j:"International Journal of Approximate Reasoning", v:"171", p:"109112"},
{a:["Letoffe, O.","Huang, X.","Asher, N.","Marques-Silva, J."], y:2024, t:"From SHAP scores to feature importance scores", j:"arXiv preprint arXiv:2405.11766", v:"", p:""},
{a:["Chaddad, A.","Peng, J.","Xu, J.","Bouridane, A."], y:2023, t:"Survey of explainable AI techniques in healthcare", j:"Sensors", v:"23(2)", p:"634"},
{a:["Salih, A.M.","Raisi-Estabragh, Z.","Boscolo Galazzo, I.","Radeva, P.","Petersen, S.E.","Lekadir, K.","Menegaz, G."], y:2024, t:"A perspective on explainable artificial intelligence methods: SHAP and LIME", j:"Advanced Intelligent Systems", v:"", p:"2400304"},
{a:["Almansoori, A.","Telek, M."], y:2023, t:"Anomaly detection using combination of autoencoder and isolation forest", j:"Proceedings, 1st Workshop on Intelligent Infocommunication Networks, Systems and Services (WINS)", v:"", p:"25\u201330"},
{a:["Vafaei Sadr, A.","Bassett, B.A.","Kunz, M."], y:2023, t:"A flexible framework for anomaly detection via dimensionality reduction", j:"Neural Computing and Applications", v:"35(2)", p:"1157\u20131167"},
{a:["Grant","Satchell, S."], y:2026, t:"Evaluating forecasts at multiple horizons: an extension of the Diebold\u2013Mariano approach", j:"Journal of Forecasting", v:"45(5)", p:"2379\u20132392"},
{a:["Xu, Y.","Wang, Z.X.","Dong, W.J.","Chou, J.M."], y:2024, t:"Constructing a composite index to evaluate multidimensional variations in food security over different regions", j:"Ambio", v:"", p:""},
{a:["Xu, Y.","Chou, J.M.","Wang, Z.X.","Dong, W.J."], y:2023, t:"Predicting the potential impact of emergency on global grain security: a case of the Russia\u2013Ukraine conflict", j:"Foods", v:"12(13)", p:"2557"},
{a:["IFPRI/Food Security Portal"], y:2024, t:"The Russia-Ukraine war after a year: impacts on fertilizer production, prices, and trade flows", j:"IFPRI Blog", v:"", p:""},
{a:["IFPRI"], y:2024, t:"Global fertilizer trade 2021\u20132023: what happened after war-related price spikes", j:"IFPRI Blog", v:"", p:""},
{a:["Shahini, E.","Skura, E.","Sallaku, F.","Shahini, S."], y:2022, t:"The supply shock in organic fertilizers for agriculture caused by the effect of Russia-Ukraine war", j:"Naukovi Horyzonty", v:"25(2)", p:"97\u2013103"},
{a:["Wineman, A.","Mwakiwa, E.","Agyei-Holmes, A.","Fall, M.G.","Kirimi, L.","Mpenda, Z.","Mutandwa, E.","Ogunbayo, I.","Tschirley, D."], y:2025, t:"Price shocks and associated policy responses stemming from the Russia-Ukraine War and other global crises: evidence from six African countries", j:"Global Food Security", v:"44", p:"100367"},
{a:["Mittal, V.K."], y:2025, t:"Russia-Ukraine war: a quantitative analysis of global fertilizer supply chains & investment opportunities", j:"Authorea Preprints", v:"", p:""},
{a:["Jinbaani, A.N.","Wale, E."], y:2023, t:"How does participation in Ghana's fertilizer subsidy program (GFSP) affect the adoption of sustainable intensification practices (SIPs) and gross farm inputs?", j:"Cogent Food & Agriculture", v:"9(1)", p:"2180047"},
{a:["AfricaFertilizer/IFDC"], y:2024, t:"Highlights of the Ghana 2024 Fertilizer Technical Working Group", j:"IFDC Report", v:"", p:""},
{a:["USAID Feed the Future Ghana Policy LINK"], y:2024, t:"Operationalise fertiliser expansion programme to boost agriculture", j:"Policy LINK Report", v:"", p:""},
{a:["Development Gateway (IREX)"], y:2024, t:"The evolution of Ghana's fertilizer sector, from subsidies to crop specifics", j:"Development Gateway Blog", v:"", p:""},
{a:["Ahmad, A.","Liew, A.X.W.","Venturini, F.","Kalogeras, A.","Candiani, A.","Di Benedetto, G.","Ajibola, S.","Cartujo, P.","Romero, P.","Lykoudi, A.","De Grandis, M.M.","Xouris, C.","Lo Bianco, R.","Doddy, I.","Elegbede, I.","D'Urso Labate, G.F.","Garc\u00eda del Moral, L.F.","Martos, V."], y:2024, t:"AI can empower agriculture for global food security: challenges and prospects in developing nations", j:"Frontiers in Artificial Intelligence", v:"7", p:"1328530"},
{a:["AI4AFS Network authors"], y:2024, t:"Enhancing Africa's agriculture and food systems through responsible and gender inclusive AI innovation: insights from AI4AFS network", j:"Frontiers in Artificial Intelligence", v:"", p:""},
{a:["Azab, A.","et al."], y:2023, t:"A bi-objective mixed-integer linear programming model for a sustainable agro-food supply chain with product perishability and environmental considerations", j:"Logistics", v:"7(3)", p:"46"},
{a:["Liang, X."], y:2023, t:"Linear programming approach in agricultural production-land allocation", j:"Proceedings of the 6th International Conference on Economic Management and Green Development", v:"", p:"681\u2013690"},
{a:["Bukar, H.","Abdullahi, N.","Bulus, I.","Awwalu, H.B."], y:2025, t:"A systematic review of optimal resource allocation techniques in agriculture", j:"Agricultural Systems", v:"178", p:"102685"},
{a:["Alotaibi, A.","Nadeem, F."], y:2021, t:"A review of applications of linear programming to optimize agricultural solutions", j:"International Journal of Information Engineering and Electronic Business", v:"", p:""},
{a:["FAO"], y:2025, t:"FAOSTAT domain: Fertilizers by Product, methodological note, release July 2025", j:"FAO", v:"", p:""},
{a:["FAO"], y:2023, t:"The State of Food Security and Nutrition in the World 2023: food security and nutrition indicators", j:"FAO", v:"", p:""},
{a:["Coello, F.","Decorte, T.","Janssens, I.","Mortier, S.","Sardans, J.","Pe\u00f1uelas, J.","Verdonck, T."], y:2025, t:"Global crop-specific fertilization dataset from 1961\u20132019", j:"Scientific Data", v:"12(1)", p:"40"},
{a:["Sharma, P.K.","Kumar, D.","Singh, S.","Gupta, S."], y:2026, t:"Hybrid ML forecasting model for fertilizer and crop yield", j:"Recent Advances in Computational Methods in Science and Technology (CRC Press)", v:"", p:"573\u2013581"},
{a:["Kavitha, K.","Sajeev, R."], y:2025, t:"Advancements in agricultural materials: machine learning models for precision fertilizer prediction", j:"Materials Informatics for Sustainable Agriculture (Springer)", v:"", p:""},
{a:["FAO"], y:2026, t:"GIEWS: Global Information and Early Warning System on Food and Agriculture: Crop Prospects and Food Situation No. 2, July 2026", j:"FAO", v:"", p:""},
{a:["Sarr, A.B.","Sultan, B."], y:2023, t:"Predicting crop yields in Senegal using machine learning methods", j:"International Journal of Climatology", v:"43(4)", p:"1817\u20131838"},
{a:["Cedric, L.S.","Adoni, W.Y.H.","Aworka, R.","Zoueu, J.T.","Mutombo, F.K.","Kimpolo, C.L.M."], y:2022, t:"Crops yield prediction based on machine learning models: case of West African countries", j:"Smart Agricultural Technology", v:"2", p:"100049"},
{a:["Nyasulu, C.","Diattara, A.","Traore, A.","Deme, A.","Ba, C."], y:2022, t:"Towards resilient agriculture to hostile climate change in the Sahel region: a case study of machine learning-based weather prediction in Senegal", j:"Agriculture", v:"12(9)", p:"1473"},
{a:["Razavi, M.A.","Nejadhashemi, A.P.","Majidi, B.","Razavi, H.S.","Kpodo, J.","Eeswaran, R.","Ciampitti, I.","Vara Prasad, P.V."], y:2024, t:"Enhancing crop yield prediction in Senegal using advanced machine learning techniques and synthetic data", j:"Artificial Intelligence in Agriculture", v:"14", p:"99\u2013114"},
{a:["Halder, K.","Ewert, F.","Ghosh, A.","Muduchuru, K.","Sweet, L.","Elshawi, R.","Timko, J.","Zheng, W.","Alsafadi, K.","Zhao, G.","Maerker, M.","Singh, M.","Guoging, L.","Gaiser, T.","Behrend, D.","Shi, Y.","Han, L.","Ryo, M.","Srivastava, A.K."], y:2025, t:"High-resolution maize yield mapping across Africa using earth observation and machine learning, deep learning, and foundation model", j:"Computers and Electronics in Agriculture (in press)", v:"", p:""},
];

function surnameKey(r) {
  const first = r.a[0];
  return first.split(',')[0].trim().toLowerCase();
}

function fmtAuthors(a) {
  return a.join(', ') + (a[a.length-1].endsWith('.') || a[a.length-1].endsWith('authors') || a[a.length-1].includes('Network') || a[a.length-1].includes('IFPRI') || a[a.length-1].includes('FAO') || a[a.length-1].includes('AfricaFertilizer') || a[a.length-1].includes('USAID') || a[a.length-1].includes('Development Gateway') ? '' : ',');
}

function fmt(r) {
  let s = fmtAuthors(r.a) + `, ${r.y}. ${r.t}. `;
  s += r.j;
  if (r.v) s += ` ${r.v}`;
  if (r.p) s += (r.v ? ', ' : ' ') + r.p;
  s += '.';
  return s;
}

const sorted = [...refs].sort((x,y) => {
  const k = surnameKey(x).localeCompare(surnameKey(y));
  return k !== 0 ? k : x.y - y.y;
});
sorted.forEach((r,i) => console.log(`${i+1}. ${fmt(r)}`));

module.exports = { refs, fmt, surnameKey, sorted };
