# AI + Load Forecasting — Publication Pipeline
**Author:** Dr. Samiuel C. Atuahene, CSIR – Institute of Industrial Research (CSIR-IIR), Ghana
**Goal:** 4+ SCI-indexed high-impact journal publications
**Last updated:** 17 July 2026

---

## Sequencing logic

Papers are ordered by (a) how ready the underlying case-study data/config already is, (b) novelty ceiling, and (c) whether the paper deliberately sets up the next one (self-citing research program > 5 disconnected papers).

**Author line (confirmed, applies to all 5 papers unless stated otherwise):** Francis Boateng Agyenim¹, Samiuel C. Atuahene¹, Hilda Amarfio², Ekow Quayson¹ — ¹CSIR-IIR, East Legon, Accra, Ghana; ²University of Ghana, Legon, Accra, Ghana.

## Pipeline

| # | Working Title | Core AI Method | Case Study / Data Anchor | Target Journal (confirmed/ranked) | Data Strategy | Status |
|---|---|---|---|---|---|---|
| 1 | Explainable Net-Load Forecasting under High Solar PV + BESS Penetration | Temporal Fusion Transformer + SHAP/attention explainability | VRA Pwalugu PV+BESS (50 MWp / 15 MW-25 MWh), Upper East Region | **Renewable and Sustainable Energy Reviews** (IF 16.3), confirmed lead | Recalibrated twice against real project documents (PVsyst report, Schedule of Guaranteed Technical Characteristics, Comprehensive Design Description, all reviewed July 2026). Final generation figure is doubly corroborated by two independent primary documents, about 19% below an earlier narrative-based estimate, and an intermediate "duck curve" finding was withdrawn since the corrected generation level no longer produces it. All of this is documented transparently inside the manuscript itself. | **Complete draft, all 9 sections, 49 references, docx finalized** |
| 2 | Uncertainty-Quantified Probabilistic Forecasting for Optimal BESS Sizing & Dispatch | Bayesian deep learning / quantile regression + optimization | Same Pwalugu case study, extended | *Journal of Energy Storage*, *IJEPES*, *IEEE Trans. Sustainable Energy* | Extends Paper 1's synthetic dataset + adds dispatch optimization layer | Not started |
| 3 | Physics-Informed Graph Neural Network for Agrivoltaic Load Forecasting | GNN + physics-informed constraints | PINSGH/CSIR Niger Integrated Greenhouse, Solar & Irrigation Programme (2,800 acres, ~400 MW) | *Applied Energy*, *Computers and Electronics in Agriculture*, *Energy* | Purpose-built synthetic dataset (irrigation scheduling physics + greenhouse thermal load physics) — facility not yet operational | Not started |
| 4 | Zero-/Few-Shot Load Forecasting with Time-Series Foundation Models for Data-Scarce Grids | Fine-tuned TSFM (Chronos/TimesFM/Time-LLM) vs. meta-learning baselines | Ghana national grid (ECG/GRIDCo) | *Applied Energy*, *IEEE Trans. Sustainable Energy*, *Energy and AI* | **Needs real or public Ghana load history** — see note below | Not started — blocked on data |
| 5 | Federated Learning for Privacy-Preserving Multi-Utility Load Forecasting | FedAvg/FedProx + LSTM/TFT | Simulated regional partitions (ECG / NEDCo / neighbouring West African utility) | *IEEE Trans. Smart Grid*, *IJEPES*, *Expert Systems with Applications* | Simulated multi-client partitioning of available data | Not started |

## Data strategy — action items
- [ ] Locate/request any EIA reports, single-line diagrams, or capacity-factor studies you hold from Pwalugu bid work → strengthens Paper 1 & 2 case-study sections with real numbers
- [ ] Identify any historical ECG/GRIDCo load data you can access (even aggregate/public) → unlocks Paper 4 as a *real* rather than simulated case study
- [ ] Confirm PINSGH Niger programme design parameters (irrigation zone layout, pump schedule, greenhouse thermal specs) → grounds Paper 3's synthetic dataset in real engineering assumptions rather than generic literature values

## Cross-paper hygiene
To avoid any reviewer flag of overlap/self-plagiarism across the 5 submissions: each paper uses a **methodologically distinct model family** (TFT+XAI / Bayesian-probabilistic / GNN+physics-informed / foundation models / federated learning) and a **distinct case study**, even where 1↔2 and share the Pwalugu configuration. Standard practice — just needs each paper's contribution statement to be explicit about what's new relative to the others (I'll draft these deliberately).
