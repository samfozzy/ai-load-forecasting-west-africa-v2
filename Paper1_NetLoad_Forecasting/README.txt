PWALUGU NET-LOAD FORECASTING PAPER - PROJECT ARCHIVE
Paper 1 of 5 in the AI + Load Forecasting publication pipeline
Packaged 19 July 2026 (all project source documents reviewed and incorporated)

FOLDER CONTENTS

manuscript/
  Pwalugu_NetLoad_Forecasting_Paper.docx
    THE CURRENT, CORRECT MANUSCRIPT. Calibrated against and cross-corroborated
    by three independent primary project documents (PVsyst simulation report,
    Schedule of Guaranteed Technical Characteristics, Comprehensive Design
    Description). 49 references, all equations, all five figures embedded,
    clean prose. This is the one to send to co-authors and eventually submit
    to Renewable and Sustainable Energy Reviews.

  Paper1_Working_Draft_With_Notes.md
    An earlier working draft, marked SUPERSEDED at the top of the file.
    Kept only for its record of the drafting process. Do not use its numbers.

  00_Publication_Roadmap.md
    Tracks all 5 papers in the pipeline, target journals, and status.

figures/
  Five PNG figures embedded in the manuscript, also provided standalone at
  full resolution, generated from the final calibrated dataset.

code/
  Full reproducibility package. Run in order:
    1. data_gen.py        builds the synthetic Pwalugu dataset
    2. windowing.py        (imported by the scripts below, not run directly)
    3. models.py            (imported by the scripts below, not run directly)
    4. train_evaluate.py   trains all 5 models, produces results_table.csv
    5. make_figures.py     produces the 5 figures

data/
  results_table.csv       final accuracy metrics for all 5 models
  dm_test_result.json     Diebold-Mariano significance test results

uploaded_source/
  All twelve source documents reviewed for this project, marked CONFIDENTIAL
  - FOR THE ATTENTION OF VOLTA RIVER AUTHORITY ONLY where applicable. Kept
  for your own reference. Do not forward this folder externally without
  checking with VRA/JV partners first.
    - VRA_Pwalugu_Solar_PV_Bid_Document_Enhanced_V3.docx (original bid narrative)
    - Ghana_projet_PV_Report-PR_80_68_Year0.pdf (PVsyst simulation report,
      10.02 MWp reference block -- primary calibration source)
    - Design_Description.pdf (Comprehensive Design Description -- the
      single most valuable document reviewed: contains the full-plant,
      25-year annual generation table that independently corroborates the
      PVsyst report's Year-1 figure to within 0.2%, plus the complete
      loss-tree breakdown, module/inverter/transformer selection rationale,
      and capacity-ratio justification)
    - SCHEDULE_OF_GUARANTEED_TECHNICAL_CHARACTERISTICS.pdf (Schedule 1.7,
      the formal Required-vs-Tendered equipment specification schedule)
    - Schedule_1_7_Guaranteed_Specifications-2_SOLAR_FIELD_INVERTER.pdf
    - Schedule_1_7_Guaranteed_Specifications-11.pdf
    - 2_CEE_Proposal_for_15MW_30MWh_BESS2026_4.pdf (supplementary BESS
      engineering proposal)
    - Schedule_1_14_ESHS_Requirements.pdf (Environmental, Social, Health
      and Safety budget schedule -- source for Section 7.2's ESHS detail)
    - 2_The_Layout_of_BESS_for_LOT1.pdf (BESS site layout drawing, A0)
    - 4_Solar_Array_Configuration_Single_Line_Diagram_For_LOT1.pdf
      (electrical single-line diagram, A2)
    - 5_Main_Equipment_Protection_Configuration_Diagram_For_LOT1.pdf
      (protection/relaying configuration diagram, A1)
    - LOT1_-_Price_Schedules_-V2_EPC_F_02-04-2026_26.xlsx (commercial/
      pricing schedule -- reviewed for technical scope confirmation only;
      no pricing or financing figures were used anywhere in the manuscript)
  The three large-format CAD diagrams were reviewed visually and confirm the
  plant architecture already established from the text-based documents
  (five inverter/sub-array blocks, BESS container arrangement, 34.5kV
  collection and protection scheme); they did not surface quantitative
  facts beyond what the Design Description and Schedule 1.7 already provide,
  so nothing in the manuscript cites them for specific numbers.

WHAT'S IN THE FINAL, CORRECTED MANUSCRIPT
  Site: 10.59N, 0.76W, 229m (PVsyst report).
  PV: 50 MWp DC, N-type TOPCon bifacial modules, 730 Wp (Design Description
  and PVsyst report agree; supersedes an earlier 650 Wp reading from a
  different schedule excerpt), 24.1% module efficiency, -0.26%/degC.
  Inverters: 5x Sungrow SG8800UD-MV-20 = 44 MW AC. Capacity ratio 1.14.
  BESS: 15 MW / 25 MWh usable, Sungrow ST5015UX (or equivalent), LFP cells,
  >=8000 cycles to 70% SOH, 99.01%/98.82% discharge/charge efficiency.
  Year-1 generation: 83,335 MWh (Design Description's full-plant 25-year
  table), PR 80.51%, independently corroborated by the PVsyst block report
  scaled to full plant size (within 0.2%). This superseded an earlier
  102,500 MWh / 82% PR figure drawn from bid narrative text that neither
  primary technical document corroborates, a roughly 19% downward revision
  documented transparently in Section 3.2 of the manuscript. An intermediate
  "duck curve" finding (PV output occasionally exceeding demand) was
  withdrawn once the corrected generation level no longer produced it.
  Headline result: TFT-lite and XGBoost are statistically indistinguishable
  on point accuracy (Diebold-Mariano p = 0.648); TFT-lite significantly
  beats an LSTM ablation and persistence (p < 0.001 both), isolating the
  Variable Selection Network and attention layer as the source of that gain.

STILL OUTSTANDING BEFORE SUBMISSION
  - Co-author review (Agyenim, Amarfio, Quayson have not seen this yet)
  - Confidentiality check on citing project documents by name
  - Optional: deepen Section 2 further if RSER reviewers want more citations
