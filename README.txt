Supplementary Materials
========================
Paper: "A Transferable System Dynamics Framework for Industrial Water Reclamation
        under Climate Stress: Theory, Validation and Multi-Site Application"
Submitted to: System Dynamics Review

Files:
------
S1a_tsmc_water_sd_model_en.py
  Python 3.11 system dynamics simulation — full SD model with forward-Euler 
  integration, calibration sweep, and figure generation.
  Requirements: numpy, matplotlib (pip install numpy matplotlib)

S1b_regen_tables.py  
  Python 3.11 script for Table 5 (scenario runs) and Table 6 (sensitivity sweep).
  Reproduces all numerical results in the paper.

S2_tsmc_water_corrected.mdl
  Vensim DSS-compatible stock-flow model (.mdl format).
  Compatible with Vensim PLE v8.x or DSS v8.x.

S3_calibration_data.csv
  All TSMC ESG disclosed values used for calibration (2020–2024).
  Columns: Year | Variable | Disclosed_value | Unit | Source

Usage:
------
To reproduce Table 3 (calibration overlay):
  python S1b_regen_tables.py

To reproduce all scenario figures:
  python S1a_tsmc_water_sd_model_en.py

All output is written to the current directory.
