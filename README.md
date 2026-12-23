# Forecasting Hong Kong AQHI up to 24 Hours Ahead

This course project asks when a model can improve on the most recent Air Quality Health Index (AQHI) reading, how much cross-station information helps, and whether next-day high-risk events can be identified at individual stations.

## Data and attribution

The [66 monthly CSV files](data/raw/) contain hourly AQHI records for 18 Hong Kong stations from January 2021 through June 2026. The project uses 15 general and 3 roadside stations. The regular hourly grid has 867,024 station-hours, of which 853,367 have an observed value. See the [data notes](data/README.md) for the handling of missing values, substitute stations and 10+ readings.

Source: Environmental Protection Department (EPD), Government of the Hong Kong Special Administrative Region, via [DATA.GOV.HK, Past record of Air Quality Health Index (English Version)](https://data.gov.hk/en-data/dataset/hk-epd-airteam-past-record-of-air-quality-health-index-en). The source data and all copies remain subject to the intellectual property rights of the Government of the Hong Kong Special Administrative Region and the relevant organisations, including EPD. Redistribution and use are subject to the [DATA.GOV.HK Terms and Conditions](https://data.gov.hk/en/terms-and-conditions). The analyses and forecasts are the author's own.

## Experimental design

- The targets are station AQHI at 1, 3, 6, 12 and 24 hours ahead, plus a separate binary label for AQHI ≥ 7 exactly 24 hours ahead.
- Training covers 2021–2023, validation covers 2024, and testing covers January 2025 through June 2026.
- Baselines include persistence, the previous day's value at the target hour and historical means. Regression models include Ridge, histogram gradient boosting (HGB), GRU, LSTM and a temporal convolutional network.
- Classification compares balanced logistic regression and HGB with a binary persistence rule. Model selection uses validation average precision. The cutoff maximizes validation F1.
- The original tabular runs assign examples by forecast origin. Up to 24 hours of labels at each boundary fall in the next period. A separate check aligns all methods to origins for which the complete forecast window fits within the period. The sequence models already used these origins.

## Results

The validation-selected GRU reduced test MAE relative to persistence by 20.0% at 6 hours and 29.6% at 12 hours in the original comparison. In the matched sample, the 24-hour reduction was 0.8% and the three-day block bootstrap interval included zero. Adding network features to HGB helped most at 3 hours. For high-risk events, the selected classifier had a lower F1 score than the binary rule.

| Question | Original estimates | Additional checks |
|---|---|---|
| Which method did validation select? | [Forecasts by horizon](results/tables/final_selected_methods.csv) | [Time-aligned comparison](report/checks/strict_regression.csv) |
| How much does the forecast improve on persistence? | [Matched test rows](report/checks/paired.csv) | [Paired confidence intervals](report/checks/paired_bootstrap.csv) |
| Does HGB benefit from network features? | [HGB ablation and intervals](results/tables/hgb_spatial_gain_day_block_bootstrap.csv) | [Strict-window intervals](report/checks/strict_bootstrap.csv) |
| How accurate are next-day alerts? | [HGB](results/tables/classification_test_metrics.csv) and [binary rule](results/tables/classification_baseline_metrics.csv) | [Strict-window classification](report/checks/strict_classification.csv) and [ranking by current AQHI](report/checks/rank.csv) |

## Reproduce the analysis

The recorded environment used Python 3.12. The input data are included. Run the commands from the repository root in a fresh virtual environment with its Python interpreter active.

~~~sh
python -m pip install -r requirements.txt
python scripts/build_panel.py
python scripts/persistence_baseline.py
python scripts/run_eda.py
python scripts/build_features.py
python scripts/train_models.py
python scripts/analyze_errors.py
python scripts/train_gru.py
python scripts/train_sequence_models.py
python scripts/compare_all_models.py
python scripts/bootstrap_spatial_gain.py
python scripts/report_boundary_check.py
python scripts/report_diagnostics.py
python scripts/plot_report_draft.py
~~~

For a quick check, stop after the persistence baseline. The full run retrains the models and regenerates the tables. Use a separate working copy to retain the submitted results. Neural training and floating-point results can vary across platforms. The figures request Times New Roman and may use a substitute font on other systems.

The optional [download script](scripts/download_aqhi.py) retrieves missing source files from the EPD archive. The [boundary audit](report/checks/boundary_counts.csv) records how many labels crossed each split in the original run. The analysis scripts regenerate processed tables, working files, figures and model weights locally.

