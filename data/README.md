# Dashboard data folder

Keep the CSV exports from the Google Colab notebook in this folder.

## Required notebook exports for the full dashboard

- `F1_PostQualifying_Main_Model_R16_R23.csv`
- `F1_Championship_Forecast.csv`
- `F1_Model_Evaluation.csv`
- `F1_Race_Wise_Comparison.csv`
- `F1_Driver_Prediction_Comparison.csv`
- `F1_PostQualifying_Winner_Comparison_R16_R23.csv`
- `F1_PostQualifying_Top10_Comparison_R16_R23.csv`
- `F1_2026_R16_R23_Actual_Results.csv` (when actual results are available)

## Historical source files

- `results.csv`
- `races.csv`
- `drivers.csv`
- `constructors.csv`
- `driver_standings.csv` (optional for the current version)

The app intentionally does not load the old Pre-Qualifying prediction CSV. The primary model is the Post-Qualifying Random Forest.
