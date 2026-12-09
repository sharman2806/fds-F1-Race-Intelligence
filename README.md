# F1 Race Intelligence Dashboard

A Streamlit dashboard for the 2026 F1 Race Winner Prediction project. It uses the **Post-Qualifying Random Forest** output from the Google Colab notebook.

## Dashboard sections

1. **Race Prediction Board**: choose any 2026 round. Rounds 1–15 display historical race results; Rounds 16–23 display Post-Qualifying model predictions. The future-round label is explicitly marked `PREDICTION`.
2. **Championship Forecast**: current points, projected Grand Prix/Sprint points, final projected points and projected standings.
3. **Model Evaluation**: winner accuracy, Top-10 accuracy, MAE, RMSE, R² and race-wise evaluation, when exported.
4. **Predicted vs Actual**: compare predicted and actual Top 10, Top-10 overlap and winner prediction by round.
5. **Driver Performance Trend**: 2026 finishing-position and points trends using historical race data.

## Run locally

```bash
pip install -r requirements.txt
streamlit run fds.py
```

## Data setup

Put the CSV files exported by your Colab notebook inside the `data/` folder. Exact expected filenames are listed in [`data/README.md`](data/README.md).

The historical files `results.csv`, `races.csv`, `drivers.csv` and `constructors.csv` are included in this starter project. The Post-Qualifying prediction and evaluation exports must be copied from your own Colab `outputf1` folder after running the latest notebook.

**Important:** Do not use `F1_PreQualifying_Main_Model_R16_R23.csv`. The dashboard reads `F1_PostQualifying_Main_Model_R16_R23.csv` only.

## Probability and points notes

- The dashboard's displayed future-race "Win likelihood" is a relative score derived from the Random Forest's predicted finishing-position estimates. It is **not a calibrated statistical probability**.
- Projected Grand Prix points are calculated from the predicted finishing rank using the standard 25–18–15–12–10–8–6–4–2–1 scale.
- Sprint points in the championship forecast are taken from the notebook's exported forecast.
- Historical rounds show actual classifications, not predictions.
- Future rounds are labelled as predictions. Actual-vs-predicted metrics appear only when the actual-results and comparison exports exist.

## Deploy on GitHub / Streamlit Community Cloud

1. Push `fds.py`, `requirements.txt`, `README.md`, `.gitignore` and the `data/` folder to a GitHub repository.
2. In Streamlit Community Cloud, select the repository and set the main file path to `fds.py`.
3. Deploy.

If you prefer not to publish raw datasets, remove the CSV files from Git and use a private data source or Streamlit secrets. Do not commit credentials or private tokens.
