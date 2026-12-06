# Project A — Bike-Sharing Demand: Hourly Forecasting

This project is based on the 8-page `Project_A.pdf`. It explores hourly bike rentals and trains forecasting models.

## Files
- `bike_analysis.py` — complete Python analysis, charts, model training, evaluation, and sample predictions.
- `requirements.txt` — required Python packages.
- `SOURCE_NOTE.txt` — source and dataset note.

## Required dataset
The PDF shows the code and outputs but does not contain the source dataset. Add the original hourly dataset CSV named **`hour.csv`** to this folder before running the script. The CSV should contain the columns used by the project, including `dteday`, `hr`, `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `casual`, `registered`, and `cnt`.

## Setup and run
Use Python 3.9 or newer:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages and run:
```bash
pip install -r requirements.txt
python bike_analysis.py
```

The script creates `bikes_clean.csv` and `bike_model.joblib` after it runs successfully. It also displays exploratory charts and model evaluation results.

## Workflow
1. Load and inspect data; check missing values, duplicates, and ride-count consistency.
2. Create readable date, season, weather, and weather-related columns.
3. Check missing hours and save cleaned data.
4. Explore hourly, daily, seasonal, weather, temperature, weekday, and rider-type patterns.
5. Compare working-day and non-working-day daily rides with a Mann–Whitney U test.
6. Train a baseline, Linear Regression, and Random Forest using a time-based split (before/after 2012-09-01).
7. Evaluate MAE, RMSE, and R²; inspect feature importance and prediction errors.
8. Save the Random Forest model and run example what-if predictions.

**Note:** The dataset file `hour.csv` is not included because it was not present in the supplied PDF.
