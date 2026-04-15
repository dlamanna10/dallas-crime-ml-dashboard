# Dallas Policing ML Dashboard

This project now focuses on three analysis goals:
1. Location clustering of Dallas officer-fatality incidents.
2. Beat/ZIP-level arrest forecasting from monthly arrest history.
3. Machine learning insights in arrests data between drug type, arrest action, and arrestee age.

## Quick Start

1. Create and activate a virtual environment.
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Ensure arrests data exists in project root.
- `Police_Arrests_20260121.csv`

4. Build officer-death dataset (scraping).
```bash
python etl/scrape_officer_deaths_dallas.py
```
This writes:
- `data/processed/officer_deaths_dallas.csv`

5. Run the dashboard.
```bash
streamlit run app.py
```

## Dashboard Sections

- **Officer Fatalities (Location ML)**
  - Uses DBSCAN clustering on incident coordinates.
  - Automatically switches to clustered map view when incident count exceeds your threshold.
  - Adds plain-language interpretation for hotspot density, mapping precision, and yearly spike patterns.

- **Arrest Forecasting (Beat/ZIP)**
  - Forecasts monthly arrest counts for beats or ZIP codes.
  - Uses lagged monthly history, seasonality, and a random-forest regressor.
  - Includes holdout backtesting against a naive last-month baseline.
  - Adds plain-language interpretation for expected direction, recent trend comparison, and model-vs-baseline performance.

- **Arrests ML (Drug, Action, Age)**
  - Classifier: predicts arrest action from drug type + age.
  - Regressor: predicts age from drug type + arrest action.
  - Shows confusion matrix, fit metrics, and feature importance.
  - Adds plain-language interpretation for model strength, baseline comparison, confusion patterns, and age-prediction fit.

## Notes

- If `data/processed/officer_deaths_dallas.csv` is missing, the officer-fatality tab will prompt you to run the scraper.
- ODMP profile matching depends on website search results and may not geocode every record.
