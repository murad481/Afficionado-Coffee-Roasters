# Afficionado Coffee Roasters — Demand Intelligence Dashboard

A dark-mode Streamlit management dashboard for historical sales analytics and date-enabled demand forecasting.

## Features

- Executive overview: store KPIs, store comparison, category mix, hourly transactions and top products.
- Forecast studio: store-level daily forecasts, selected-model explanation and empirical 90% residual range.
- Demand heatmap: historical cumulative hourly demand, or future hourly demand when a genuine date field is available.
- Model lab: chronological comparison of Naive, Seasonal Naive, Moving Average and Gradient Boosting.
- Data health: schema, missingness, duplicate identifiers, mapping conflicts and product price variations.
- XLSX, XLS, XLSM and CSV uploads; CSV exports for analysis results.

## Requirements

- Python 3.10+
- Streamlit 1.55 or later (the app uses the current `width` sizing API)
- The provided `Afficionado Coffee Roasters.xlsx` workbook (or your own compatible transaction file)

## Run on Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

You can also double-click `run_dashboard.bat`.

## Run validation

```powershell
python validate_project.py
pytest -q
```

Validation includes the actual bundled workbook. Forecast smoke tests use a separate synthetic dated test fixture only; those rows are never used as business forecasts.

## Source data requirements

The provided workbook includes transaction ID, year, time, quantity, unit price, store, and product fields. It does not include a complete transaction date. Therefore the bundled workbook supports historical analysis, but daily/weekly forecasting, forecast model scores, and future hourly heatmaps remain disabled.

To activate forecasting, upload a file containing one genuine calendar date per transaction, preferably:

```text
transaction_date,transaction_time,store_location,transaction_qty,unit_price
2026-10-01,08:15:00,Astoria,2,3.75
```

Do not synthesize dates from the `year` column. Check store opening calendars before treating missing intervals as zero sales.

## Modeling notes

- Forecasts are built independently by store.
- Model selection uses a chronological holdout; no random shuffling is used.
- The best model is selected by holdout WAPE when Auto-select is chosen.
- The shaded forecast range is based on empirical 5th/95th percentiles of holdout residuals. It is a planning interval, not a guarantee.
- Hourly series currently use a continuous 24-hour index. Since store operating calendars are not included in the workbook, inspect zero-filled closed hours carefully before operational use.
- Gross revenue is quantity × unit price. Currency, discounts, returns and product costs are not supplied; this is not profit.

## Project structure

```text
afficionado_dashboard_release/
├── app.py
├── forecast_engine.py
├── Afficionado Coffee Roasters.xlsx
├── requirements.txt
├── README.md
├── validate_project.py
├── tests/
│   └── test_forecast_engine.py
└── .streamlit/
    └── config.toml
```

## Validation status

The packaged engine passed 12 automated tests. `python validate_project.py` also checks the bundled 149,116-row workbook and runs isolated daily/hourly forecast smoke tests using synthetic dated test records only. The Streamlit package could not be installed in the authoring runtime, so the browser UI was not launched here; run it locally using the commands above.
