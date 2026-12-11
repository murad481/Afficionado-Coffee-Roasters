# Afficionado Coffee Roasters — Unified Mentor Submission Package

## Contents

1. **Research paper** (`DOCX` and `PDF`): exploratory data analysis, dataset description, data-quality audit, store/category/hourly findings, recommendations and limitations.
2. **Executive summary for government stakeholders** (`DOCX` and `PDF`): decision brief, evidence summary, practical pilot actions and explicit limits on policy generalization.
3. **Streamlit dashboard** (`dashboard/`): dark-mode management dashboard with Executive Overview, Forecast Studio, Demand Heatmap, Model Lab and Data Health pages.
4. **Reproducible EDA script** (`eda_analysis.py`): rebuilds historical summaries and charts from the bundled workbook.
5. **Supporting results** (`data/`, `figures/`, `eda_outputs/`): store, category, hourly, daypart and data-quality outputs.
6. **Dashboard validation results** (`dashboard_test_results.txt`).

## Run the EDA

From this folder:

```bash
pip install pandas numpy matplotlib seaborn openpyxl
python eda_analysis.py
```

The script expects the workbook at `dashboard/Afficionado Coffee Roasters.xlsx` and writes outputs to `eda_outputs/`.

## Run the Streamlit dashboard

```bash
cd dashboard
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Verified source-data facts

- 149,116 transaction records; 149,116 unique transaction IDs.
- 214,470 units sold.
- Calculated gross sales: 698,812.33 in unspecified monetary units.
- 3 stores, 80 product IDs, 9 product categories, 29 product types.
- No missing values in the source columns, no exact duplicate rows and no duplicate transaction IDs.
- 15 product IDs have multiple recorded prices; this can be legitimate price variation and requires business-context review.
- The workbook has a `year` column (2025) and `transaction_time`, but **no full `transaction_date`**.

## Important forecasting limitation

The supplied workbook supports historical store, product, category and cumulative hourly analysis. It does not support valid daily/weekly time-series forecasting, chronological train/test evaluation, future hourly heatmaps or forecast accuracy scores because a genuine transaction date is absent. Do not generate synthetic dates from the year column. The dashboard keeps future forecasting disabled until a real date field is provided.

Likewise, the workbook contains no inventory balances, waste/discard records, staff rosters, service times, product costs, discounts or returns. Therefore the current evidence cannot quantify actual waste reduction, exact staffing requirements, profit or net revenue.

## Definitions

- **Gross sales** = `transaction_qty × unit_price`. The workbook does not state currency; this is not net revenue or profit.
- **Transaction count** = count of unique `transaction_id` values.
- **Hourly totals** = cumulative counts over all records in the workbook, not average daily hourly demand.
- **Peak hour** = hour with the maximum cumulative units/transactions in the supplied records.

## Dashboard validation

`dashboard/validate_project.py` checks the bundled workbook and smoke-tests daily/hourly forecast paths using separate synthetic dated test records. The synthetic fixture is only for software testing; it is not used as business evidence or presented as a real forecast.

The automated engine suite passed 12 tests. Streamlit is not installed in the authoring runtime, so browser-level launch/interaction was not independently verified here; run the included app locally using the commands above.

Analysis date: 02 December 2026.
