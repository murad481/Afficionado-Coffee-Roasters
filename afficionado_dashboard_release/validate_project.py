from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from forecast_engine import (  # noqa: E402
    aggregate_historical,
    date_column_candidates,
    detect_date_column,
    normalize_columns,
    prepare_transactions,
)

workbook = ROOT / "Afficionado Coffee Roasters.xlsx"
if not workbook.exists():
    raise FileNotFoundError(f"Bundled workbook not found: {workbook}")

raw = normalize_columns(pd.read_excel(workbook, sheet_name=0))
prepared, quality = prepare_transactions(raw, date_column=detect_date_column(raw))
summary = aggregate_historical(prepared, target="quantity")

print(f"Workbook rows: {len(raw):,}")
print(f"Valid rows: {len(prepared):,}")
print(f"Stores: {prepared['store_location'].nunique()}")
print(f"Categories: {prepared['product_category'].nunique()}")
print(f"Date candidates: {date_column_candidates(raw)}")
print(f"Forecast ready: {quality['forecast_ready']}")
print(f"Hourly transactions reconciled: {int(summary['hourly']['transaction_volume'].sum()):,}")

if len(prepared) == 0:
    raise AssertionError("No valid transaction rows were prepared.")
if int(summary["hourly"]["transaction_volume"].sum()) != int(prepared["transaction_id"].nunique()):
    raise AssertionError("Hourly transaction counts do not reconcile with unique transaction IDs.")

print("Project validation passed.")
