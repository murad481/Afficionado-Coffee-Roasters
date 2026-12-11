"""Offline validation for the Afficionado dashboard release.

Run: python validate_project.py
Tests the bundled source workbook and separately tests forecast behavior with
synthetic dated rows. Synthetic rows are test-only and never become business data.
"""
from pathlib import Path

import pandas as pd

from forecast_engine import (
    aggregate_historical,
    date_column_candidates,
    detect_date_column,
    future_heatmap_matrix,
    make_forecasts,
    normalize_columns,
    prepare_transactions,
)

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "Afficionado Coffee Roasters.xlsx"


def synthetic_dated_data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=110, freq="D")
    rows = []
    tx_id = 1
    for day in dates:
        for hour in range(6, 21):
            base = 7 + 14 * __import__("math").exp(-((hour - 10) / 2.3) ** 2)
            quantity = max(1, int(base + (day.dayofweek in (5, 6)) * 2 + (day.day % 5)))
            rows.append({
                "transaction_id": tx_id,
                "year": day.year,
                "transaction_date": day,
                "transaction_time": f"{hour:02d}:00:00",
                "transaction_qty": quantity,
                "unit_price": 3.75,
                "store_id": 1,
                "store_location": "Test Store",
                "product_id": 100,
                "product_category": "Coffee",
                "product_type": "Brewed Coffee",
                "product_detail": "Test Blend",
            })
            tx_id += 1
    return pd.DataFrame(rows)


def main() -> None:
    if not WORKBOOK.exists():
        raise FileNotFoundError(f"Bundled workbook not found: {WORKBOOK}")

    raw = normalize_columns(pd.read_excel(WORKBOOK, sheet_name=0))
    candidates = date_column_candidates(raw)
    chosen_date = detect_date_column(raw)
    prepared, quality = prepare_transactions(raw, chosen_date)
    aggregate = aggregate_historical(prepared, "quantity")

    assert len(prepared) == 149_116, f"Unexpected row count: {len(prepared):,}"
    assert chosen_date is None, f"Expected no full date in source; got {chosen_date}"
    assert not quality["forecast_ready"]
    assert aggregate["store_totals"]["transactions"].sum() == prepared["transaction_id"].nunique()
    assert abs(aggregate["category"]["quantity"].sum() - prepared["transaction_qty"].sum()) < 1e-8
    assert quality["removed_rows"] == 0
    print("PASS · Real workbook schema and validation")
    print(f"       rows={len(prepared):,}; stores={prepared['store_location'].nunique()}; products={prepared['product_id'].nunique()}")
    print(f"       date candidates={candidates}; forecast_ready={quality['forecast_ready']}")

    test_raw = synthetic_dated_data()
    test_date = detect_date_column(test_raw)
    dated, dated_quality = prepare_transactions(test_raw, test_date)
    assert dated_quality["forecast_ready"]

    daily = make_forecasts(dated, ["Test Store"], "quantity", 7, "Auto-select best", "Zero fill", "D")
    assert len(daily.forecast) == 7
    assert daily.forecast["forecast"].notna().all()
    assert (daily.forecast["lower_90"] <= daily.forecast["upper_90"]).all()
    print("PASS · Daily forecast smoke test (synthetic dated test data)")

    hourly = make_forecasts(dated, ["Test Store"], "quantity", 7, "Auto-select best", "Zero fill", "h")
    assert len(hourly.forecast) == 168
    matrix = future_heatmap_matrix(hourly.forecast, {"Test Store": list(range(6, 21))}, ["Test Store"])
    assert not matrix.empty
    assert set(matrix.columns).issubset(set(range(24)))
    print("PASS · Hourly forecast and future heatmap smoke test (synthetic dated test data)")
    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()
