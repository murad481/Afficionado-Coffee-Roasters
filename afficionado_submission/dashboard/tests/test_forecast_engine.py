from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_engine import (
    aggregate_historical,
    build_time_series,
    date_column_candidates,
    detect_date_column,
    future_heatmap_matrix,
    make_forecasts,
    normalize_columns,
    prepare_transactions,
)


def small_raw_data(with_date: bool = False) -> pd.DataFrame:
    rows = []
    transaction_id = 1
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    for day_index, day in enumerate(dates):
        for hour in range(6, 21):
            qty = int(5 + (hour - 6) * 0.7 + (day.dayofweek in (5, 6)) * 2)
            row = {
                "transaction_id": transaction_id,
                "year": day.year,
                "transaction_time": f"{hour:02d}:00:00",
                "transaction_qty": qty,
                "unit_price": 3.5,
                "store_id": 1,
                "store_location": "Test Store",
                "product_id": 100,
                "product_category": "Coffee",
                "product_type": "Brewed",
                "product_detail": "House Blend",
            }
            if with_date:
                row["transaction_date"] = day
            rows.append(row)
            transaction_id += 1
    return pd.DataFrame(rows)


def test_column_normalization_and_aliases():
    raw = pd.DataFrame({"Transaction ID": [1], "Quantity": [2], "Unit Price": [3]})
    normalized = normalize_columns(raw)
    assert "transaction_id" in normalized.columns
    assert "transaction_qty" in normalized.columns
    assert "unit_price" in normalized.columns


def test_year_is_not_detected_as_transaction_date():
    raw = small_raw_data(with_date=False)
    assert date_column_candidates(raw) == []
    assert detect_date_column(raw) is None


def test_prepare_without_date_supports_historical_analytics():
    raw = small_raw_data(with_date=False)
    prepared, quality = prepare_transactions(raw)
    assert len(prepared) == len(raw)
    assert prepared["transaction_date"].isna().all()
    assert quality["forecast_ready"] is False
    assert quality["date_coverage_pct"] == 0


def test_prepare_with_real_date_enables_forecasting():
    raw = small_raw_data(with_date=True)
    detected = detect_date_column(raw)
    assert detected == "transaction_date"
    prepared, quality = prepare_transactions(raw, detected)
    assert quality["forecast_ready"] is True
    assert prepared["transaction_date"].nunique() == 100


def test_historical_aggregations_reconcile():
    raw = small_raw_data(with_date=False)
    prepared, _ = prepare_transactions(raw)
    agg = aggregate_historical(prepared, "quantity")
    assert agg["store_totals"]["units_sold"].sum() == pytest.approx(prepared["transaction_qty"].sum())
    assert agg["category"]["quantity"].sum() == pytest.approx(prepared["transaction_qty"].sum())
    assert agg["hourly"]["transaction_volume"].sum() == len(prepared)


def test_time_series_builds_daily_and_hourly_indices():
    raw = small_raw_data(with_date=True)
    prepared, _ = prepare_transactions(raw, "transaction_date")
    daily = build_time_series(prepared, "Test Store", "quantity", "D", "Zero fill")
    hourly = build_time_series(prepared, "Test Store", "quantity", "h", "Zero fill")
    assert len(daily) == 100
    assert len(hourly) == 100 * 24
    assert daily.index.is_monotonic_increasing
    assert hourly.index.is_monotonic_increasing


def test_daily_forecast_and_future_heatmap_paths():
    raw = small_raw_data(with_date=True)
    prepared, _ = prepare_transactions(raw, "transaction_date")
    daily = make_forecasts(prepared, ["Test Store"], "quantity", 7, "Auto-select best", "Zero fill", "D")
    assert len(daily.forecast) == 7
    assert daily.forecast["forecast"].notna().all()
    assert (daily.forecast["lower_90"] <= daily.forecast["upper_90"]).all()

    hourly = make_forecasts(prepared, ["Test Store"], "quantity", 7, "Auto-select best", "Zero fill", "h")
    assert len(hourly.forecast) == 168
    matrix = future_heatmap_matrix(hourly.forecast, {"Test Store": list(range(6, 21))}, ["Test Store"])
    assert not matrix.empty
    assert set(matrix.columns).issubset(set(range(24)))


def test_no_date_fails_forecast_with_clear_message():
    raw = small_raw_data(with_date=False)
    prepared, _ = prepare_transactions(raw)
    with pytest.raises(ValueError, match="genuine dated transactions"):
        build_time_series(prepared, "Test Store", "quantity", "D")


def test_duplicate_normalized_columns_are_rejected():
    raw = pd.DataFrame([[1, 2]], columns=["Transaction ID", "transaction_id"])
    with pytest.raises(ValueError, match="collide"):
        normalize_columns(raw)


def test_excel_serial_dates_are_recognized():
    raw = small_raw_data(with_date=True)
    excel_epoch = pd.Timestamp("1899-12-30")
    raw["transaction_date"] = (
        pd.to_datetime(raw["transaction_date"]) - excel_epoch
    ).dt.total_seconds() / 86400
    assert detect_date_column(raw) == "transaction_date"
    prepared, quality = prepare_transactions(raw, "transaction_date")
    assert quality["forecast_ready"] is True
    assert prepared["transaction_date"].min() == pd.Timestamp("2025-01-01")


def test_year_column_is_optional_when_real_date_is_present():
    raw = small_raw_data(with_date=True).drop(columns=["year"])
    prepared, quality = prepare_transactions(raw, "transaction_date")
    assert prepared["year"].notna().all()
    assert prepared["year"].eq(2025).all()
    assert quality["forecast_ready"] is True


def test_infinite_quantities_and_prices_are_removed():
    raw = small_raw_data(with_date=False)
    raw["transaction_qty"] = raw["transaction_qty"].astype(float)
    raw["unit_price"] = raw["unit_price"].astype(float)
    raw.loc[0, "transaction_qty"] = np.inf
    raw.loc[1, "unit_price"] = np.inf
    prepared, quality = prepare_transactions(raw)
    assert len(prepared) == len(raw) - 2
    assert quality["removed_rows"] == 2
