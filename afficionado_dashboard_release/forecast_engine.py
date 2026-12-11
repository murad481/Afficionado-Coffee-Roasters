"""Data validation, historical aggregation and time-series forecasting engine.

Forecasting is enabled only when a genuine calendar date is present in the
source data. The module never fabricates transaction dates.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
except ImportError:  # Friendly runtime error is raised if this model is selected.
    GradientBoostingRegressor = None
    mean_absolute_error = None
    mean_squared_error = None

CORE_REQUIRED_COLUMNS = {
    "transaction_id", "transaction_time", "transaction_qty",
    "unit_price", "store_location", "product_id", "product_category",
}
OPTIONAL_TEXT_COLUMNS = ("product_type", "product_detail")
DATE_CANDIDATES = (
    "transaction_date", "date", "order_date", "business_date",
    "transaction_datetime", "datetime", "timestamp", "date_time",
)
MODEL_NAMES = ("Naive", "Seasonal Naive", "Moving Average", "Gradient Boosting")


@dataclass
class ForecastBundle:
    forecast: pd.DataFrame
    metrics: pd.DataFrame
    residuals: Dict[str, np.ndarray]
    selected_models: Dict[str, str]
    series_by_store: Dict[str, pd.Series]


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize column labels and common source aliases; reject collisions."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")
    data = frame.copy()
    normalized = (
        pd.Index(data.columns).astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    )
    if normalized.duplicated().any():
        duplicates = sorted(set(normalized[normalized.duplicated(keep=False)].tolist()))
        raise ValueError(f"Column names collide after normalization: {', '.join(duplicates)}")
    data.columns = normalized

    aliases = {
        "transactionid": "transaction_id",
        "transactiontime": "transaction_time",
        "transaction_date_time": "transaction_datetime",
        "transaction_quantity": "transaction_qty",
        "quantity": "transaction_qty",
        "qty": "transaction_qty",
        "price": "unit_price",
        "store": "store_location",
        "location": "store_location",
        "store_name": "store_location",
        "product": "product_detail",
        "product_name": "product_detail",
        "category": "product_category",
    }
    rename = {
        col: aliases[col]
        for col in data.columns
        if col in aliases and aliases[col] not in data.columns
    }
    if rename:
        data = data.rename(columns=rename)
    if data.columns.duplicated().any():
        duplicates = sorted(set(data.columns[data.columns.duplicated(keep=False)].tolist()))
        raise ValueError(f"Multiple source columns map to the same field: {', '.join(duplicates)}")
    return data


def _parse_datetime(values: pd.Series) -> pd.Series:
    """Parse mixed dates, including plausible Excel serial dates."""
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce")
        sample = numeric.dropna()
        # Excel's 1900 date system stores dates as day counts from 1899-12-30.
        if not sample.empty and sample.between(20000, 80000).mean() >= 0.8:
            parsed = pd.to_datetime(numeric, unit="D", origin="1899-12-30", errors="coerce")
        else:
            parsed = pd.to_datetime(values, errors="coerce")
    else:
        try:
            parsed = pd.to_datetime(values, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(values, errors="coerce")
    # Normalize timezone-aware inputs to timezone-naive UTC for consistent indexing.
    try:
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    except (AttributeError, TypeError):
        pass
    return parsed


def _looks_like_year_only(values: pd.Series) -> bool:
    sample = values.dropna().astype(str).str.strip()
    if sample.empty:
        return False
    return bool(sample.str.fullmatch(r"(?:19|20)\d{2}(?:\.0)?").mean() >= 0.8)


def date_column_candidates(frame: pd.DataFrame) -> list[str]:
    """Find plausible date columns; never considers year or time-only fields."""
    data = normalize_columns(frame)
    candidates: list[str] = []
    for col in data.columns:
        if col in {"year", "transaction_time", "hour", "month", "day"}:
            continue
        name_looks_date = any(token in col for token in ("date", "timestamp", "datetime"))
        if col not in DATE_CANDIDATES and not name_looks_date:
            continue
        values = data[col]
        if _looks_like_year_only(values):
            continue
        parsed = _parse_datetime(values)
        valid_ratio = float(parsed.notna().mean()) if len(parsed) else 0.0
        if valid_ratio >= 0.80 and parsed.nunique(dropna=True) > 1:
            candidates.append(col)
    # Keep standard candidates first, preserving source order for the rest.
    return sorted(candidates, key=lambda c: (DATE_CANDIDATES.index(c) if c in DATE_CANDIDATES else 99, c))


def detect_date_column(frame: pd.DataFrame) -> Optional[str]:
    candidates = date_column_candidates(frame)
    return candidates[0] if candidates else None


def _extract_hour(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (datetime, time, pd.Timestamp)):
        return float(value.hour)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        # Excel time is a fraction of one day. Floor avoids rounding 08:59 to 09:00.
        if 0 <= number < 1:
            return float(min(23, int(number * 24)))
        if number.is_integer() and 0 <= number <= 23:
            return number
        return np.nan
    text = str(value).strip()
    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p"):
        try:
            return float(datetime.strptime(text, fmt).hour)
        except ValueError:
            continue
    parsed = _parse_datetime(pd.Series([text])).iloc[0]
    return float(parsed.hour) if pd.notna(parsed) else np.nan


def prepare_transactions(
    raw: pd.DataFrame,
    date_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Validate transactions and produce analysis-ready fields plus QA metrics."""
    data = normalize_columns(raw)
    missing = sorted(CORE_REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"Required columns missing: {', '.join(missing)}")
    if data.empty:
        raise ValueError("The uploaded file contains no transaction rows.")

    original_rows = len(data)
    # Optional descriptors keep charts stable when a source omits these fields.
    for col in ("year", "store_id", *OPTIONAL_TEXT_COLUMNS):
        if col not in data.columns:
            data[col] = pd.NA

    # Keep identifiers as strings; converting IDs to integers can destroy leading zeros.
    for col in ("transaction_id", "store_id", "product_id"):
        data[col] = data[col].astype("string").str.strip().replace("", pd.NA)
    for col in ("transaction_qty", "unit_price", "year"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in ("store_location", "product_category", *OPTIONAL_TEXT_COLUMNS):
        data[col] = data[col].astype("string").str.strip().replace("", pd.NA)
    data["product_type"] = data["product_type"].fillna("Unspecified")
    data["product_detail"] = data["product_detail"].fillna("Unspecified")

    data["hour"] = data["transaction_time"].map(_extract_hour)
    selected_date = None
    parsed_dates = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    if date_column:
        if date_column not in data.columns:
            raise ValueError(f"Selected date column '{date_column}' is not present in the uploaded file.")
        if _looks_like_year_only(data[date_column]):
            raise ValueError("The selected field contains year-only values, not actual transaction dates.")
        parsed_dates = _parse_datetime(data[date_column])
        if float(parsed_dates.notna().mean()) < 0.80:
            raise ValueError("At least 80% of values in the selected date field must be valid dates.")
        selected_date = date_column
        # Use the timestamp's time only when no usable time-of-day is supplied.
        has_clock = parsed_dates.notna() & (
            parsed_dates.dt.hour.ne(0) | parsed_dates.dt.minute.ne(0) | parsed_dates.dt.second.ne(0)
        )
        missing_time = data["hour"].isna()
        use_timestamp_hour = has_clock & missing_time
        data.loc[use_timestamp_hour, "hour"] = parsed_dates.loc[use_timestamp_hour].dt.hour.astype(float)

    data["transaction_date"] = parsed_dates.dt.normalize()
    if data["year"].isna().all() and data["transaction_date"].notna().any():
        data["year"] = data["transaction_date"].dt.year

    data["gross_revenue"] = data["transaction_qty"] * data["unit_price"]

    valid = data[
        ["transaction_id", "transaction_qty", "unit_price", "store_location", "product_id", "product_category", "hour"]
    ].notna().all(axis=1)
    valid &= data["hour"].between(0, 23)
    valid &= data["transaction_qty"].gt(0)
    valid &= data["unit_price"].ge(0)
    valid &= np.isfinite(data["transaction_qty"])
    valid &= np.isfinite(data["unit_price"])
    valid &= np.isfinite(data["gross_revenue"])
    cleaned = data.loc[valid].copy()
    if cleaned.empty:
        raise ValueError("No valid transaction rows remain. Check quantity, price, time and required fields.")

    cleaned["hour"] = cleaned["hour"].astype(int)
    cleaned["gross_revenue"] = cleaned["gross_revenue"].astype(float)
    cleaned["transaction_date"] = pd.to_datetime(cleaned["transaction_date"], errors="coerce")

    duplicate_rows = int(cleaned.duplicated().sum())
    duplicate_ids = int(cleaned["transaction_id"].duplicated().sum())
    store_mapping_conflicts = int(
        cleaned.dropna(subset=["store_id"])
        .groupby("store_id")["store_location"].nunique().gt(1).sum()
    )
    product_name_conflicts = int(
        cleaned.groupby("product_id")["product_detail"].nunique().gt(1).sum()
    )
    product_category_conflicts = int(
        cleaned.groupby("product_id")["product_category"].nunique().gt(1).sum()
    )
    price_variation = int(
        cleaned.groupby("product_id")["unit_price"].nunique().gt(1).sum()
    )
    date_coverage = float(cleaned["transaction_date"].notna().mean() * 100)
    unique_dates = int(cleaned["transaction_date"].nunique(dropna=True))
    forecast_ready = bool(date_coverage >= 95 and unique_dates >= 2)

    quality = {
        "raw_rows": int(original_rows),
        "valid_rows": int(len(cleaned)),
        "removed_rows": int(original_rows - len(cleaned)),
        "missing_cells_raw": int(raw.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_transaction_ids": duplicate_ids,
        "store_id_location_conflicts": store_mapping_conflicts,
        "product_id_name_conflicts": product_name_conflicts,
        "product_id_category_conflicts": product_category_conflicts,
        "product_ids_with_multiple_prices": price_variation,
        "invalid_time_rows": int(data["hour"].isna().sum()),
        "date_column": selected_date or "Not available",
        "dated_rows": int(cleaned["transaction_date"].notna().sum()),
        "date_coverage_pct": round(date_coverage, 2),
        "unique_transaction_dates": unique_dates,
        "forecast_ready": forecast_ready,
    }
    return cleaned.reset_index(drop=True), quality


def aggregate_historical(data: pd.DataFrame, target: str = "quantity") -> dict:
    """Return reusable historical aggregates for all dashboard pages."""
    if target not in {"quantity", "revenue"}:
        raise ValueError("target must be 'quantity' or 'revenue'.")
    hourly = (
        data.groupby(["store_location", "hour"], as_index=False, observed=True)
        .agg(
            transaction_volume=("transaction_id", "nunique"),
            quantity=("transaction_qty", "sum"),
            revenue=("gross_revenue", "sum"),
        )
    )
    stores = (
        data.groupby("store_location", as_index=False, observed=True)
        .agg(
            transactions=("transaction_id", "nunique"),
            units_sold=("transaction_qty", "sum"),
            gross_revenue=("gross_revenue", "sum"),
        )
    )
    category = (
        data.groupby(["store_location", "product_category"], as_index=False, observed=True)
        .agg(
            quantity=("transaction_qty", "sum"),
            revenue=("gross_revenue", "sum"),
            transactions=("transaction_id", "nunique"),
        )
    )
    product = (
        data.groupby(["store_location", "product_id", "product_detail"], as_index=False, observed=True)
        .agg(
            quantity=("transaction_qty", "sum"),
            revenue=("gross_revenue", "sum"),
            transactions=("transaction_id", "nunique"),
        )
    )
    return {"hourly": hourly, "store_totals": stores, "category": category, "product": product}


def build_time_series(
    data: pd.DataFrame,
    store: str,
    target: str,
    frequency: str,
    missing_policy: str = "Zero fill",
) -> pd.Series:
    """Build a regular daily or hourly series for one store."""
    if target not in {"quantity", "revenue"}:
        raise ValueError("target must be 'quantity' or 'revenue'.")
    metric = "transaction_qty" if target == "quantity" else "gross_revenue"
    subset = data.loc[data["store_location"].astype(str).eq(str(store))].dropna(subset=["transaction_date"]).copy()
    if subset.empty:
        raise ValueError(f"No genuine dated transactions are available for {store}.")

    active_hours: set[int] = set()
    if frequency == "D":
        grouped = subset.groupby("transaction_date")[metric].sum().sort_index()
        full_index = pd.date_range(grouped.index.min(), grouped.index.max(), freq="D")
    elif frequency.lower() == "h":
        subset["_timestamp"] = subset["transaction_date"] + pd.to_timedelta(subset["hour"], unit="h")
        grouped = subset.groupby("_timestamp")[metric].sum().sort_index()
        # Do not pad the first/last observed day to midnight. For hourly data,
        # hours never represented in this store's transaction history are treated
        # as outside observed trading hours and set to zero. Missing hours within
        # the observed trading-hour set are handled by the selected policy below.
        active_hours = set(subset["hour"].dropna().astype(int).unique().tolist())
        start = grouped.index.min().floor("h")
        end = grouped.index.max().floor("h")
        full_index = pd.date_range(start, end, freq="h")
    else:
        raise ValueError("frequency must be 'D' or 'h'.")

    series = grouped.reindex(full_index).astype(float)
    series.index.name = "timestamp"
    if frequency.lower() == "h" and active_hours:
        outside_observed_hours = ~pd.Index(series.index.hour).isin(sorted(active_hours))
        series.loc[outside_observed_hours] = series.loc[outside_observed_hours].fillna(0.0)
    if missing_policy == "Zero fill":
        # Choose only when a missing interval genuinely means zero demand and
        # transaction capture is known to be complete while the store is open.
        series = series.fillna(0.0)
    elif missing_policy == "Time interpolation":
        # Fill internal gaps only. Do not extrapolate before the first or after
        # the last observed interval; those edges require source/calendar review.
        series = series.interpolate(method="time", limit_area="inside")
    elif missing_policy == "Keep missing":
        # Dropping missing timestamps creates an irregular series and invalidates
        # fixed-step lags such as t-1, t-24 and t-168.
        raise ValueError(
            "Keep missing is not supported for forecasting because it removes timestamps "
            "and breaks regular lag intervals. Choose Zero fill or Time interpolation."
        )
    else:
        raise ValueError("Unknown missing interval policy. Choose Zero fill or Time interpolation.")
    if series.isna().any():
        missing_count = int(series.isna().sum())
        raise ValueError(
            f"{missing_count} missing intervals remain after {missing_policy}. "
            "Time interpolation fills internal gaps only; review leading/trailing gaps or choose Zero fill only when justified."
        )
    if len(series) < 2:
        raise ValueError("At least two time intervals are required to build a time series.")
    if frequency.lower() == "h":
        # Retain the observed trading-hour set so future hourly predictions can
        # keep non-observed hours at zero instead of inventing overnight demand.
        series.attrs["active_hours"] = sorted(active_hours)
    return series


def _feature_frame(series: pd.Series, frequency: str) -> Tuple[pd.DataFrame, pd.Series]:
    hourly = frequency.lower() == "h"
    lags = [1, 24, 168] if hourly else [1, 7, 14]
    windows = [24, 72, 168] if hourly else [3, 7]
    frame = pd.DataFrame({"y": series.astype(float)})
    for lag in lags:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in windows:
        frame[f"rolling_{window}"] = frame["y"].shift(1).rolling(window).mean()
    frame["hour"] = frame.index.hour if hourly else 0
    frame["day_of_week"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["is_weekend"] = (frame.index.dayofweek >= 5).astype(int)
    features = [col for col in frame.columns if col != "y"]
    valid = frame.dropna(subset=features + ["y"])
    return valid[features], valid["y"]


def _next_feature(history: Sequence[float], timestamp: pd.Timestamp, frequency: str) -> pd.DataFrame:
    values = list(map(float, history))
    hourly = frequency.lower() == "h"
    lags = [1, 24, 168] if hourly else [1, 7, 14]
    windows = [24, 72, 168] if hourly else [3, 7]
    required = max(max(lags), max(windows))
    if len(values) < required:
        raise ValueError(f"At least {required} observations are required for Gradient Boosting features.")
    row = {f"lag_{lag}": values[-lag] for lag in lags}
    row.update({f"rolling_{window}": float(np.mean(values[-window:])) for window in windows})
    row.update({
        "hour": timestamp.hour if hourly else 0,
        "day_of_week": timestamp.dayofweek,
        "month": timestamp.month,
        "is_weekend": int(timestamp.dayofweek >= 5),
    })
    return pd.DataFrame([row])


def _gradient_minimum_feature_rows(frequency: str) -> int:
    """Minimum usable rows required by the Gradient Boosting estimator."""
    return 240 if frequency.lower() == "h" else 50


def _feature_warmup_rows(frequency: str) -> int:
    """Rows consumed by the largest lag/rolling feature before training begins."""
    return 168 if frequency.lower() == "h" else 14


def _minimum_train_rows(frequency: str) -> int:
    """Raw chronological training rows needed after feature warm-up."""
    return _gradient_minimum_feature_rows(frequency) + _feature_warmup_rows(frequency)


def _fit_gradient_boosting(history: pd.Series, frequency: str):
    if GradientBoostingRegressor is None:
        raise RuntimeError("scikit-learn is not installed. Run: pip install scikit-learn")
    X, y = _feature_frame(history, frequency)
    minimum = _gradient_minimum_feature_rows(frequency)
    if len(X) < minimum:
        raise ValueError(f"Gradient Boosting requires {minimum} usable training rows; found {len(X)}.")
    model = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.035,
        max_depth=2,
        loss="huber",
        random_state=42,
    )
    model.fit(X, y)
    return model


def forecast_values(
    history: pd.Series,
    future_index: pd.DatetimeIndex,
    model_name: str,
    frequency: str,
) -> np.ndarray:
    values = list(history.astype(float).values)
    if not values:
        raise ValueError("History is empty.")
    hourly = frequency.lower() == "h"
    seasonal_period = 168 if hourly else 7
    moving_window = 24 if hourly else 7
    model = _fit_gradient_boosting(history, frequency) if model_name == "Gradient Boosting" else None
    output: list[float] = []

    active_hours = set(history.attrs.get("active_hours", [])) if hourly else set()
    for timestamp in future_index:
        # For hourly series, do not create overnight demand at hours that are
        # never represented in the store's observed transaction history.
        if hourly and active_hours and timestamp.hour not in active_hours:
            prediction = 0.0
        elif model_name == "Naive":
            prediction = values[-1]
        elif model_name == "Seasonal Naive":
            prediction = values[-seasonal_period] if len(values) >= seasonal_period else values[-1]
        elif model_name == "Moving Average":
            prediction = float(np.mean(values[-moving_window:]))
        elif model_name == "Gradient Boosting":
            prediction = float(model.predict(_next_feature(values, timestamp, frequency))[0])
        else:
            raise ValueError(f"Unknown model: {model_name}")
        prediction = max(0.0, float(prediction))
        output.append(prediction)
        values.append(prediction)
    return np.asarray(output, dtype=float)


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.size == 0 or predicted.size != actual.size:
        raise ValueError("Actual and predicted arrays must have the same non-zero length.")
    abs_error = np.abs(actual - predicted)
    denominator = float(np.sum(np.abs(actual)))
    wape = float(np.sum(abs_error) / denominator * 100) if denominator > 0 else np.nan
    nonzero = np.abs(actual) > 1e-9
    mape = float(np.mean(abs_error[nonzero] / np.abs(actual[nonzero])) * 100) if nonzero.any() else np.nan
    n = max(1, int(np.ceil(len(actual) * 0.10)))
    actual_peak = set(np.argsort(actual)[-n:])
    predicted_peak = set(np.argsort(predicted)[-n:])
    if mean_absolute_error is not None:
        mae = float(mean_absolute_error(actual, predicted))
        rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    else:
        mae = float(np.mean(abs_error))
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape,
        "MAPE_pct": mape,
        "Peak_capture_pct": float(len(actual_peak & predicted_peak) / len(actual_peak) * 100),
    }


def evaluate_models(
    series: pd.Series,
    frequency: str,
    models: Optional[Sequence[str]] = None,
    horizon_steps: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Chronological holdout comparison; no random shuffling.

    The holdout covers at least the requested forecast horizon so interval and
    model metrics are not based on a shorter window than the forecast being shown.
    """
    model_names = list(models or MODEL_NAMES)
    hourly = frequency.lower() == "h"
    minimum_train = _minimum_train_rows(frequency)
    base_test = 24 * 7 if hourly else 7
    minimum_test = max(base_test, int(horizon_steps or 0))
    minimum_total = minimum_train + minimum_test
    if len(series) < minimum_total:
        raise ValueError(
            f"Need at least {minimum_total} {frequency!r} observations "
            f"for a reliable holdout; found {len(series)}."
        )
    desired_test = max(minimum_test, int(np.ceil(len(series) * 0.20)))
    max_test = max(24 * 30 if hourly else 30, minimum_test)
    test_size = min(max(desired_test, minimum_test), max_test, len(series) - minimum_train)
    if test_size < minimum_test:
        raise ValueError("Not enough observations for the selected chronological holdout.")

    train, test = series.iloc[:-test_size], series.iloc[-test_size:]
    rows: list[dict] = []
    residuals: Dict[str, np.ndarray] = {}
    for name in model_names:
        try:
            predicted = forecast_values(train, test.index, name, frequency)
            metrics = _metric_values(test.to_numpy(), predicted)
            rows.append({"Model": name, **metrics, "Test observations": len(test), "Status": "OK"})
            residuals[name] = test.to_numpy(dtype=float) - predicted
        except Exception as exc:
            rows.append({
                "Model": name,
                "MAE": np.nan,
                "RMSE": np.nan,
                "WAPE_pct": np.nan,
                "MAPE_pct": np.nan,
                "Peak_capture_pct": np.nan,
                "Test observations": len(test),
                "Status": str(exc),
            })
    result = pd.DataFrame(rows).sort_values("WAPE_pct", na_position="last").reset_index(drop=True)
    return result, residuals


def make_forecasts(
    data: pd.DataFrame,
    stores: Sequence[str],
    target: str,
    horizon_days: int,
    selected_model: str,
    missing_policy: str,
    frequency: str = "D",
) -> ForecastBundle:
    if not stores:
        raise ValueError("Select at least one store.")
    if not 1 <= int(horizon_days) <= 30:
        raise ValueError("Forecast horizon must be between 1 and 30 days.")
    if selected_model != "Auto-select best" and selected_model not in MODEL_NAMES:
        raise ValueError(f"Unsupported model: {selected_model}")

    forecasts: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []
    residual_map: Dict[str, np.ndarray] = {}
    chosen_models: Dict[str, str] = {}
    series_map: Dict[str, pd.Series] = {}

    for store in stores:
        series = build_time_series(data, str(store), target, frequency, missing_policy)
        series_map[str(store)] = series
        horizon_steps = int(horizon_days) * (24 if frequency.lower() == "h" else 1)
        metrics, residuals = evaluate_models(series, frequency, horizon_steps=horizon_steps)
        metrics.insert(0, "Store", str(store))
        metric_frames.append(metrics)
        for model_name, residual in residuals.items():
            residual_map[f"{store}::{model_name}"] = residual

        if selected_model == "Auto-select best":
            valid = metrics.loc[metrics["Status"].eq("OK")].dropna(subset=["WAPE_pct"])
            if valid.empty:
                raise ValueError(f"No candidate model passed validation for {store}.")
            model_name = str(valid.iloc[0]["Model"])
        else:
            model_name = selected_model
            if model_name not in residuals:
                row = metrics.loc[metrics["Model"].eq(model_name), "Status"]
                detail = str(row.iloc[0]) if not row.empty else "Model was not evaluated."
                raise ValueError(f"{model_name} could not be used for {store}: {detail}")

        chosen_models[str(store)] = model_name
        last = series.index[-1]
        if frequency == "D":
            future_index = pd.date_range(last + pd.Timedelta(days=1), periods=int(horizon_days), freq="D")
        elif frequency.lower() == "h":
            future_index = pd.date_range(last + pd.Timedelta(hours=1), periods=int(horizon_days) * 24, freq="h")
        else:
            raise ValueError("frequency must be 'D' or 'h'.")

        point = forecast_values(series, future_index, model_name, frequency)
        residual = residuals[model_name]
        lower_error, upper_error = np.quantile(residual, [0.05, 0.95])
        lower = np.maximum(0.0, point + lower_error)
        upper = np.maximum(lower, point + upper_error)
        forecasts.append(pd.DataFrame({
            "timestamp": future_index,
            "store_location": str(store),
            "target": target,
            "forecast": point,
            "lower_90": lower,
            "upper_90": upper,
            "model": model_name,
            "unit": "units" if target == "quantity" else "gross_revenue",
        }))

    return ForecastBundle(
        forecast=pd.concat(forecasts, ignore_index=True),
        metrics=pd.concat(metric_frames, ignore_index=True),
        residuals=residual_map,
        selected_models=chosen_models,
        series_by_store=series_map,
    )


def historical_heatmap_data(data: pd.DataFrame, stores: Sequence[str], target: str) -> pd.DataFrame:
    if target not in {"quantity", "revenue"}:
        raise ValueError("target must be 'quantity' or 'revenue'.")
    metric = "transaction_qty" if target == "quantity" else "gross_revenue"
    subset = data.loc[data["store_location"].isin(stores)]
    return (
        subset.groupby(["store_location", "hour"], as_index=False, observed=True)[metric]
        .sum()
        .rename(columns={metric: target})
    )


def future_heatmap_matrix(
    forecast: pd.DataFrame,
    active_hours: Dict[str, Sequence[int]],
    stores: Sequence[str],
) -> pd.DataFrame:
    if forecast.empty:
        return pd.DataFrame()
    frame = forecast.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"])
    frame["date"] = frame["timestamp"].dt.strftime("%Y-%m-%d")
    frame["hour"] = frame["timestamp"].dt.hour
    frame["row_label"] = frame["date"]
    if len(stores) > 1:
        frame["row_label"] = frame["store_location"].astype(str) + " · " + frame["date"]
    active_map = {str(store): set(map(int, active_hours.get(store, []))) for store in stores}
    keep = [int(hour) in active_map.get(str(store), set()) for store, hour in zip(frame["store_location"], frame["hour"])]
    frame = frame.loc[keep]
    if frame.empty:
        return pd.DataFrame()
    matrix = frame.pivot_table(
        index="row_label", columns="hour", values="forecast", aggfunc="sum", fill_value=0
    )
    matrix = matrix.reindex(columns=range(24), fill_value=0)
    return matrix
