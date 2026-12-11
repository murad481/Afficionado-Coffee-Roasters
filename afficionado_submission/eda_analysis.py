"""Reproducible EDA for Afficionado Coffee Roasters.

Run from the submission folder:
    python eda_analysis.py

The script creates CSV summaries and PNG charts under `eda_outputs/`.
It does not fabricate transaction dates. Daily/forward forecasts require
an actual transaction_date column in the source file.
"""
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError as exc:
    raise SystemExit("Install plotting dependencies: pip install matplotlib seaborn") from exc

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dashboard" / "Afficionado Coffee Roasters.xlsx"
OUT = ROOT / "eda_outputs"
OUT.mkdir(exist_ok=True)

REQUIRED = [
    "transaction_id", "year", "transaction_time", "transaction_qty",
    "unit_price", "store_id", "store_location", "product_id",
    "product_category", "product_type", "product_detail"
]


def extract_hour(value):
    if pd.isna(value):
        return np.nan
    if hasattr(value, "hour"):
        return int(value.hour)
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = float(value)
        if 0 <= value < 1:
            return int(value * 24) % 24
        if value.is_integer() and 0 <= value <= 23:
            return int(value)
    parsed = pd.to_datetime(str(value), errors="coerce")
    return int(parsed.hour) if pd.notna(parsed) else np.nan


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Workbook not found: {SOURCE}")

    raw = pd.read_excel(SOURCE, sheet_name="Transactions")
    raw.columns = raw.columns.astype(str).str.strip().str.lower()
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    df = raw.copy()
    text_cols = ["store_location", "product_category", "product_type", "product_detail"]
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()
    for col in ["transaction_id", "year", "transaction_qty", "store_id", "product_id", "unit_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["hour"] = df["transaction_time"].apply(extract_hour)

    valid = df[REQUIRED].notna().all(axis=1) & df["hour"].between(0, 23)
    valid &= (df["transaction_qty"] > 0) & (df["unit_price"] >= 0)
    clean = df.loc[valid].copy()
    clean["gross_sales"] = clean["transaction_qty"] * clean["unit_price"]
    clean["hour"] = clean["hour"].astype(int)

    store = (clean.groupby("store_location", as_index=False)
             .agg(transactions=("transaction_id", "nunique"),
                  units_sold=("transaction_qty", "sum"),
                  gross_sales=("gross_sales", "sum")))
    store["sales_share_pct"] = store["gross_sales"] / clean["gross_sales"].sum() * 100
    store["avg_transaction_value"] = store["gross_sales"] / store["transactions"]
    store["avg_units_per_transaction"] = store["units_sold"] / store["transactions"]

    category = (clean.groupby("product_category", as_index=False)
                .agg(transactions=("transaction_id", "nunique"),
                     units_sold=("transaction_qty", "sum"),
                     gross_sales=("gross_sales", "sum"))
                .sort_values("gross_sales", ascending=False))
    category["sales_share_pct"] = category["gross_sales"] / clean["gross_sales"].sum() * 100
    category["unit_share_pct"] = category["units_sold"] / clean["transaction_qty"].sum() * 100

    hourly = (clean.groupby("hour", as_index=False)
              .agg(transactions=("transaction_id", "nunique"),
                   units_sold=("transaction_qty", "sum"),
                   gross_sales=("gross_sales", "sum")))
    store_hour = (clean.groupby(["store_location", "hour"], as_index=False)
                  .agg(transactions=("transaction_id", "nunique"),
                       units_sold=("transaction_qty", "sum"),
                       gross_sales=("gross_sales", "sum")))
    peaks = store_hour.loc[store_hour.groupby("store_location")["units_sold"].idxmax()]
    midday = (clean.loc[clean["hour"].between(11, 14)]
              .groupby("store_location", as_index=False)
              .agg(transactions=("transaction_id", "nunique"),
                   units_sold=("transaction_qty", "sum"),
                   gross_sales=("gross_sales", "sum")))

    bins = [6, 8, 11, 15, 18, 21]
    labels = ["06:00-07:59", "08:00-10:59", "11:00-14:59", "15:00-17:59", "18:00-20:59"]
    clean["daypart"] = pd.cut(clean["hour"], bins=bins, labels=labels, right=False)
    daypart = (clean.groupby("daypart", observed=True, as_index=False)
               .agg(transactions=("transaction_id", "nunique"),
                    units_sold=("transaction_qty", "sum"),
                    gross_sales=("gross_sales", "sum")))
    daypart["transaction_share_pct"] = daypart["transactions"] / clean["transaction_id"].nunique() * 100
    daypart["sales_share_pct"] = daypart["gross_sales"] / clean["gross_sales"].sum() * 100

    for name, frame in {
        "store_performance.csv": store,
        "category_performance.csv": category,
        "hourly_performance.csv": hourly,
        "store_hour_performance.csv": store_hour,
        "historical_peak_hours_by_store.csv": peaks,
        "midday_performance_by_store.csv": midday,
        "daypart_performance.csv": daypart,
    }.items():
        frame.to_csv(OUT / name, index=False)

    # Quality audit
    price_counts = clean.groupby("product_id")["unit_price"].nunique()
    multi_price_ids = int((price_counts > 1).sum())
    non_modal_price_rows = int(sum(len(g) - g["unit_price"].value_counts().max()
                                   for _, g in clean.groupby("product_id")))
    quality = pd.DataFrame([
        ("source_rows", len(raw)),
        ("analysed_rows", len(clean)),
        ("missing_values_original_columns", int(raw[REQUIRED].isna().sum().sum())),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("duplicate_transaction_ids", int(raw["transaction_id"].duplicated().sum())),
        ("product_ids_with_multiple_prices", multi_price_ids),
        ("rows_not_at_modal_price_per_product", non_modal_price_rows),
        ("full_transaction_date_present", "transaction_date" in raw.columns),
        ("reporting_years", ",".join(map(str, sorted(clean["year"].dropna().unique())))),
        ("gross_sales_currency_unspecified", round(float(clean["gross_sales"].sum()), 2)),
    ], columns=["check", "result"])
    quality.to_csv(OUT / "data_quality_summary.csv", index=False)

    # Charts
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4))
    tmp = store.sort_values("gross_sales")
    ax.barh(tmp["store_location"], tmp["gross_sales"], color=["#2563EB", "#0F9D91", "#8B5CF6"])
    ax.set_title("Gross sales proxy by store")
    ax.set_xlabel("Gross sales (currency not specified)")
    fig.tight_layout(); fig.savefig(OUT / "store_gross_sales.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    tmp = category.sort_values("sales_share_pct")
    ax.barh(tmp["product_category"], tmp["sales_share_pct"], color="#2563EB")
    ax.set_title("Category share of gross sales")
    ax.set_xlabel("Share of total gross sales (%)")
    fig.tight_layout(); fig.savefig(OUT / "category_sales_share.png", dpi=180); plt.close(fig)

    pivot = store_hour.pivot(index="store_location", columns="hour", values="units_sold").fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.3))
    sns.heatmap(pivot, cmap="Blues", annot=True, fmt=".0f", ax=ax)
    ax.set_title("Cumulative units sold by store and hour")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Store")
    fig.tight_layout(); fig.savefig(OUT / "store_hour_heatmap.png", dpi=180); plt.close(fig)

    print(f"Rows analysed: {len(clean):,}")
    print(f"Transactions: {clean['transaction_id'].nunique():,}")
    print(f"Units sold: {clean['transaction_qty'].sum():,.0f}")
    print(f"Gross sales (currency unspecified): {clean['gross_sales'].sum():,.2f}")
    print(f"Stores: {clean['store_location'].nunique()} | Categories: {clean['product_category'].nunique()}")
    if "transaction_date" not in raw.columns:
        print("Forecasting readiness: NOT READY - full transaction_date is absent.")
    print(f"Outputs: {OUT}")


if __name__ == "__main__":
    main()
