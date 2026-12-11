from __future__ import annotations

from io import BytesIO
from pathlib import Path
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from forecast_engine import (
    MODEL_NAMES,
    aggregate_historical,
    date_column_candidates,
    detect_date_column,
    future_heatmap_matrix,
    historical_heatmap_data,
    make_forecasts,
    normalize_columns,
    prepare_transactions,
)


# =============================================================================
# Page configuration and paths
# =============================================================================
APP_DIR = Path(__file__).resolve().parent
DEFAULT_FILE = APP_DIR / "Afficionado Coffee Roasters.xlsx"
OUTPUT_DIR = APP_DIR / "dashboard_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Afficionado | Demand Intelligence",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Dark executive design system
# =============================================================================
DARK_CSS = r"""
<style>
:root {
  color-scheme: dark;
  --bg: #080E19;
  --surface: #101A2A;
  --surface-2: #142238;
  --surface-3: #192B43;
  --border: rgba(150, 177, 211, .15);
  --text: #EDF3FB;
  --muted: #9AACC3;
  --subtle: #71859F;
  --blue: #65AEFF;
  --cyan: #4DD6D1;
  --green: #49D49A;
  --amber: #F3BC68;
  --red: #F17E8D;
}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family: Inter, "Segoe UI", Arial, sans-serif;
}
.stApp {
  background:
    radial-gradient(ellipse at 4% 0%, rgba(42, 103, 175, .16), transparent 30%),
    radial-gradient(ellipse at 94% 4%, rgba(34, 145, 143, .09), transparent 27%),
    var(--bg);
  color: var(--text);
}
[data-testid="stHeader"] {
  background: rgba(8, 14, 25, .98) !important;
  border-bottom: 1px solid var(--border);
  height: 3.15rem;
}
[data-testid="stToolbar"] { right: 1rem; }
[data-testid="stAppDeployButton"] { display: none !important; }
.block-container {
  max-width: 1500px;
  padding-top: 2.05rem !important;
  padding-bottom: 3.25rem !important;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0E192B 0%, #091321 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #F2F6FD !important; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: #ADBED3 !important;
}
[data-testid="stSidebar"] hr { border-color: var(--border) !important; }
h1, h2, h3, h4 {
  color: #F2F6FC !important;
  letter-spacing: -.035em;
  font-family: Inter, "Segoe UI", Arial, sans-serif !important;
}
h1 { font-weight: 800 !important; }
h2, h3 { font-weight: 740 !important; }
p, li { color: #C7D4E4; }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; }

/* Brand and sidebar sections */
.brand-lockup { display:flex; align-items:center; gap:.72rem; padding:.35rem 0 .95rem; }
.brand-mark {
  width:44px; height:44px; border-radius:14px; display:flex; align-items:center;
  justify-content:center; font-size:1.35rem;
  background:linear-gradient(145deg,#24568C,#17375E 65%,#116A73);
  border:1px solid rgba(120,184,245,.33); box-shadow:0 8px 22px rgba(0,0,0,.25);
}
.brand-name { color:#F4F8FD; font-weight:850; letter-spacing:.065em; font-size:.92rem; }
.brand-sub { color:#8195AF; font-size:.62rem; text-transform:uppercase; letter-spacing:.16em; margin-top:.12rem; }
.sidebar-section { color:#EAF1FA; font-size:.9rem; font-weight:800; margin:.3rem 0 .65rem; }
.sidebar-foot { color:#71859E; font-size:.72rem; line-height:1.55; border-top:1px solid var(--border); padding-top:.9rem; margin-top:1rem; }

/* Hero */
.hero-shell {
  position:relative; overflow:hidden;
  background:linear-gradient(112deg,rgba(18,35,59,.98),rgba(17,48,77,.97) 57%,rgba(13,75,85,.94));
  border:1px solid rgba(112,171,224,.24); border-radius:22px;
  padding:1.65rem 1.85rem; margin:.15rem 0 1.15rem;
  box-shadow:0 18px 45px rgba(0,0,0,.20);
}
.hero-shell:after {
  content:""; position:absolute; width:310px; height:310px; right:-95px; top:-185px;
  border:1px solid rgba(125,210,237,.16); border-radius:50%;
  box-shadow:0 0 0 32px rgba(125,210,237,.035),0 0 0 68px rgba(125,210,237,.025);
  pointer-events:none;
}
.hero-kicker { color:#7BD9E1; font-size:.67rem; font-weight:850; letter-spacing:.19em; text-transform:uppercase; }
.hero-title { color:#F8FBFF; font-size:clamp(1.65rem,2.3vw,2.25rem); line-height:1.25; font-weight:850; letter-spacing:-.045em; margin:.42rem 0 .5rem; position:relative; z-index:1; }
.hero-copy { color:#C0D2E6; font-size:.91rem; max-width:850px; line-height:1.58; position:relative; z-index:1; }
.hero-meta { display:flex; flex-wrap:wrap; gap:.48rem; margin-top:1.05rem; position:relative; z-index:1; }
.meta-chip { border:1px solid rgba(168,203,235,.2); background:rgba(7,18,32,.25); color:#D4E2F1; border-radius:999px; padding:.32rem .7rem; font-size:.7rem; }

/* Status and section hierarchy */
.status-box { border-radius:12px; padding:.85rem 1rem; font-size:.84rem; line-height:1.55; margin:.45rem 0 1rem; }
.status-warning { color:#F0D2A4; background:rgba(205,142,50,.105); border:1px solid rgba(242,180,95,.26); border-left:3px solid var(--amber); }
.status-success { color:#BDEBD7; background:rgba(54,201,143,.085); border:1px solid rgba(54,201,143,.23); border-left:3px solid var(--green); }
.status-info { color:#C3DAF3; background:rgba(70,143,210,.10); border:1px solid rgba(85,166,255,.25); border-left:3px solid var(--blue); }
.section-eyebrow { color:#63CAD4; font-size:.65rem; font-weight:850; letter-spacing:.16em; text-transform:uppercase; margin:0 0 .22rem; }
.section-title { color:#F0F5FC; font-size:1.15rem; font-weight:820; letter-spacing:-.025em; margin:0; }
.section-copy { color:#97A9BF; font-size:.82rem; line-height:1.5; margin:.26rem 0 .85rem; }

/* KPI cards */
div[data-testid="stMetric"] {
  background:linear-gradient(155deg,rgba(21,34,54,.98),rgba(14,25,42,.98));
  border:1px solid var(--border); border-radius:16px;
  padding:1rem 1.05rem .9rem; min-height:112px;
  box-shadow:0 8px 24px rgba(0,0,0,.13);
}
div[data-testid="stMetricLabel"] p { color:#9BAEC5 !important; font-size:.72rem !important; font-weight:750 !important; letter-spacing:.055em; text-transform:uppercase; }
div[data-testid="stMetricValue"] { color:#F4F8FE !important; font-weight:850; font-size:1.72rem !important; }
div[data-testid="stMetricDelta"] { font-size:.72rem; }

/* Navigation — radio rendered as a compact page switcher */
section.main div[data-testid="stRadio"] > label { display:none; }
section.main div[data-testid="stRadio"] div[role="radiogroup"] {
  display:flex; flex-wrap:wrap; gap:.4rem; padding:.4rem;
  background:#0E1929; border:1px solid var(--border); border-radius:14px;
  margin:.25rem 0 1.15rem;
}
section.main div[data-testid="stRadio"] div[role="radiogroup"] label {
  background:transparent; border:1px solid transparent; border-radius:10px;
  padding:.52rem .86rem; margin:0; color:#9FB1C7 !important;
  font-weight:750; font-size:.79rem; cursor:pointer;
}
section.main div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
  background:#1B3554; border-color:rgba(101,174,255,.27); color:#F3F8FF !important;
}
section.main div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child { display:none; }

/* Inputs */
.stSelectbox label, .stSlider label, .stRadio label, .stFileUploader label {
  color:#AFC0D5 !important; font-weight:700 !important; font-size:.8rem !important;
}
div[data-baseweb="select"] > div {
  background:#142238 !important; border:1px solid rgba(145,171,204,.22) !important;
  border-radius:10px !important; color:#EAF1FA !important;
}
div[data-baseweb="popover"] { background:#142238 !important; }
div[data-testid="stFileUploader"] section {
  background:#111F32; border:1px dashed rgba(126,164,208,.4); border-radius:12px;
}
div[data-testid="stFileUploader"] section button {
  background:#1D426B; color:#F3F7FC; border:1px solid rgba(111,177,246,.3); border-radius:9px;
}
.stSlider [data-baseweb="slider"] div[role="slider"] { background:#65AEFF; border-color:#65AEFF; }

/* Buttons, tables and expanders */
div.stButton > button, div.stDownloadButton > button {
  background:linear-gradient(120deg,#2369B6,#167E91); color:#F8FBFF;
  border:1px solid rgba(118,187,245,.32); border-radius:10px;
  font-weight:750; min-height:2.5rem; transition:all .16s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  border-color:#70C5E7; color:#FFF; transform:translateY(-1px);
  box-shadow:0 8px 18px rgba(18,102,163,.2);
}
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
  border:1px solid var(--border); border-radius:12px; overflow:hidden;
}
[data-testid="stExpander"] { background:#111F32; border:1px solid var(--border); border-radius:12px; }
hr { border-color:var(--border) !important; }
.small-footer { color:#71859E; font-size:.71rem; letter-spacing:.035em; line-height:1.6; padding:.85rem 0 .15rem; }
div[data-testid="stAlert"] { border-radius:12px; }

@media (max-width: 900px) {
  .block-container { padding-left:1rem !important; padding-right:1rem !important; }
  .hero-shell { padding:1.25rem; }
  .hero-title { font-size:1.55rem; }
  section.main div[data-testid="stRadio"] div[role="radiogroup"] label { padding:.45rem .6rem; font-size:.72rem; }
}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# =============================================================================
# Cached I/O and common helpers
# =============================================================================
@st.cache_data(show_spinner="Reading transaction data…")
def load_uploaded_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    source = BytesIO(file_bytes)
    suffix = Path(file_name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(source, sheet_name=0, engine="openpyxl")
    elif suffix == ".xls":
        try:
            frame = pd.read_excel(source, sheet_name=0, engine="xlrd")
        except ImportError as exc:
            raise ValueError("Legacy XLS support requires xlrd. Install it with: pip install xlrd") from exc
    else:
        raise ValueError("Unsupported format. Upload XLSX, XLS, XLSM or CSV.")
    return normalize_columns(frame)


@st.cache_data(show_spinner="Validating and preparing rows…")
def prepare_cached(frame: pd.DataFrame, date_column: str | None):
    return prepare_transactions(frame, date_column=date_column)


@st.cache_data(show_spinner="Building historical summaries…")
def aggregate_cached(frame: pd.DataFrame, target: str):
    return aggregate_historical(frame, target)


@st.cache_data(show_spinner="Training and validating forecasting models…")
def forecast_cached(frame: pd.DataFrame, stores: tuple[str, ...], target: str, horizon: int,
                    model: str, missing_policy: str, frequency: str):
    return make_forecasts(frame, list(stores), target, horizon, model, missing_policy, frequency)


def fmt_num(value, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def fmt_money(value) -> str:
    return fmt_num(value, 2)


def section_heading(eyebrow: str, title: str, description: str = ""):
    st.markdown(f"<div class='section-eyebrow'>{html.escape(eyebrow)}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-title'>{html.escape(title)}</div>", unsafe_allow_html=True)
    if description:
        st.markdown(f"<div class='section-copy'>{html.escape(description)}</div>", unsafe_allow_html=True)


def status_box(kind: str, title: str, message: str):
    css_class = {"warning": "status-warning", "success": "status-success", "info": "status-info"}.get(kind, "status-info")
    st.markdown(
        f"<div class='status-box {css_class}'><b>{html.escape(title)}</b><br>{html.escape(message)}</div>",
        unsafe_allow_html=True,
    )


def plot_theme(fig, height: int = 380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=18, r=18, t=58, b=28),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#C8D5E5", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,26,42,.62)",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#AFC0D5")),
        hoverlabel=dict(bgcolor="#14243A", bordercolor="#35516F", font=dict(color="#F3F7FC")),
        title=dict(font=dict(color="#EDF4FC", size=15), x=.02, xanchor="left"),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(145,171,204,.18)", tickfont=dict(color="#91A4BE"))
    fig.update_yaxes(gridcolor="rgba(145,171,204,.12)", zerolinecolor="rgba(145,171,204,.12)", tickfont=dict(color="#91A4BE"))
    return fig


def render_chart(fig, height: int | None = None):
    if height is not None:
        plot_theme(fig, height)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True})


def download_frame(frame: pd.DataFrame, filename: str, label: str = "Download CSV"):
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        width="content",
    )


def make_quality_frame(quality: dict) -> pd.DataFrame:
    labels = {
        "raw_rows": "Raw rows",
        "valid_rows": "Valid rows",
        "removed_rows": "Rows removed by validation",
        "missing_cells_raw": "Missing cells in source",
        "duplicate_rows": "Exact duplicate rows",
        "duplicate_transaction_ids": "Duplicate transaction IDs",
        "store_id_location_conflicts": "Store ID / location conflicts",
        "product_id_name_conflicts": "Product ID / name conflicts",
        "product_id_category_conflicts": "Product ID / category conflicts",
        "product_ids_with_multiple_prices": "Product IDs with multiple prices",
        "invalid_time_rows": "Rows with invalid transaction time",
        "date_column": "Selected transaction date field",
        "dated_rows": "Rows with a valid transaction date",
        "date_coverage_pct": "Date coverage (%)",
        "unique_transaction_dates": "Unique transaction dates",
        "forecast_ready": "Forecast readiness",
    }
    return pd.DataFrame([{"Check": labels.get(k, k.replace("_", " ").title()), "Result": v} for k, v in quality.items()])


def safe_forecast(*args, **kwargs):
    try:
        return forecast_cached(*args, **kwargs), None
    except Exception as exc:
        return None, str(exc)


def stores_have_forecast_dates(
    frame: pd.DataFrame,
    stores_to_check: list[str],
    horizon_days: int = 7,
) -> tuple[bool, float, int]:
    """Check date coverage and enough daily history for a horizon-matched holdout.

    Gradient Boosting uses 14 days of feature warm-up plus 50 usable training rows.
    The holdout must cover at least the selected forecast horizon (minimum 7 days).
    """
    coverages = []
    unique_counts = []
    required_dates = 64 + max(7, int(horizon_days))
    for store_name in stores_to_check:
        subset = frame.loc[frame["store_location"].astype(str).eq(str(store_name))]
        coverage = float(subset["transaction_date"].notna().mean() * 100) if len(subset) else 0.0
        unique_dates = int(subset["transaction_date"].nunique(dropna=True))
        coverages.append(coverage)
        unique_counts.append(unique_dates)
    if not coverages:
        return False, 0.0, 0
    ready = all(c >= 95.0 for c in coverages) and all(n >= required_dates for n in unique_counts)
    return ready, min(coverages), min(unique_counts)


def render_forecast_locked(
    quality: dict,
    selected_date_coverage: float,
    selected_unique_dates: int,
    horizon: int = 7,
    target_label: str = "Quantity",
    model_choice: str = "Auto-select best",
    missing_policy: str = "Zero fill",
):
    status_box(
        "warning",
        "Forecast execution is waiting for suitable dated history",
        (
            "The supplied workbook contains a year and time-of-day, but no genuine calendar date per transaction. "
            "Add a real transaction_date column; the app will not manufacture dates."
            if selected_date_coverage < 95.0
            else f"Date coverage is {selected_date_coverage:.1f}%, but the selected forecast horizon requires at least "
                 f"{64 + max(7, int(horizon))} unique dates per store for the chronological model comparison. "
                 f"Currently the smallest selected store has {selected_unique_dates} unique dates."
        ),
    )
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("#### Your forecast configuration")
        config = pd.DataFrame([
            {"Setting": "Forecast horizon", "Selected value": f"{horizon} days"},
            {"Setting": "Measure", "Selected value": target_label},
            {"Setting": "Forecast model", "Selected value": model_choice},
            {"Setting": "Missing interval treatment", "Selected value": missing_policy},
        ])
        st.dataframe(config, width="stretch", hide_index=True, height=190)
        st.markdown("#### Required source fields")
        st.code(
            "transaction_date, transaction_time, store_location, transaction_qty, unit_price",
            language="text",
        )
        st.caption("Provide one genuine YYYY-MM-DD date per transaction. Keep transaction_time for hourly forecasts. Do not create dates from the year column.")
        template = pd.DataFrame(columns=[
            "transaction_date", "transaction_time", "store_location",
            "transaction_qty", "unit_price",
        ])
        st.download_button(
            "Download dated-data CSV template",
            template.to_csv(index=False).encode("utf-8-sig"),
            file_name="afficionado_dated_transaction_template.csv",
            mime="text/csv",
            width="content",
        )
    with right:
        st.markdown("#### Current source readiness")
        st.metric("Selected-store date coverage", f"{selected_date_coverage:.1f}%")
        st.metric("Valid transaction rows", fmt_num(quality.get("valid_rows", 0)))
        st.metric("Selected-store unique dates", fmt_num(selected_unique_dates))
        st.markdown("#### Available forecasting models")
        model_catalog = pd.DataFrame([
            {"Model": "Naive", "Method": "Repeats latest observed value"},
            {"Model": "Seasonal Naive", "Method": "Repeats the previous daily/weekly cycle"},
            {"Model": "Moving Average", "Method": "Uses the recent rolling mean"},
            {"Model": "Gradient Boosting", "Method": "Uses lag and calendar features"},
        ])
        st.dataframe(model_catalog, width="stretch", hide_index=True, height=190)


# =============================================================================
# Sidebar: source and filters
# =============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-mark">☕</div>
          <div><div class="brand-name">AFFICIONADO</div>
          <div class="brand-sub">Roasters · Demand Intelligence</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("<div class='sidebar-section'>01 · Data workspace</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload transaction data",
        type=["xlsx", "xls", "xlsm", "csv"],
        help="Forecasting requires a genuine transaction date column. The supplied workbook supports historical analysis.",
    )

    if uploaded is not None:
        source_name = uploaded.name
        try:
            raw = load_uploaded_file(uploaded.getvalue(), uploaded.name)
        except Exception as exc:
            st.error(f"File could not be read: {exc}")
            st.stop()
        st.caption(f"Source: {html.escape(source_name)}")
    elif DEFAULT_FILE.exists():
        source_name = DEFAULT_FILE.name
        try:
            raw = load_uploaded_file(DEFAULT_FILE.read_bytes(), DEFAULT_FILE.name)
        except Exception as exc:
            st.error(f"Bundled workbook could not be read: {exc}")
            st.stop()
        st.caption("Using bundled Afficionado workbook")
    else:
        raw = None
        source_name = ""
        st.info("Upload an XLSX, XLS, XLSM or CSV transaction file to begin.")

    prepared = None
    quality = {}
    date_column = None
    if raw is not None:
        candidates = date_column_candidates(raw)
        options = ["No full date column", *candidates]
        detected = detect_date_column(raw)
        default_index = options.index(detected) if detected in options else 0
        date_choice = st.selectbox(
            "Transaction date field",
            options,
            index=default_index,
            help="Select a real date or timestamp field. A year-only field is not enough.",
        )
        date_column = None if date_choice == "No full date column" else date_choice
        try:
            prepared, quality = prepare_cached(raw, date_column)
        except Exception as exc:
            st.error(f"Data validation failed: {exc}")
            st.stop()

    st.markdown("---")
    st.markdown("<div class='sidebar-section'>02 · View controls</div>", unsafe_allow_html=True)
    stores = sorted(prepared["store_location"].dropna().astype(str).unique().tolist()) if prepared is not None else []
    store_options = ["All stores", *stores]
    selected_store = st.selectbox("Store location", store_options, index=0)
    st.markdown("<div class='sidebar-section'>03 · Forecast configuration</div>", unsafe_allow_html=True)

    # Keep these controls active even in historical-only mode. Users can configure
    # the run now; the model execution itself remains date-gated for data integrity.
    horizon = st.slider(
        "Forecast horizon",
        min_value=1,
        max_value=30,
        value=7,
        step=1,
        format="%d days",
        help="1–7 days = short-term; 14–30 days = medium-term. Values 8–13 can be used as transition horizons.",
        key="forecast_horizon_days",
    )
    readiness_stores = stores if selected_store == "All stores" else [selected_store]
    if prepared is not None:
        date_ready, selected_date_coverage, selected_unique_dates = stores_have_forecast_dates(
            prepared, readiness_stores, horizon_days=horizon
        )
    else:
        date_ready, selected_date_coverage, selected_unique_dates = False, 0.0, 0
    if horizon <= 7:
        horizon_band = "Short-term planning"
    elif horizon < 14:
        horizon_band = "Transition planning"
    else:
        horizon_band = "Medium-term planning"
    st.caption(f"{horizon_band} · {horizon} calendar days")

    target_label = st.radio("Measure", ["Quantity", "Revenue"], horizontal=True, key="forecast_measure")
    target = "quantity" if target_label == "Quantity" else "revenue"

    model_labels = {
        "Auto-select best": "Auto-select best · lowest validation WAPE",
        "Naive": "Naive · repeat the latest observation",
        "Seasonal Naive": "Seasonal Naive · repeat the previous cycle",
        "Moving Average": "Moving Average · recent rolling mean",
        "Gradient Boosting": "Gradient Boosting · lag and calendar features",
    }
    model_options = ["Auto-select best", *MODEL_NAMES]
    model_choice = st.selectbox(
        "Forecast model",
        model_options,
        index=0,
        format_func=lambda value: model_labels.get(value, value),
        help="Select a model now. Auto-select compares candidates on a chronological holdout and chooses the lowest valid WAPE separately for each store. It will run once genuine dates are available.",
        key="forecast_model_choice",
    )

    missing_policy = st.selectbox(
        "Missing interval treatment",
        ["Zero fill", "Time interpolation"],
        index=0,
        format_func=lambda value: (
            "Zero fill · assume no sales" if value == "Zero fill"
            else "Time interpolation · estimate short gaps"
        ),
        help=(
            "Zero fill: use 0 only when the store was open and source capture is complete. "
            "Time interpolation: estimate internal gaps between observed timestamps; it does not extrapolate leading/trailing gaps."
        ),
        key="missing_interval_policy",
    )
    if missing_policy == "Zero fill":
        st.caption("Use zero fill only when a missing interval truly means zero demand—not a closed store or missing file extraction.")
    else:
        st.caption("Use for short internal gaps. Long gaps and store closures need an operating calendar.")

    if date_ready:
        st.success(f"Forecast source ready · {selected_date_coverage:.1f}% date coverage · {selected_unique_dates} dates")
    elif selected_date_coverage < 95.0:
        st.info("Settings are configurable. Add a genuine transaction date to activate forecasting.")
    else:
        required_dates = 64 + max(7, int(horizon))
        st.info(f"Settings are configurable. This horizon needs at least {required_dates} unique dates per selected store; current minimum: {selected_unique_dates}.")
    st.markdown(
        "<div class='sidebar-foot'>EXECUTIVE WORKSPACE · DARK MODE<br>Decision support only. Validate store opening hours, stock availability and staffing capacity before operational use.</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# Empty upload state
# =============================================================================
if prepared is None:
    st.markdown(
        "<div class='hero-shell'><div class='hero-kicker'>AFFICIONADO COFFEE ROASTERS</div>"
        "<div class='hero-title'>Demand Intelligence Command Center</div>"
        "<div class='hero-copy'>A management workspace for store performance, demand patterns, forecasting readiness and operational planning.</div></div>",
        unsafe_allow_html=True,
    )
    st.info("Upload the transaction workbook from the sidebar to open the dashboard.")
    st.stop()


# =============================================================================
# Global selected view and executive header
# =============================================================================
all_stores = sorted(prepared["store_location"].dropna().astype(str).unique().tolist())
selected_stores = all_stores if selected_store == "All stores" else [selected_store]
view = prepared.loc[prepared["store_location"].astype(str).isin(selected_stores)].copy()
if view.empty:
    st.error("No records are available for the selected store. Choose another location.")
    st.stop()

agg = aggregate_cached(view, target)
transaction_count = int(view["transaction_id"].nunique())
units_total = float(view["transaction_qty"].sum())
revenue_total = float(view["gross_revenue"].sum())
store_count = int(view["store_location"].nunique())
# Keep the store- and horizon-specific readiness result calculated in the sidebar.

st.markdown(
    """
    <div class="hero-shell">
      <div class="hero-kicker">OPERATIONS INTELLIGENCE / EXECUTIVE VIEW</div>
      <div class="hero-title">Demand &amp; Sales Command Center</div>
      <div class="hero-copy">A clear, store-aware view of transaction volume, product mix, hourly demand and forecast readiness — designed for operational decisions.</div>
      <div class="hero-meta">
        <span class="meta-chip">☕ Afficionado Coffee Roasters</span>
        <span class="meta-chip">◈ Multi-store analytics</span>
        <span class="meta-chip">◉ Historical + predictive workspace</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if date_ready:
    dates = view["transaction_date"].dropna()
    status_box(
        "success",
        "Forecast-ready data detected",
        f"Lowest selected-store date coverage: {selected_date_coverage:.1f}% · {dates.min():%d %b %Y} to {dates.max():%d %b %Y}. Predictions use chronological validation.",
    )
else:
    status_box(
        "warning",
        "Historical mode active",
        "The supplied workbook has year and transaction time but no complete transaction date. Historical views work normally; future forecasts and model scores remain locked until genuine dates are supplied.",
    )

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.metric("Transactions", fmt_num(transaction_count), help="Unique transaction IDs in the current view")
with k2:
    st.metric("Units sold", fmt_num(units_total), help="Sum of transaction quantity")
with k3:
    st.metric("Gross revenue", fmt_money(revenue_total), help="Quantity multiplied by unit price; currency is not specified")
with k4:
    st.metric("Stores in view", str(store_count), help="Number of selected store locations")

# Page navigation is a single active page; unlike st.tabs this avoids rendering
# every tab body on each rerun and prevents hidden-page work from slowing the UI.
page_options = [
    "◈  Executive overview",
    "↗  Forecast studio",
    "▦  Demand heatmap",
    "◎  Model lab",
    "⌁  Data health",
]
active_page = st.radio(
    "Dashboard pages",
    page_options,
    horizontal=True,
    label_visibility="collapsed",
    key="dashboard_page",
    width="stretch",
)
st.markdown("<div style='height:1px;background:rgba(150,177,211,.14);margin:-.7rem 0 1.25rem'></div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 1 — Executive overview
# =============================================================================
if active_page == page_options[0]:
    section_heading("Performance overview", "Store performance", "Compare sales, product mix and customer transaction activity for the selected locations.")
    store_summary = (
        view.groupby("store_location", as_index=False, observed=True)
        .agg(
            transactions=("transaction_id", "nunique"),
            units_sold=("transaction_qty", "sum"),
            gross_revenue=("gross_revenue", "sum"),
        )
    )
    store_summary["units_per_transaction"] = (
        store_summary["units_sold"] / store_summary["transactions"].replace(0, np.nan)
    )
    category_metric = "revenue" if target == "revenue" else "quantity"
    category_summary = (
        agg["category"].groupby("product_category", as_index=False, observed=True)[category_metric]
        .sum().sort_values(category_metric, ascending=False)
    )

    chart_left, chart_right = st.columns([1.25, 1], gap="large")
    with chart_left:
        store_metric = "gross_revenue" if target == "revenue" else "units_sold"
        store_label = "Gross revenue" if target == "revenue" else "Units sold"
        bar = px.bar(
            store_summary.sort_values(store_metric, ascending=False),
            x="store_location", y=store_metric, color="store_location",
            text=store_metric,
            color_discrete_sequence=["#65AEFF", "#4DD6D1", "#A99AFB"],
            title=f"{store_label} by store",
            labels={"store_location": "Store", store_metric: store_label},
        )
        bar.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
        bar.update_layout(showlegend=False)
        render_chart(bar, 390)
    with chart_right:
        if category_summary.empty or category_summary[category_metric].sum() == 0:
            st.info("No category totals are available for this selection.")
        else:
            pie = px.pie(
                category_summary, names="product_category", values=category_metric,
                hole=.64, title="Product category mix",
                color_discrete_sequence=["#65AEFF", "#4DD6D1", "#A99AFB", "#F3BC68", "#F17E8D", "#49D49A", "#7D9BBF", "#C49CEB", "#82C7E8"],
            )
            pie.update_traces(textposition="inside", textinfo="percent", insidetextorientation="radial")
            render_chart(pie, 390)

    st.markdown("### Store scorecard")
    display_store = store_summary.rename(columns={
        "store_location": "Store", "transactions": "Transactions",
        "units_sold": "Units sold", "gross_revenue": "Gross revenue",
        "units_per_transaction": "Units / transaction",
    })
    st.dataframe(
        display_store.style.format({
            "Transactions": "{:,.0f}", "Units sold": "{:,.0f}",
            "Gross revenue": "{:,.2f}", "Units / transaction": "{:.2f}",
        }),
        width="stretch", hide_index=True, height=220,
    )

    st.markdown("### Demand profile")
    col_a, col_b = st.columns([1.2, 1], gap="large")
    with col_a:
        hourly = agg["hourly"].copy()
        hourly = hourly.sort_values(["store_location", "hour"])
        fig_hour = px.line(
            hourly, x="hour", y="transaction_volume", color="store_location",
            markers=True, color_discrete_sequence=["#65AEFF", "#4DD6D1", "#A99AFB"],
            labels={"hour": "Hour of day", "transaction_volume": "Transactions", "store_location": "Store"},
            title="Transactions by hour",
        )
        fig_hour.update_traces(line=dict(width=2.8), marker=dict(size=6))
        fig_hour.update_xaxes(dtick=1, tickmode="linear", range=[0, 23])
        render_chart(fig_hour, 355)
    with col_b:
        top_products = (
            agg["product"].sort_values(category_metric, ascending=False)
            .groupby("store_location", group_keys=False).head(5)
        )
        # If one store is selected, show its top products; otherwise compare top products by store.
        if selected_store != "All stores":
            top_products = top_products[top_products["store_location"].eq(selected_store)].head(10)
        else:
            top_products = top_products.head(12)
        if not top_products.empty:
            product_chart = px.bar(
                top_products.sort_values(category_metric),
                x=category_metric, y="product_detail", color="store_location",
                orientation="h", barmode="group",
                color_discrete_sequence=["#65AEFF", "#4DD6D1", "#A99AFB"],
                labels={category_metric: store_label, "product_detail": "Product", "store_location": "Store"},
                title="Top product movement",
            )
            render_chart(product_chart, 355)
        else:
            st.info("No product-level detail is available.")

    st.caption("Gross revenue is quantity × unit price. Currency, cost of goods and discounts are not supplied; this is not profit.")
    download_frame(store_summary, "store_performance_summary.csv", "Download store scorecard")


# =============================================================================
# PAGE 2 — Forecast studio
# =============================================================================
elif active_page == page_options[1]:
    section_heading(
        "Predictive workspace", "Sales forecast studio",
        f"{target_label} · {horizon}-day horizon · {model_choice} · {missing_policy}. Generate store-level forecasts and inspect uncertainty once dated history is available."
    )
    if not date_ready:
        render_forecast_locked(
            quality, selected_date_coverage, selected_unique_dates,
            horizon, target_label, model_choice, missing_policy,
        )
    else:
        bundle, error = safe_forecast(
            prepared, tuple(selected_stores), target, horizon, model_choice, missing_policy, "D"
        )
        if error:
            status_box("warning", "Forecast could not be generated", error)
            st.markdown("Check that each selected store has sufficient dated history for the selected model.")
        else:
            fc = bundle.forecast.copy()
            fc["timestamp"] = pd.to_datetime(fc["timestamp"])
            metric = "transaction_qty" if target == "quantity" else "gross_revenue"
            history_parts = []
            for store in selected_stores:
                hist = (
                    prepared.loc[prepared["store_location"].eq(store)]
                    .dropna(subset=["transaction_date"])
                    .groupby("transaction_date")[metric].sum()
                    .rename("actual").reset_index()
                )
                hist["store_location"] = store
                history_parts.append(hist)
            historical = pd.concat(history_parts, ignore_index=True) if history_parts else pd.DataFrame()

            fig = go.Figure()
            palette = ["#65AEFF", "#4DD6D1", "#A99AFB"]
            for index, store in enumerate(selected_stores):
                color = palette[index % len(palette)]
                hist = historical[historical["store_location"].eq(store)].sort_values("transaction_date").tail(120)
                future = fc[fc["store_location"].eq(store)].sort_values("timestamp")
                fig.add_trace(go.Scatter(
                    x=hist["transaction_date"], y=hist["actual"], mode="lines",
                    name=f"{store} · actual", line=dict(color=color, width=2),
                ))
                fig.add_trace(go.Scatter(
                    x=future["timestamp"], y=future["upper_90"], mode="lines",
                    line=dict(width=0, color=color), showlegend=False, hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=future["timestamp"], y=future["lower_90"], mode="lines",
                    line=dict(width=0, color=color), fill="tonexty",
                    fillcolor="rgba(101,174,255,.13)", name=f"{store} · 90% range", hoverinfo="skip",
                ))
                fig.add_trace(go.Scatter(
                    x=future["timestamp"], y=future["forecast"], mode="lines+markers",
                    name=f"{store} · forecast", line=dict(color=color, width=3, dash="dash"), marker=dict(size=5),
                ))
            fig.add_vline(x=fc["timestamp"].min(), line_dash="dot", line_color="#8296B1")
            fig.update_layout(
                title=f"Historical context and next {horizon} days",
                xaxis_title="Date",
                yaxis_title="Units sold" if target == "quantity" else "Gross revenue",
                hovermode="x unified",
            )
            render_chart(fig, 470)
            chosen_models = " · ".join(f"{store}: {model}" for store, model in bundle.selected_models.items())
            status_box(
                "info", "Model and interval interpretation",
                f"Selected model(s): {chosen_models}. The shaded 90% range is based on chronological holdout residuals; it is an empirical planning interval, not a guarantee.",
            )
            display_fc = fc.rename(columns={
                "timestamp": "Forecast date", "store_location": "Store",
                "forecast": "Point forecast", "lower_90": "Lower 90%", "upper_90": "Upper 90%",
                "model": "Model",
            })[["Forecast date", "Store", "Point forecast", "Lower 90%", "Upper 90%", "Model"]]
            st.markdown("### Forecast detail")
            st.dataframe(
                display_fc.style.format({
                    "Point forecast": "{:,.2f}", "Lower 90%": "{:,.2f}", "Upper 90%": "{:,.2f}"
                }), width="stretch", hide_index=True, height=420,
            )
            download_frame(fc, "store_sales_forecast.csv", "Download forecast CSV")


# =============================================================================
# PAGE 3 — Demand heatmap
# =============================================================================
elif active_page == page_options[2]:
    section_heading("Demand distribution", "Hourly demand heatmap", "See which hours carry the most transaction volume across the selected stores.")
    if not date_ready:
        status_box(
            "info", "Historical heatmap",
            "Values are cumulative across all supplied records. They are not average daily demand because the workbook has no transaction date.",
        )
        heatmap_data = historical_heatmap_data(prepared, selected_stores, target)
        if heatmap_data.empty:
            st.info("No hourly transaction records are available for the selected stores.")
        else:
            matrix = heatmap_data.pivot_table(
                index="store_location", columns="hour", values=target,
                aggfunc="sum", fill_value=0,
            ).reindex(columns=range(24), fill_value=0)
            heat = px.imshow(
                matrix, aspect="auto", color_continuous_scale="Tealgrn",
                labels={"x": "Hour of day", "y": "Store", "color": target_label},
                title=f"Historical cumulative {target_label.lower()} by store and hour",
            )
            heat.update_xaxes(tickmode="linear", dtick=1)
            render_chart(heat, max(350, 130 + 75 * len(matrix)))
            download_frame(heatmap_data, "historical_hourly_demand.csv", "Download hourly data")
    else:
        hourly_bundle, error = safe_forecast(
            prepared, tuple(selected_stores), target, horizon, model_choice, missing_policy, "h"
        )
        if error:
            status_box("warning", "Hourly forecast is not available", error)
            st.caption("Hourly forecasting needs a longer continuous dated history than daily forecasting. Check store opening hours and missing-interval settings.")
        else:
            active_hours = {
                store: sorted(
                    prepared.loc[prepared["store_location"].eq(store), "hour"]
                    .dropna().astype(int).unique().tolist()
                )
                for store in selected_stores
            }
            matrix = future_heatmap_matrix(hourly_bundle.forecast, active_hours, selected_stores)
            if matrix.empty:
                st.info("No future hourly values are available for the selected stores and observed operating hours.")
            else:
                heat = px.imshow(
                    matrix, aspect="auto", color_continuous_scale="Tealgrn",
                    labels={"x": "Hour of day", "y": "Store / forecast date", "color": target_label},
                    title=f"Predicted hourly {target_label.lower()} · next {horizon} days",
                )
                heat.update_xaxes(tickmode="linear", dtick=1)
                render_chart(heat, max(390, min(850, 200 + len(matrix) * 17)))
                download_frame(hourly_bundle.forecast, "future_hourly_demand.csv", "Download hourly forecast")
            st.caption("The future heatmap only displays hours observed in historical records. Confirm store opening calendars before operational use.")


# =============================================================================
# PAGE 4 — Model lab
# =============================================================================
elif active_page == page_options[3]:
    section_heading("Model intelligence", "Model selection & comparison", "Benchmark simple baselines against a feature-based model using a chronological holdout.")
    if not date_ready:
        render_forecast_locked(
            quality, selected_date_coverage, selected_unique_dates,
            horizon, target_label, model_choice, missing_policy,
        )
        st.markdown("### Candidate models")
        model_table = pd.DataFrame([
            {"Model": "Naive", "Approach": "Last observed value", "Role": "Simple baseline"},
            {"Model": "Seasonal Naive", "Approach": "Repeat previous daily/weekly cycle", "Role": "Seasonality baseline"},
            {"Model": "Moving Average", "Approach": "Average of recent observations", "Role": "Smoothed baseline"},
            {"Model": "Gradient Boosting", "Approach": "Lag, rolling and calendar features", "Role": "Advanced regression model"},
        ])
        st.dataframe(model_table, width="stretch", hide_index=True, height=235)
        st.caption("Evaluation metrics when dated data is available: MAE, RMSE, WAPE, MAPE and peak capture.")
    else:
        comparison, error = safe_forecast(
            prepared, tuple(selected_stores), target, horizon, "Auto-select best", missing_policy, "D"
        )
        if error:
            status_box("warning", "Benchmark could not be completed", error)
        else:
            metrics = comparison.metrics.copy()
            valid_metrics = metrics[metrics["Status"].eq("OK")].copy()
            if valid_metrics.empty:
                st.warning("No model completed the chronological holdout for this selection.")
            else:
                left, right = st.columns([1.3, 1], gap="large")
                with left:
                    fig = px.bar(
                        valid_metrics, x="Store", y="WAPE_pct", color="Model", barmode="group",
                        color_discrete_sequence=["#65AEFF", "#4DD6D1", "#F3BC68", "#A99AFB"],
                        title="Chronological holdout · WAPE by model",
                        labels={"WAPE_pct": "WAPE (%)"},
                    )
                    render_chart(fig, 390)
                with right:
                    selected_frame = pd.DataFrame([
                        {"Store": store, "Recommended model": model}
                        for store, model in comparison.selected_models.items()
                    ])
                    st.markdown("### Recommended model")
                    st.dataframe(selected_frame, width="stretch", hide_index=True, height=210)
                    st.markdown("### How to read the metrics")
                    st.markdown(
                        "- **MAE / RMSE:** lower is better.\n"
                        "- **WAPE / MAPE:** percentage error; lower is better.\n"
                        "- **Peak capture:** overlap among the top 10% busiest holdout intervals; higher is better.\n"
                        "- MAPE omits zero-actual intervals."
                    )
                st.markdown("### Full benchmark results")
                st.dataframe(
                    metrics.style.format({
                        "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "WAPE_pct": "{:.2f}",
                        "MAPE_pct": "{:.2f}", "Peak_capture_pct": "{:.1f}",
                    }, na_rep="—"),
                    width="stretch", hide_index=True, height=330,
                )
                download_frame(metrics, "model_comparison.csv", "Download model comparison")


# =============================================================================
# PAGE 5 — Data health
# =============================================================================
elif active_page == page_options[4]:
    section_heading("Source diagnostics", "Data quality & forecast readiness", "Review source completeness, validation outcomes, column types and product consistency.")
    quality_for_view = dict(quality)
    quality_for_view["selected_store_date_coverage_pct"] = round(selected_date_coverage, 2)
    quality_for_view["forecast_ready_for_selected_stores"] = date_ready
    quality_frame = make_quality_frame(quality_for_view)
    q1, q2, q3, q4 = st.columns(4, gap="medium")
    with q1:
        st.metric("Raw rows", fmt_num(quality.get("raw_rows", 0)))
    with q2:
        st.metric("Valid rows", fmt_num(quality.get("valid_rows", 0)))
    with q3:
        st.metric("Rows removed", fmt_num(quality.get("removed_rows", 0)))
    with q4:
        st.metric("Date coverage", f"{quality.get('date_coverage_pct', 0):.1f}%")

    st.markdown("### Validation report")
    st.dataframe(quality_frame, width="stretch", hide_index=True, height=390)

    st.markdown("### Uploaded source schema")
    source_schema = pd.DataFrame({
        "Column": raw.columns.astype(str),
        "Data type": raw.dtypes.astype(str).values,
        "Non-null values": raw.notna().sum().values,
        "Null values": raw.isna().sum().values,
    })
    st.dataframe(source_schema, width="stretch", hide_index=True, height=420)

    with st.expander("View analysis-ready schema (including derived fields)", expanded=False):
        prepared_schema = pd.DataFrame({
            "Column": prepared.columns.astype(str),
            "Data type": prepared.dtypes.astype(str).values,
            "Non-null values": prepared.notna().sum().values,
            "Null values": prepared.isna().sum().values,
        })
        st.dataframe(prepared_schema, width="stretch", hide_index=True, height=420)

    # Show specific product-price inconsistencies for review, never auto-correct them.
    price_variation = (
        prepared.groupby("product_id", as_index=False, observed=True)
        .agg(
            product_detail=("product_detail", "first"),
            product_categories=("product_category", "nunique"),
            unique_prices=("unit_price", "nunique"),
            min_price=("unit_price", "min"),
            max_price=("unit_price", "max"),
        )
    )
    price_variation = price_variation[price_variation["unique_prices"] > 1].sort_values("unique_prices", ascending=False)
    with st.expander("Review product IDs with multiple recorded prices", expanded=False):
        if price_variation.empty:
            st.success("No product price variations were found.")
        else:
            st.caption("Price differences may be legitimate by store or time. They are flagged for review, not overwritten.")
            st.dataframe(price_variation, width="stretch", hide_index=True, height=300)
            download_frame(price_variation, "product_price_variations.csv")

    if date_ready:
        status_box("success", "Forecast readiness", "The selected date field has sufficient date coverage for time-series validation. Review operating hours and source completeness before interpreting missing intervals as zero sales.")
    else:
        status_box("warning", "Historical analytics ready; forecasting not ready", "Add one genuine transaction_date (YYYY-MM-DD) per transaction. Do not derive dates from the year column.")
    download_frame(quality_frame, "data_quality_report.csv", "Download quality report")


# =============================================================================
# Footer
# =============================================================================
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<div class='small-footer'>AFFICIONADO COFFEE ROASTERS · DEMAND INTELLIGENCE · MANAGEMENT DECISION SUPPORT<br>Forecasts are estimates, not guarantees. Validate operating calendars, product availability and staffing capacity before acting.</div>",
    unsafe_allow_html=True,
)
