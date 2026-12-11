# Afficionado Coffee Roasters — Forecast Controls Release

A dark-mode Streamlit demand-intelligence dashboard with configurable forecasting controls.

## What is fixed

- Forecast Model selector is always visible and selectable; it no longer appears greyed out just because the current workbook has no transaction date.
- Missing Interval Treatment selector is always visible and selectable.
- Forecast Horizon is active from 1 to 30 days and displays the planning band:
  - 1–7 days: short-term
  - 8–13 days: transition window
  - 14–30 days: medium-term
- Forecast Studio displays the current configuration and a dated-transaction CSV template when forecasting is locked.
- Model Lab lists and explains all supported models while waiting for dated observations.
- Forecast readiness is store-specific and horizon-aware. Each selected store needs at least 95% date coverage and enough distinct dates for the chosen holdout horizon.
- Missing-interval interpolation fills internal gaps only; it does not extrapolate leading/trailing gaps.
- Hourly forecasts keep hours never observed for a store at zero rather than inventing overnight demand.
- `Keep missing` is rejected by the engine because dropping missing timestamps breaks regular lag intervals.

## Supported models

1. **Auto-select best** — compares valid candidates on a chronological holdout and chooses the lowest WAPE per store.
2. **Naive** — repeats the most recently observed value.
3. **Seasonal Naive** — repeats the previous daily or weekly cycle.
4. **Moving Average** — uses the recent rolling mean.
5. **Gradient Boosting** — uses lag, rolling and calendar features.

## Missing interval policies

- **Zero fill**: replaces missing intervals with zero. Use only if the store was open and transaction capture is complete; a missing extract must not be mistaken for zero demand.
- **Time interpolation**: estimates internal gaps between observed timestamps. It does not extrapolate edge gaps. Hours never represented in a store's transaction history are treated as outside observed hours and set to zero for hourly series. Confirm the real operating calendar before relying on this assumption.

## Important source-data limitation

The bundled workbook has 149,116 transactions, a `year` column and transaction time, but no full `transaction_date`. The app therefore supports historical analytics immediately, while chronological model training and future forecasts remain locked until real dates are provided. Never generate artificial dates from the year field.

For the selected forecast horizon `H`, the daily model readiness check requires at least `64 + max(7, H)` unique dates per selected store and at least 95% date coverage. This allows 14 days of feature warm-up, 50 usable Gradient Boosting training rows, and a chronological holdout at least as long as the selected forecast horizon.

## Windows setup

1. Extract this folder to a normal local directory.
2. Open this folder in VS Code.
3. Double-click `setup_windows.bat` once, or run:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   streamlit run app.py
   ```

   Or double-click `run_dashboard.bat`.

5. Open `http://localhost:8501` if the browser does not open automatically.

## Validation

```powershell
python validate_project.py
python -m pytest -q
```

The tests use a separate synthetic dated dataset only to exercise forecasting mechanics. It is not mixed into the bundled business workbook or shown as real business performance.
