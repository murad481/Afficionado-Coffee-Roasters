# Changelog — Forecast Controls Release

## 1.1
- Kept forecast model, missing interval and horizon controls active in historical-only mode.
- Added readable model labels and explanations.
- Added configuration summary and date-template download to Forecast Studio.
- Added horizon-aware date readiness and holdout validation.
- Improved interpolation to fill internal gaps only.
- Prevented irregular `Keep missing` series from reaching lag-based forecasting.
- Limited hourly predictions outside the store's historically observed transaction hours to zero.
- Added tests for interpolation, inactive hours and 30-day holdout coverage.
