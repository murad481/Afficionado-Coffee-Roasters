# Changelog

## Dashboard release 2.0

- Replaced the tab body execution pattern with a single active-page navigation to avoid hidden-page work on reruns.
- Rebuilt the five dashboard pages with consistent dark executive styling and clearer page hierarchy.
- Fixed category quantity/revenue chart aggregation to read the aggregated category frame rather than the raw transaction frame.
- Added source schema and analysis-ready schema as separate views in Data Health.
- Added selected-store date coverage checks; forecast controls remain disabled when selected stores do not have reliable date coverage.
- Hardened source column normalization, alias handling, optional year/store/product descriptors, date parsing, Excel serial date support, and non-finite numeric validation.
- Added clearer handling for insufficient dated history, missing model dependencies, empty selections, and upload failures.
- Updated Streamlit sizing calls to the current `width` API.
- Added automated engine tests and a real-workbook validation script.
