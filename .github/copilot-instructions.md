# Copilot / AI Assistant Instructions for Dallas Crime Dashboard

This file gives focused, actionable guidance so an AI coding agent (or human reviewer) can be productive immediately in this repository.

Short version
- Project type: single-file Streamlit app (`app.py`) visualizing a local CSV (`Police_Arrests_20260121.csv`).
- Run locally: create a venv, `pip install -r requirements.txt`, then `streamlit run app.py`.

Important files and concepts
- `app.py`: the whole app lives here. Key sections:
  - Config constants: `DATA_PATH`, `BEATS_GEOJSON_URL`.
  - Data loading helpers: `load_arrests(path)` and `load_beats_geojson(url)` (both cached with `@st.cache_data`).
  - Core analytics: `hotspot_stability(counts, area_col, month_col, count_col, hotspot_quantile=0.9)` — this computes per-area hotspot stability over months.
  - UI: Streamlit controls (sidebar filters), KPIs, Altair charts, and a pydeck `GeoJsonLayer` for beat choropleth.

Data conventions and assumptions
- Expected CSV column names: `ArArrestDate` (datetime), `ArLBeat`, `ArLDistrict`, `ArLZip`, `DrugRelated`, and demographic columns like `Race`, `Ethnic`, `Sex` if present.
- `load_arrests` normalizes dates, creates `month`, coerces geography columns to string, and creates `DrugRelated_norm` (boolean/NaN). When adding new data, follow these naming conventions or update loader logic.

External integrations
- City of Dallas GIS ArcGIS REST: `BEATS_GEOJSON_URL` returns GeoJSON. The app expects a beat identifier property in each feature — candidate keys are `BEAT`, `Beat`, or `beat` (see `candidate_props` in `app.py`).
- Network calls use `requests.get(..., timeout=60)` and `r.raise_for_status()` — handle exceptions when changing network logic.

Editing & common change patterns
- Change data path: update `DATA_PATH` at top of `app.py` or make it a Streamlit config input if you need runtime selection.
- If GeoJSON beat id isn't found, update `candidate_props` (list near where geojson is inspected) to the correct property name — the app warns and prints first properties when it cannot find a match.
- Prefer small, localized edits inside `app.py`. This repo is intentionally minimal; adding new modules is fine, but keep Streamlit app importable (avoid running side-effects at import time).

Performance & caching
- Both data loaders are decorated with `@st.cache_data(show_spinner=False)`. Keep deterministic behavior: avoid embedding non-serializable objects in cached returns, and bump cache keys if loader logic changes.

Testing / running locally
- Recommended steps (macOS/zsh):
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  streamlit run app.py
  ```
- If you change requirements, update `requirements.txt` and rerun the install step.

Conventions and gotchas specific to this repo
- Minimal single-file app: changes should aim to keep `app.py` readable — it's the canonical source of truth.
- Column name fallbacks: `load_arrests` errors when `ArArrestDate` is missing; search for that string when adapting to other datasets.
- Mapping color: the code precomputes `fill_color` as `[r,g,b,a]` with alpha scaled up to a cap of 500 arrests. If you change the color logic, keep the `a` channel value in 0–255.
- Don't remove or change the `hotspot_stability` semantics without updating the textual caption in the UI — it's visible to users.

PR guidance for AI agents
- Make one logical change per PR with short description (what, why, testing steps).
- If modifying data loading or network endpoints, include a short local test plan (e.g., sample CSV and a saved GeoJSON stub) so reviewers can run without external network calls.

If anything here is unclear or you'd like more examples (e.g., a suggested module split or unit-test harness), tell me which area to expand.
