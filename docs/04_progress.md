# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Phase 3 complete (initial pass). Next: Phase 4 — Preprocessing & Feature Engineering (plan first, then implement).**

## Done
- Created project folder structure (`docs/`, `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `reports/figures/`, `app/`).
- Added `.gitkeep` files for empty tracked folders (`data/raw/`, `data/processed/`, `models/`, `reports/figures/`).
- Wrote setup documentation: `AGENTS.md`, `README.md`, `requirements.txt`, `.gitignore`, and all `docs/` starter files.
- Wrote `src/config.py` with paths, constants, target, forbidden columns, and DECIDE columns.
- Created placeholder module files in `src/` and `app/streamlit_app.py` (docstring + TODO only).
- Confirmed dataset is present at `data/raw/hotel_bookings.csv` (raw file not modified).
- Recorded confirmed license in `data/README.md` (CC BY 4.0, Kaggle page + Antonio et al. 2019 citation).
- Phase 1: created/executed `notebooks/01_problem_and_data_understanding.ipynb`; saved `reports/figures/01_target_balance.png`; documented structure/target/leakage/quality risks.
- Phase 2: created/executed `notebooks/02_data_cleaning.ipynb`; saved cleaned dataset to `data/processed/hotel_bookings_clean.csv` (raw untouched). Applied approved decisions #20–#25 (drop 180 zero-guest rows, drop 1 negative ADR row, drop 1 ADR=5400 row with evidence, fill/cast `children`, standardize `meal` Undefined->SC, create `has_agent`/`has_company` and drop raw IDs). Kept duplicates per #18.
- Phase 3: created/executed `notebooks/03_eda.ipynb` (A-D complete). Saved 13 figures to `reports/figures/03_*.png`. Investigated Non Refund deposit quirk (diagnostic-only use of `reservation_status`, Decision #26) and confirmed country exclusion (Decision #27). Documented 4 evidence-based insights for Phase 4.

## Next Steps (Phase 4)
1. Propose a short Phase 4 plan (before any code): feature selection, feature engineering, train/test split, preprocessing pipeline (ColumnTransformer + Pipeline), imbalance handling options, and what to compare with/without engineered features.
2. Get human approval for any Phase 4 choices with alternatives (e.g., drop/keep `arrival_date_*` granularity, create `total_nights`/`total_guests`/`is_family`/`has_previous_cancellation` flags, rare-category grouping, scaling/log transform for skewed numerics, class_weight vs no imbalance handling).
3. Create `notebooks/04_preprocessing_and_features.ipynb` and implement reusable code in `src/features.py` / `src/pipeline.py` where appropriate.
4. Fit all learned transforms on training data only (pipeline). No leakage.
5. Save processed artifacts/metadata as needed; update docs and handle git.

## Open Questions
- **Decided (Decision #14), Phase 1/2 evidence consistent:** `booking_changes` remains FORBIDDEN.
- **Decided (Decision #15), Phase 1/2 evidence consistent:** `days_in_waiting_list` remains a FEATURE.
- **Decided (Decision #16, reaffirmed in Phase 3 Decision #27):** `country` remains FORBIDDEN by default. No feature inclusion without a new explicit decision.
- **Decided (Decision #17), implemented in Phase 2:** raw `agent`/`company` removed from cleaned data; `has_agent`/`has_company` kept.
- **Decided (Decision #18), still open for Phase 6:** duplicates kept (31,997 exact duplicate rows remain in cleaned data). Run deduplicated-test sanity check in Phase 6.
- **Phase 4 decision needed:** Which engineered features to add (candidates: `total_nights`, `total_guests`, `is_family`/`has_children_flag`, `is_repeated_guest` already exists, `previous_cancellations_flag`)? Compare with/without where feasible.
- **Phase 4 decision needed:** How to handle multicollinearity/redundancy (`market_segment` vs `distribution_channel`; stay-night components vs total nights; arrival date fields). Use evidence from VIF/correlation.
- **Phase 4 decision needed:** ADR treatment for Logistic Regression (keep raw + scaling only, or add train-only cap/transform in pipeline)? Decision #22 allows reconsideration in Phase 4.
- **Phase 4 decision needed:** Class imbalance handling (none vs `class_weight='balanced'` for LR/RF; XGBoost `scale_pos_weight`) — evaluate on CV, do not leak into validation.
- **Code placement note:** Phase 2 cleaning logic is currently implemented in `notebooks/02_data_cleaning.ipynb` (reproducible, executed). `src/cleaning.py` is still a placeholder; moving reusable cleaning code into `src/` is optional cleanup (not blocking). In Phase 4/5, implement reusable logic in `src/features.py` and `src/pipeline.py` (used by notebooks/app).

## Session History
- 2026-03-11: Setup session completed (project structure + documentation + placeholders created; no analysis started).
- 2026-03-11: Applied team setup decisions (prediction moment = booking confirmation; resolved DECIDE columns; updated config/docs/log; no analysis started).
- 2026-04-09: Phase 1 completed (data understanding only). Recorded CC BY 4.0 license in `data/README.md`; created/executed `notebooks/01_problem_and_data_understanding.ipynb`; saved `reports/figures/01_target_balance.png`; documented evidence (119,390x32, 37.04% canceled, missingness/duplicates/ADR/zero-guest risks, leakage/ID flags). No data cleaning or modeling performed.
- 2026-04-09: Phase 2 completed (data cleaning). Created/executed `notebooks/02_data_cleaning.ipynb`; saved `data/processed/hotel_bookings_clean.csv` (119,208 rows x 32 cols). Logged Decisions #20-#25. Dropped 180 zero-guest + 1 negative ADR + 1 ADR=5400 rows (evidence-based); filled/cast `children`; standardized `meal` Undefined->SC; added `has_agent`/`has_company` and dropped raw IDs. Kept 31,997 exact duplicates (Decision #18). No modeling/EDA beyond cleaning evidence.
- 2026-04-09: Phase 3 completed (EDA). Created/executed `notebooks/03_eda.ipynb`; saved 13 figures (`reports/figures/03_*.png`). Covered A-D: univariate, bivariate (lead time, deposit quirk, hotel/segment/channel, guest history, requests/parking/ADR, time shift, agent/company, country), correlation/VIF/rare categories/unusual combos, and 4 evidence-based insights. Confirmed `country` stays excluded (Decision #27); used `reservation_status` only as labeled diagnostic (Decision #26). No modeling/preprocessing pipeline built.
- 2026-04-09: Documentation cleanup pass for session handoff (updated README/data dictionary/progress/report/setup brief/config comments; clarified Phase 2 code is in notebook and `src/cleaning.py` is optional cleanup; no data/analysis changes).
- 2026-04-09: Added `docs/06_phase_guide.md` (all-phases map/description) and linked it from README for new-session handoff.
