# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Phase 2 complete (initial pass). Next: Phase 3 — EDA (plan first, then implement).**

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

## Next Steps (Phase 3)
1. Propose a short Phase 3 EDA plan (before any code): univariate, bivariate, multivariate/quality checks, and which figures to save.
2. Get human approval for the plan and any EDA-driven choices (e.g., whether to investigate but still keep `country` excluded; how to handle redundancy like `market_segment` vs `distribution_channel`).
3. Create `notebooks/03_eda.ipynb` using `data/processed/hotel_bookings_clean.csv` (read-only).
4. Include required EDA sections (A-D): distributions/boxplots/count plots, correlation/target relationships/group summaries, multicollinearity/rare categories/invalid combinations, and at least 3 evidence-based findings.
5. Save figures to `reports/figures/` with clear names (`03_...png`).
6. Update docs/decisions/requirements/report and handle git at session end.

## Open Questions
- **Decided (Decision #14), Phase 1/2 evidence consistent:** `booking_changes` remains FORBIDDEN.
- **Decided (Decision #15), Phase 1/2 evidence consistent:** `days_in_waiting_list` remains a FEATURE.
- **Decided (Decision #16), verify in Phase 3:** `country` remains FORBIDDEN by default. Phase 3 must investigate cancellation rate by country and missingness, but must not add `country` as a feature without a new approved decision.
- **Decided (Decision #17), implemented in Phase 2:** raw `agent`/`company` removed from cleaned data; `has_agent`/`has_company` kept.
- **Decided (Decision #18), still open for Phase 6:** duplicates kept (31,997 exact duplicate rows remain in cleaned data). Run deduplicated-test sanity check in Phase 6.
- **Phase 4 note (Decision #22):** train-only ADR capping/transform can be reconsidered in Phase 4 if Logistic Regression is sensitive to remaining high ADR values.

## Session History
- 2026-03-11: Setup session completed (project structure + documentation + placeholders created; no analysis started).
- 2026-03-11: Applied team setup decisions (prediction moment = booking confirmation; resolved DECIDE columns; updated config/docs/log; no analysis started).
- 2026-04-09: Phase 1 completed (data understanding only). Recorded CC BY 4.0 license in `data/README.md`; created/executed `notebooks/01_problem_and_data_understanding.ipynb`; saved `reports/figures/01_target_balance.png`; documented evidence (119,390x32, 37.04% canceled, missingness/duplicates/ADR/zero-guest risks, leakage/ID flags). No data cleaning or modeling performed.
- 2026-04-09: Phase 2 completed (data cleaning). Created/executed `notebooks/02_data_cleaning.ipynb`; saved `data/processed/hotel_bookings_clean.csv` (119,208 rows x 32 cols). Logged Decisions #20-#25. Dropped 180 zero-guest + 1 negative ADR + 1 ADR=5400 rows (evidence-based); filled/cast `children`; standardized `meal` Undefined->SC; added `has_agent`/`has_company` and dropped raw IDs. Kept 31,997 exact duplicates (Decision #18). No modeling/EDA beyond cleaning evidence.
