# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Phase 4 complete (feature set approved: V7, 24 features). Next: Phase 5 — Build & Train Models (plan first, then implement).**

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
- Phase 4: created/executed `notebooks/04_preprocessing_and_features.ipynb` (A-H complete) and reusable code in `src/features.py` (feature lists, engineered features, V0-V8 variants, split helper, forbidden-column assertion) and `src/pipeline.py` (preprocessor/pipeline builders, `QuantileClipper` for the ADR check). Locked the final feature set V7 (24 features) after approval; logged Decisions #28-#35. Saved 3 figures (`reports/figures/04_*.png`) and `data/processed/split_indices.csv` (git-ignored, regenerable).

## Next Steps (Phase 5)
1. Propose a short Phase 5 plan before coding: the three algorithms (Logistic Regression, Random Forest, XGBoost) plus `DummyClassifier` reference, default baselines first, tuning ranges and search budget, and the comparison procedure (same folds, same pipeline).
2. Get human approval for the choices with alternatives: hyperparameter grids and search budget, whether to test `class_weight='balanced'` / `scale_pos_weight` for the tree models (Section G of Phase 4 showed weighting moves the threshold, not the ranking), and how to present the default-vs-tuned comparison.
3. Create `notebooks/05_modeling.ipynb`; reuse `src/features.py` (`FEATURE_SETS["V7_totals_no_channel"]`) and `src/pipeline.py`; fit only on training rows using the saved split indices.
4. Report CV scores (F1 for the canceled class as primary, ROC-AUC and PR-AUC as support), runtime and model complexity; record default vs tuned results.
5. Run the duplicate-robust comparison with `GroupKFold` (Decision #36): identical rows grouped together on the 24 V7 feature columns, same four models, same metrics, reported next to the `StratifiedKFold` numbers.
6. Select the candidate model on CV evidence only; the test set stays untouched until Phase 6.
7. Update docs and handle git at the end of the phase.

## Open Questions
- **Decided (Decision #14), Phase 1/2 evidence consistent:** `booking_changes` remains FORBIDDEN.
- **Decided (Decision #15), Phase 1/2 evidence consistent:** `days_in_waiting_list` remains a FEATURE.
- **Decided (Decision #16, reaffirmed in Phase 3 Decision #27):** `country` remains FORBIDDEN by default. No feature inclusion without a new explicit decision.
- **Decided (Decision #17), implemented in Phase 2:** raw `agent`/`company` removed from cleaned data; `has_agent`/`has_company` kept.
- **Decided (Decision #18, protocol fixed by Decision #37), for Phase 6:** duplicates kept (31,997 exact duplicate rows in cleaned data). Phase 6 reports test metrics on the full test set and on the deduplicated subset (15,337 rows with no exact copy in train).
- **Decided (Decision #36), Phase 5:** duplicate-robust comparison with `GroupKFold` over identical rows (key = 24 V7 feature columns only), alongside the standard `StratifiedKFold` numbers.
- **Decided (Decision #34), Phase 4:** final feature set is V7 (24 features). Engineered features kept: `has_previous_cancellation`, `arrival_weekday`, `total_nights`, `total_guests`. Rejected: `has_children` (RF CV F1 0.8008 vs 0.8013).
- **Decided (Decision #34), Phase 4:** `distribution_channel` dropped as redundant with `market_segment`; stay-night and guest components replaced by `total_nights`/`total_guests` to remove exact collinearity; `arrival_date_year`/`week_number`/`day_of_month` kept because dropping them costs 0.5-0.8 pp of RF F1.
- **Decided (Decision #32), Phase 4:** ADR stays raw; the train-only p99 cap was tested and rejected (+0.0004 F1).
- **Decided (Decision #33), Phase 4:** no resampling and no class weights locked into the feature set; `class_weight='balanced'` (LR F1 0.6990 -> 0.7139, ROC-AUC unchanged) is to be compared during Phase 5 tuning and Phase 7 threshold choice.
- **Open for Phase 5:** how much tuning budget to spend on tree ensembles given RF already scores ~0.80 CV F1 against LR's ~0.70; whether XGBoost changes that picture.
- **Open for Phase 6 (Decision #37):** 8,505 of 23,842 test rows (35.67%) are exact duplicates of training rows, so test metrics will be optimistic; report the full-test numbers and the deduplicated-subset numbers side by side, both labelled, with row counts and class balance.
- **Known limitation for Phase 6/8:** `arrival_date_year` is in the model (it improves CV F1) but is not a real user input; the app will supply a recent year and the report must note the 2015-2017 training window.
- **Code placement note:** Phase 2 cleaning logic is currently implemented in `notebooks/02_data_cleaning.ipynb` (reproducible, executed). `src/cleaning.py` is still a placeholder; moving reusable cleaning code into `src/` is optional cleanup (not blocking). In Phase 4/5, implement reusable logic in `src/features.py` and `src/pipeline.py` (used by notebooks/app).

## Session History
- 2026-03-11: Setup session completed (project structure + documentation + placeholders created; no analysis started).
- 2026-03-11: Applied team setup decisions (prediction moment = booking confirmation; resolved DECIDE columns; updated config/docs/log; no analysis started).
- 2026-04-09: Phase 1 completed (data understanding only). Recorded CC BY 4.0 license in `data/README.md`; created/executed `notebooks/01_problem_and_data_understanding.ipynb`; saved `reports/figures/01_target_balance.png`; documented evidence (119,390x32, 37.04% canceled, missingness/duplicates/ADR/zero-guest risks, leakage/ID flags). No data cleaning or modeling performed.
- 2026-04-09: Phase 2 completed (data cleaning). Created/executed `notebooks/02_data_cleaning.ipynb`; saved `data/processed/hotel_bookings_clean.csv` (119,208 rows x 32 cols). Logged Decisions #20-#25. Dropped 180 zero-guest + 1 negative ADR + 1 ADR=5400 rows (evidence-based); filled/cast `children`; standardized `meal` Undefined->SC; added `has_agent`/`has_company` and dropped raw IDs. Kept 31,997 exact duplicates (Decision #18). No modeling/EDA beyond cleaning evidence.
- 2026-04-09: Phase 3 completed (EDA). Created/executed `notebooks/03_eda.ipynb`; saved 13 figures (`reports/figures/03_*.png`). Covered A-D: univariate, bivariate (lead time, deposit quirk, hotel/segment/channel, guest history, requests/parking/ADR, time shift, agent/company, country), correlation/VIF/rare categories/unusual combos, and 4 evidence-based insights. Confirmed `country` stays excluded (Decision #27); used `reservation_status` only as labeled diagnostic (Decision #26). No modeling/preprocessing pipeline built.
- 2026-04-09: Documentation cleanup pass for session handoff (updated README/data dictionary/progress/report/setup brief/config comments; clarified Phase 2 code is in notebook and `src/cleaning.py` is optional cleanup; no data/analysis changes).
- 2026-04-09: Added `docs/06_phase_guide.md` (all-phases map/description) and linked it from README for new-session handoff.
- 2026-12-09: Phase 4 completed (preprocessing & feature engineering). Created/executed `notebooks/04_preprocessing_and_features.ipynb` (A-H); wrote `src/features.py` and `src/pipeline.py`; ran a 9-variant x 2-model 5-fold ablation on training rows only; locked V7 (24 features) after approval (Decision #34); measured duplicate overlap 8,505/23,842 (35.67%, Decision #35); saved 3 figures and `data/processed/split_indices.csv`. No test-set scoring and no modeling/tuning performed.
- 2026-12-09: Documented the duplicate-robust validation protocol: `GroupKFold` check in Phase 5 (Decision #36) and dual test reporting in Phase 6, full set + deduplicated subset of 15,337 rows (Decision #37). Updated progress, report section 5 and data dictionary to point at both. No code or analysis changes.
