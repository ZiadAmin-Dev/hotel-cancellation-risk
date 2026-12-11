# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Project COMPLETE — Phase 8 (Application & Deployment) finished on 2026-12-11.** The Streamlit prototype, tracked model artifact and metadata, pinned dependencies, eight AppTest checks, deployment guide and full documentation are in place. No online deployment was performed (by team decision). **Next:** final submission audit, presentation/defense, and any deployment the team chooses to do itself.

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
- Phase 5 (complete 2026-12-10): wrote `src/modeling.py` (model factories, CV evaluation, search spaces, duplicate groups, complexity summaries) and executed `notebooks/05_modeling.ipynb` (29 cells: A data/groups, B algorithm justification, C baselines, D LR tuning, E RF tuning, F XGB tuning, G default-vs-tuned, H GroupKFold, I selection; all 8 `INTERP_*` cells filled). `reports/05_model_comparison.csv` holds 7 StratifiedKFold + 4 GroupKFold rows, both figures are saved, and XGBoost is locked for Phases 6-7 (Decision #40).
- Phase 6 (complete 2026-12-10): wrote and executed `notebooks/06_evaluation.ipynb` (29 cells, one test scoring pass). Threshold chosen from training-only GroupKFold OOF scores: 0.499975, logged as 0.5 (Decision #42). Full test F1 0.8012, grouped CV 0.7522, primary V7-deduplicated test (15,315 rows) F1 0.6348; continuity 15,337-row key 0.6349 (Decision #37 wording corrected). Non Refund sensitivity, error-by-segment tables, calibration (Brier 0.1063, risk scores not probabilities) and a separate time-shift experiment (2017 F1 0.6740) are all in the notebook and report §7-§8; four `06_*` figures saved. Decisions #41-#43 logged; Phase 06 checklist ticked. Test set scored once, never used for selection.
- Phase 7 (complete 2026-12-10): wrote `src/explain.py` (TreeExplainer + one-hot-to-24-feature aggregation + margin check) and executed `notebooks/07_explainability.ipynb` (25 cells, 7 `07_*` figures). Refit reproduced Phase 6's confusion matrix exactly; max margin reconstruction error 1.104e-05. Global ranking on 2,000 full-test rows: deposit_type 1.29113, lead_time 0.61613, special_requests 0.61040; full-vs-deduplicated Spearman 0.9591; removing Non Refund demotes deposit_type 1 -> 5. Four deterministic local cases explained; report §9, Phase 07 checklist, Decisions #44-#46 and `docs/phases/phase_07.md` completed. SHAP values are log-odds of the shifted risk score, not probabilities. Revised 2026-12-11 (Decision #46): the high-risk example is now a No Deposit booking (row 75689), row 74013 was dropped, and each case prints plain-language "raises/lowers the risk score" factors with association-not-causation and bias/limitations wording.
- Phase 8 (complete 2026-12-11): built `app/streamlit_app.py` with raw-field form, training-derived defaults (mode/median), chained validation, typical-booking first screen, risk score at 0.5, grouped plain-language SHAP with a technical expander, and Non Refund / short-lead / extrapolation warnings. Tracked `models/hotel_cancel_pipeline.joblib` (2 MB) and `metadata.json`; reloaded artifact exactly reproduces Phase 6. Added `scripts/build_artifacts.py`, `scripts/year_sensitivity.py` (mean year range 0.0582, max 0.1866; 2026 = 2017), `tests/test_app.py` (8/8 AppTest checks), pinned `requirements.txt` + `requirements-app.txt`, `docs/deployment.md` (not executed), full `docs/defense_notes.md`, and `docs/phases/phase_08.md`. Report §10-§13 and Phase 08/Final submission checklist completed. No dataset needed at runtime; no deployment performed.

## Phase 5 — completed state (2026-12-10)

Run #3 (trimmed RF grid, Decision #39) was launched in the background and finished cleanly in about
**23 min**, well under the 50-60 min estimate. `notebooks/05_modeling.ipynb` is now executed (29 cells,
all 11 code cells have outputs, no errors), both figures exist, all 8 `INTERP_*` cells are filled from
real outputs, and XGBoost is locked as the selected model for Phases 6-7 (Decision #40). The test set has
never been touched.

### Final measured results (5-fold CV, training rows only, seed 42)

| Stage | Model | CV F1 | ROC-AUC | PR-AUC | Mean fit | Notes |
|---|---|---|---|---|---|---|
| baseline | DummyClassifier | 0.0000 ± 0.0000 | 0.5000 | 0.3708 | 0.8 s | floor (prior) |
| baseline | LogisticRegression | 0.6990 ± 0.0025 | 0.8513 | 0.8287 | 1.3 s | L2, `C=1.0` |
| baseline | RandomForest (100) | 0.8021 ± 0.0022 | 0.9264 | 0.9063 | 2.0 s | library defaults |
| baseline | XGBoost | 0.7683 ± 0.0042 | 0.9101 | 0.8852 | 1.5 s | library defaults, `hist` |
| tuned | LogisticRegression | 0.7138 ± 0.0041 | 0.8513 | 0.8283 | 1.4 s | `C=0.4103`, `balanced`; search 146 s |
| tuned | RandomForest | 0.8077 ± 0.0045 | 0.9282 | 0.9086 | 11.8 s | 200 trees, depth 30, `min_samples_leaf=1`, `max_features='sqrt'`, `balanced`; search 428 s |
| tuned | XGBoost | 0.7920 ± 0.0054 | 0.9182 | 0.8953 | 6.3 s | 400 rounds, depth 7, lr 0.2, `scale_pos_weight=1.7`; search 458 s |

`reports/05_model_comparison.csv` holds **7 StratifiedKFold rows** (4 baselines + 3 tuned — there is
deliberately no tuned DummyClassifier, so the earlier "8 rows" expectation was a miscount) **plus 4
GroupKFold rows** = 11. The trimmed-grid RF result (0.8077) replaced the original-grid 0.8066: +0.11 pp
at 428 s instead of 10,935 s, so Decision #39 cost essentially nothing.

- Tuning LR again moved the threshold only (ROC-AUC unchanged at 0.8513, PR-AUC 0.8287 -> 0.8283).
- Tuning gains: XGB +2.36 pp, LR +1.48 pp, RF +0.57 pp.

### Duplicate-robust check (Decision #36)
Zero groups shared between train and validation in all 5 folds; validation cancel rates 0.3555-0.3810
(2.55 pp spread).

| Model (tuned) | Stratified F1 | GroupKFold F1 | Difference |
|---|---|---|---|
| LogisticRegression | 0.7138 | 0.7122 | -0.0016 |
| RandomForest | 0.8077 | 0.7536 | -0.0541 |
| XGBoost | 0.7920 | 0.7522 | -0.0398 |

The tree models were partly memorising duplicates; the linear model was not. Under the honest grouped
estimate RF 0.7536 and XGB 0.7522 are tied within ~1 pp fold noise.

### Selection and Phase 6 rule
XGBoost is locked (Decision #40): the grouped numbers decide the tie, and RandomForest's 200 trees hold
2,641,018 leaves (about 100x XGBoost's 25,545 leaves at depth 7), which makes the saved model and SHAP/app
impractical; XGB also fits in 6.3 s vs 11.8 s per fold. Decision #41: the stratified CV F1 of 0.7920
**must not** be quoted as expected performance — Phase 6 reports grouped CV (0.7522) next to the
full-test and deduplicated-test (15,337 rows) numbers with row counts and class balance.

### Problems hit in Phase 5 (do not repeat these)
1. **Runtime was badly under-estimated.** Cost model: a 100-tree forest at `max_features="sqrt"` is ~12 s; `max_features=0.5` scans 33 of 65 columns (~4x), `max_features=None` scans all 65 (~8x), and `max_depth=None` grows trees to ~47 mean depth. The first grid combined `None` with `None`, so 15 candidates x 5 folds = 75 fits needed hours. **Measure one fit before launching a search** (`_time_rf.py` was used for this and then deleted).
2. **`nbconvert --inplace` writes the notebook only when execution finishes.** A killed run therefore leaves the notebook with no outputs at all; the only survivor is whatever the code wrote itself (here, `reports/05_model_comparison.csv`). Do not assume a half-finished run has usable notebook evidence.
3. **XGBoost 3.4.1 leaves `n_estimators` and `max_depth` as `None` at library defaults**, which crashed `int(...)` in the complexity summary. `src/modeling.py` now reads rounds from `booster.num_boosted_rounds()` and derives depth from the node graph (`_max_xgb_tree_depth`). Verified: default depth = 6, `max_depth=2` -> observed depth 2.
4. **`SPLIT_PATH` initially pointed at the wrong folder** (`DATA_PROCESSED / "split_indices.csv"`); fixed to `DATA_PROCESSED.parent / "split_indices.csv"`.
5. **Three runs were started and two were killed** (attempt 1 at ~3 h 12 m, attempt 2 shortly after launch). Killing a run is safe for the CSV but wastes all compute; prefer measuring first, then one long background run. Do not kill on the assumption a stage is stuck — check CPU first (`(Get-Process -Id <pid>).CPU` twice, 10 s apart); the RF search was genuinely using ~7 cores to the end.
6. **The XGBoost `None`-depth guard and the path fix live in `src/modeling.py`**, not in the notebook, so a new session gets them automatically.
7. **A killed `nbconvert` run leaves no notebook evidence at all**, which twice made finished work look unfinished. Before concluding a stage failed, check `reports/05_model_comparison.csv` — that is where the real results are written.

## Next Steps (final submission / defense)
1. Run the final submission audit: all checklist items ticked or explained, no report placeholders, tracked artifacts, clean-clone reproducibility, no large or sensitive files.
2. Commit and push the completed project; verify the remote is clean.
3. Prepare the presentation from `docs/phases/phase_0*.md` and rehearse `docs/defense_notes.md` (about 15 examiner questions).
4. **Team-owned actions:** decide whether to deploy to Streamlit Community Cloud and follow `docs/deployment.md` yourself; no deployment credentials are held by this repository's automation.
5. No further modelling, threshold changes or test-set scoring: the delivered model and metadata are final.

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
- **Decided (Decision #33), Phase 4:** no resampling and no class weights locked into the feature set; `class_weight='balanced'` (LR F1 0.6990 -> 0.7139, ROC-AUC unchanged) was compared during Phase 5 tuning; the threshold was fixed in Phase 6 (Decision #42) from training-only OOF scores rather than in Phase 7.
- **Closed (Decision #39):** the trimmed RF grid was used in the final run; 0.8077 replaced the original-grid 0.8066 (+0.11 pp) and the whole notebook took ~23 min. No further action.
- **Decided (Decision #40), Phase 5:** XGBoost is the locked model for Phases 6 and 7 — grouped CV made RF vs XGB a tie, and RF's 2,641,018 leaves are impractical for the saved artifact, SHAP and the app.
- **Decided (Decision #41), Phase 6:** do not quote the stratified CV F1 0.7920 as expected performance; report grouped CV 0.7522 next to the full-test and deduplicated-test numbers.
- **Decided (Decision #42), Phase 6:** threshold fixed at 0.5 (computed 0.499975) from training-only GroupKFold OOF scores; it coincides with the default, so both reported test columns are identical.
- **Decided (Decision #43), Phase 6:** report three numbers side by side — random-split test 0.8012, grouped CV 0.7522, V7-deduplicated test 0.6348 — realistic unseen-bookings performance is between the last two. Non Refund is a data quirk, not a business rule; the app must warn about it. Scores are risk scores, not probabilities.
- **Decided (Decision #44), Phase 7:** SHAP with `TreeExplainer`, aggregated from 65 encoded columns to the 24 booking-time features via `src/explain.py`; values are log-odds of the shifted risk score, and margin reconstruction is checked (max error 1.104e-05). The helper is reused by Phase 8.
- **Decided (Decision #45), Phase 7:** the global ranking is consistent with Phase 3 broadly, but deposit_type's first place is the Non Refund artefact; show full-vs-deduplicated (Spearman 0.9591) and Non Refund-removed rankings, and warn in the app.
- **Decided (Decision #46), Phase 7:** high-risk local example restricted to No Deposit (row 75689); row 74013 dropped; plain-language "raises/lowers the risk score" attributions for all four cases; SHAP is association not causation; bias/limitations subsection covers hotel/market_segment proxies, country exclusion, two Portuguese hotels 2015-2017 and the Non Refund artefact.
- **Decided (Decision #47), Phase 8:** date parts follow the dataset's own week convention (`%U`+1 for 2015-2016, `%U` from 2017), verified on all 119,208 rows; form defaults are training modes/medians stored in metadata; `?arrival_year=2026` previews future-year behaviour.
- **Decided (Decision #48), Phase 8:** staff-facing SHAP shows categorical values and groups the five date columns into "arrival date / season"; all 24 per-feature values remain in a technical expander via `src/explain.py`.
- **Decided (Decision #49), Phase 8:** arrival years outside 2015-2017 show an extrapolation warning; year sensitivity (mean 0.0582, max 0.1866; 2026 = 2017) is a report limitation and a defense-note question; locked model unchanged.
- **Decided (Decision #50), Phase 8:** exact version pins, lighter app requirements, tracked 2 MB model artifact, eight AppTest checks, and documented-but-not-executed Community Cloud deployment.
- **Closed (Decision #37, wording corrected 2026-12-10):** two dedup keys were measured. Primary = 24 V7 features + target, 15,315 rows (8,527 duplicates, 27.24% canceled), matching the Phase 5 `GroupKFold` key; continuity = the Phase 4 code's 26 base + 5 engineered + target, 15,337 rows (8,505 duplicates). Metrics differ by 0.0001 F1. The original wording that attributed 15,337 to the 24 V7 columns was wrong and is corrected in the decisions log.
- **Known limitation for Phase 6/8:** `arrival_date_year` is in the model (it improves CV F1) but is not a real user input; the app will supply a recent year and the report must note the 2015-2017 training window.
- **Code placement note:** Phase 2 cleaning logic is implemented in `notebooks/02_data_cleaning.ipynb` (reproducible, executed, with before/after evidence). `src/cleaning.py` intentionally holds only a pointer note — no cleaning logic is imported from it at runtime. Validation is implemented inline in `app/streamlit_app.py` and covered by `tests/test_app.py`; `src/validation.py` is intentionally not used at runtime. Reusable logic that *is* shared lives in `src/features.py`, `src/pipeline.py`, `src/modeling.py` and `src/explain.py` (Decision #51).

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
- 2026-12-09: Added the study/presentation folder `docs/phases/` — `00_project_overview.md` (whole project, phase map, rules, glossary, numbers cheat sheet) plus `phase_01.md`-`phase_04.md`, each with what the phase did, the real numbers, the decisions, the 45-second pitch and likely defence questions. Linked from `README.md` and `docs/06_phase_guide.md`. No analysis changes; `phase_05.md` deliberately left until the Phase 5 numbers exist.
- 2026-12-09: Phase 5 partially run, then paused and documented. Wrote `src/modeling.py` and `notebooks/05_modeling.ipynb`; measured 4 default baselines, tuned LR (CV F1 0.7138) and tuned RF (CV F1 0.8066, original grid, search 10,935 s). Two runs were killed (see the Phase 5 run log); the CSV survived, the notebook did not. Trimmed the RF space to keep the final run affordable (Decision #38) and measured the trimmed fits (13.6-31.6 s each). **Not done:** XGBoost tuning, `GroupKFold` rows, both figures, executed notebook, model selection. Test set untouched.
- 2026-12-10: Team chose the **trimmed** Random Forest grid (Decision #39, option a of #38), so the final notebook run is a single ~50-60 min pass and the 0.8066 original-grid row will be replaced. `src/modeling.py` already holds that grid, so no code change was needed. Phase 5 still paused at exactly the same point; next action is to launch the notebook.
- 2026-12-10: Phase 5 completed. Ran `notebooks/05_modeling.ipynb` once in the background (~23 min, one kernel chain verified before launch); it executed cleanly and saved both figures. Measured 4 default baselines, tuned LR/ RF/ XGB on StratifiedKFold, and a 4-model GroupKFold check with zero groups shared across folds. The trimmed RF grid gave 0.8077 (original grid 0.8066, Decision #39). Showed the default-vs-tuned and stratified-vs-grouped tables; team locked **XGBoost** for Phases 6-7 (Decision #40). Filled all 8 `INTERP_*` cells, fixed the "8 rows" miscount (7 stratified + 4 grouped = 11), ticked the Phase 05 checklist, completed report §6, wrote `docs/phases/phase_05.md`, logged Decision #41 (do not quote stratified F1 0.7920 as expected performance), and committed. Test set untouched.
- 2026-12-10: Phase 6 completed. Wrote and executed `notebooks/06_evaluation.ipynb` (29 cells, ~1.5 min per run; no step over 10 min). Threshold was fixed from GroupKFold OOF scores on training rows only (0.499975, logged as 0.5, Decision #42) before the test set was scored once. Reported random-split test F1 0.8012, grouped CV 0.7522 and primary V7-deduplicated test F1 0.6348 (15,315 rows), with the 15,337-row Phase 4 key as a continuity row; corrected Decision #37's wording. Added a no-refit Non Refund sensitivity (full-test F1 0.7059 without it, dedup 0.6316), error-by-segment tables, calibration (Brier 0.1063, risk scores not probabilities) and a separate time-shift experiment (2017 F1 0.6740, seasonal confound). Filled report §7-§8, ticked Phase 06 items, logged Decisions #42-#43, wrote `docs/phases/phase_06.md`, and committed. Test set scored once, never used for selection.
- 2026-12-10: Phase 7 completed. Wrote reusable `src/explain.py` (TreeExplainer, one-hot-to-24-feature aggregation, margin check) and executed `notebooks/07_explainability.ipynb` (25 cells, three short failed attempts fixed, final run under 10 min). Two refits reproduced Phase 6's confusion matrix exactly; max SHAP margin reconstruction error 1.104e-05; base value 0.041713 in shifted log-odds. Global ranking on 2,000 fixed-seed test rows led by deposit_type 1.29113, lead_time 0.61613 and special_requests 0.61040; full-vs-V7-deduplicated Spearman 0.9591; removing Non Refund demoted deposit_type 1 -> 5. Four deterministic local cases (high-risk, short-lead FN, Non Refund, low-risk) explained. Filled report §9, ticked Phase 07 items, logged Decisions #44-#45, wrote `docs/phases/phase_07.md`, and committed. SHAP values are log-odds, not probabilities; Non Refund is a data quirk the app must warn about.
- 2026-12-11: Revised Phase 7 local explanations (Decision #46). Re-selected the high-risk case deterministically among No Deposit bookings (row 75689), dropped the duplicate Non Refund demonstration (row 74013), kept row 75144 as the labelled quirk, and added plain-language "raises/lowers the risk score" attributions for all four cases. Re-executed the notebook and refreshed `INTERP_E/F/G`, report §9, Decisions #46, progress and `docs/phases/phase_07.md` with association-not-causation wording and the bias/limitations subsection.
- 2026-12-11: Phase 8 completed and project submitted. Built the Streamlit app from raw booking fields with training-derived defaults, validation and warnings; rebuilt and verified the tracked model artifact (2 MB) and metadata; added `scripts/`, `tests/test_app.py` (8/8 AppTest checks), pinned requirements, `docs/deployment.md`, full `docs/defense_notes.md`, `docs/phases/phase_08.md`, report §10-§13 and all checklist ticks. Refinements: grouped date SHAP factor with categorical values, technical expander, extrapolation warning and year sensitivity (2026 = 2017 for five examples). Decisions #47-#50 logged. No deployment executed; no dataset needed at runtime.
