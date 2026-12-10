# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Phase 5 (Build & Train Models) — IN PROGRESS, stopped on 2026-12-09 at the team's request. Resume from the "Phase 5 — current state" section below.** Baseline and tuned results for Logistic Regression and Random Forest are already measured and saved; XGBoost tuning, the `GroupKFold` check and the figures are still missing.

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
- Phase 5 (**in progress, not complete**): wrote `src/modeling.py` (model factories, CV evaluation, search spaces, duplicate groups, complexity summaries) and built `notebooks/05_modeling.ipynb` (29 cells: A data/groups, B algorithm justification, C baselines, D LR tuning, E RF tuning, F XGB tuning, G default-vs-tuned, H GroupKFold, I selection). Measured results are saved in `reports/05_model_comparison.csv` (4 baselines + tuned LR + tuned RF). **Still missing:** XGBoost tuning, the `GroupKFold` rows, both Phase 5 figures, and the executed notebook (it currently has zero executed cells — see the run log below).

## Phase 5 — current state (resume here)

### Measured so far
All rows are 5-fold `StratifiedKFold` (seed 42) on the 95,366 training rows only. The test set has not been touched.

| Stage | Model | CV F1 | ROC-AUC | PR-AUC | Notes |
|---|---|---|---|---|---|
| baseline | DummyClassifier | 0.0000 ± 0.0000 | 0.5000 | 0.3708 | floor (prior) |
| baseline | LogisticRegression | 0.6990 ± 0.0025 | 0.8513 | 0.8287 | L2, `C=1.0` |
| baseline | RandomForest (100) | 0.8021 ± 0.0022 | 0.9264 | 0.9063 | library defaults |
| baseline | XGBoost | 0.7683 ± 0.0042 | 0.9101 | 0.8852 | library defaults, `hist` |
| tuned | LogisticRegression | **0.7138 ± 0.0041** | 0.8513 | 0.8283 | `C=0.4103`, `class_weight='balanced'`; search 486 s |
| tuned | RandomForest | **0.8066 ± 0.0030** | 0.9286 | 0.9094 | 400 trees, `max_depth=30`, `min_samples_leaf=1`, `max_features=0.5`, `class_weight='balanced'`; search 10,935 s (3 h 02 m) |

Two findings are already solid:
- **Tuning LR moved the threshold, not the ranking.** F1 rose 0.6990 -> 0.7138 while ROC-AUC stayed exactly 0.8513 and PR-AUC slipped 0.8287 -> 0.8283. The search chose `class_weight='balanced'`, exactly the Phase 4 Section G warning (Decision #33).
- **Default XGBoost is below default Random Forest** (0.7683 vs 0.8021), so XGBoost is the model that still has something to prove.

### Run log (what actually happened on 2026-12-09)
Two notebook runs were started and a third is planned. Read this before touching `05_modeling.ipynb`, because the notebook file on disk does **not** contain the evidence — only the CSV does.

| # | RF grid | Outcome |
|---|---|---|
| 1 | original, untrimmed space (`max_depth` None/10/20/30, `max_features` sqrt/0.5/None) | **Baselines, tuned LR and tuned RF all completed.** The RF search took 10,935 s (3 h 02 m) for 15 candidates x 5 folds and wrote its row to `reports/05_model_comparison.csv`. The run was then killed during the XGBoost stage at ~3 h 12 m wall clock, believing RF was still running. Because `nbconvert --inplace` only saves the notebook at the end, **none of this is visible inside the notebook** — the CSV is the only surviving output. |
| 2 | trimmed space (Decision #38: depth 10/20/30, `max_features` fixed at `sqrt`) | Launched to produce the final reproducible notebook, then stopped shortly after launch at the team's request so the state could be documented and committed. No rows were lost or changed (the CSV replaces rows by `(stage, model, cv_scheme, config)` key), but the notebook again saved no outputs. |
| 3 | same trimmed space | **Not started.** Planned as a single ~50-60 min background pass. This is the run that must happen next. |

**Consequence:** the tuned Random Forest row in the table above is real and measured, but it belongs to the **original** grid. The trimmed grid can produce a different number and will overwrite that row on the next run.

### What is still missing in Phase 5
1. **XGBoost tuned** (15 iterations, `tree_method="hist"`) — never completed.
2. **`GroupKFold` duplicate-robust check** (Decision #36): 4 models x 5 grouped folds, plus the per-fold class-balance report.
3. **Both figures**: `reports/figures/05_default_vs_tuned.png` and `05_cv_scheme_comparison.png`.
4. **An executed notebook.** `notebooks/05_modeling.ipynb` currently has **0 executed cells and 0 outputs**.

### Decided: the final RF grid is the trimmed space (Decision #39)
**Option (a) was chosen on 2026-12-10.** The final run uses 200/400 trees, depth 10/20/30, `min_samples_leaf` 1/2/5/10, `max_features="sqrt"`, `class_weight` None/balanced (15 iterations) — this is already what `src/modeling.py::param_grid("RandomForest")` contains, so **no code change is needed**.

Consequence to state honestly in the report: the 0.8066 row above was measured on the original grid (`max_features=0.5`, `max_depth=30`) and will be **replaced** by the trimmed search's result. The original-grid number stays in the record as the measurement that motivated Decision #38; it is not the final comparison number. Expected trimmed-search cost, measured: 13.6-31.6 s per fit, ~22 s mean, ~28 min total.

### Resume procedure
1. Confirm the RF grid (option a or b above) in `src/modeling.py::param_grid("RandomForest")`.
2. Run the notebook in the background: `.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 notebooks\05_modeling.ipynb`. Do not start it while another kernel is alive — check with `Get-CimInstance Win32_Process -Filter "Name like 'python%'"`.
3. Expect ~50-60 min with the trimmed grid (measured costs: baselines ~1.5 min, LR search ~8 min, RF search ~28 min, XGB search ~15-20 min, GroupKFold ~5 min). If option (b), expect ~3 h 20 m.
4. Results are safe to re-run: `append_row` in the notebook replaces rows with the same `(stage, model, cv_scheme, config)` instead of duplicating them, so the CSV does not grow.
5. When it finishes: check `reports/05_model_comparison.csv` has all 8 StratifiedKFold rows + the grouped rows, check the two figures, fill the notebook's `INTERP_*` markdown cells from the real outputs, then propose the candidate model for approval, fill report §6, tick the Phase 05 checklist items, write `docs/phases/phase_05.md`, and commit.

### Problems hit in Phase 5 (do not repeat these)
1. **Runtime was badly under-estimated.** Cost model: a 100-tree forest at `max_features="sqrt"` is ~12 s; `max_features=0.5` scans 33 of 65 columns (~4x), `max_features=None` scans all 65 (~8x), and `max_depth=None` grows trees to ~47 mean depth. The first grid combined `None` with `None`, so 15 candidates x 5 folds = 75 fits needed hours. **Measure one fit before launching a search** (`_time_rf.py` was used for this and then deleted).
2. **`nbconvert --inplace` writes the notebook only when execution finishes.** A killed run therefore leaves the notebook with no outputs at all; the only survivor is whatever the code wrote itself (here, `reports/05_model_comparison.csv`). Do not assume a half-finished run has usable notebook evidence.
3. **XGBoost 3.4.1 leaves `n_estimators` and `max_depth` as `None` at library defaults**, which crashed `int(...)` in the complexity summary. `src/modeling.py` now reads rounds from `booster.num_boosted_rounds()` and derives depth from the node graph (`_max_xgb_tree_depth`). Verified: default depth = 6, `max_depth=2` -> observed depth 2.
4. **`SPLIT_PATH` initially pointed at the wrong folder** (`DATA_PROCESSED / "split_indices.csv"`); fixed to `DATA_PROCESSED.parent / "split_indices.csv"`.
5. **Three runs were started and two were killed** (attempt 1 at ~3 h 12 m, attempt 2 shortly after launch). Killing a run is safe for the CSV but wastes all compute; prefer measuring first, then one long background run. Do not kill on the assumption a stage is stuck — check CPU first (`(Get-Process -Id <pid>).CPU` twice, 10 s apart); the RF search was genuinely using ~7 cores to the end.
6. **The XGBoost `None`-depth guard and the path fix live in `src/modeling.py`**, not in the notebook, so a new session gets them automatically.
7. **A killed `nbconvert` run leaves no notebook evidence at all**, which twice made finished work look unfinished. Before concluding a stage failed, check `reports/05_model_comparison.csv` — that is where the real results are written.

## Next Steps (Phase 5)
1. **RF grid confirmed** (Decision #39): the trimmed space is already in `src/modeling.py`, nothing to change.
2. Run `notebooks/05_modeling.ipynb` in the background once (see resume procedure).
3. Confirm the CSV holds 8 StratifiedKFold rows (4 baselines + 4 tuned) and the `GroupKFold` rows; confirm no duplicate group is split across folds and report the per-fold cancellation-rate spread.
4. Show the team the default-vs-tuned table, the StratifiedKFold vs GroupKFold comparison, and the proposed candidate — **wait for approval before locking it**.
5. After approval: fill the notebook's `INTERP_*` cells from real outputs, propose the choice in report §6, tick the 7 Phase 05 checklist items, write `docs/phases/phase_05.md` (same structure as `phase_01`-`phase_04`), update this file, then commit and push.
6. The test set stays untouched. Model selection uses CV evidence only.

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
- **Decided (Decision #39), for Phase 5:** the final run uses the **trimmed** Random Forest grid (Decision #38 option a), so the 0.8066 original-grid row will be replaced. The whole notebook should take ~50-60 min.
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
- 2026-12-09: Added the study/presentation folder `docs/phases/` — `00_project_overview.md` (whole project, phase map, rules, glossary, numbers cheat sheet) plus `phase_01.md`-`phase_04.md`, each with what the phase did, the real numbers, the decisions, the 45-second pitch and likely defence questions. Linked from `README.md` and `docs/06_phase_guide.md`. No analysis changes; `phase_05.md` deliberately left until the Phase 5 numbers exist.
- 2026-12-09: Phase 5 partially run, then paused and documented. Wrote `src/modeling.py` and `notebooks/05_modeling.ipynb`; measured 4 default baselines, tuned LR (CV F1 0.7138) and tuned RF (CV F1 0.8066, original grid, search 10,935 s). Two runs were killed (see the Phase 5 run log); the CSV survived, the notebook did not. Trimmed the RF space to keep the final run affordable (Decision #38) and measured the trimmed fits (13.6-31.6 s each). **Not done:** XGBoost tuning, `GroupKFold` rows, both figures, executed notebook, model selection. Test set untouched.
- 2026-12-10: Team chose the **trimmed** Random Forest grid (Decision #39, option a of #38), so the final notebook run is a single ~50-60 min pass and the 0.8066 original-grid row will be replaced. `src/modeling.py` already holds that grid, so no code change was needed. Phase 5 still paused at exactly the same point; next action is to launch the notebook.
