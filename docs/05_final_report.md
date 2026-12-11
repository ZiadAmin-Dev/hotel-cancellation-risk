# Final Report — Hotel Cancellation Risk Manager

> Skeleton report. Fill each section during/after the corresponding phase. Every claim should be supported by evidence from notebooks, figures, or saved metrics.

## 1. Introduction & Objectives
**Problem.** Hotels lose revenue when bookings are cancelled, especially late cancellations that leave rooms empty. If reservations staff can estimate cancellation risk at booking confirmation time, they can act early (e.g., request a deposit, send a reminder, offer flexible rebooking, or carefully overbook).

**Intended users.** Hotel reservations and revenue-management staff.

**Why ML is useful.** Cancellation risk depends on many interacting factors (lead time, deposit type, guest history, channel, seasonality, etc.). A supervised ML model can learn patterns from historical bookings and produce a consistent risk score for new bookings. Rule-based heuristics are harder to maintain and may miss non-obvious combinations.

**Objectives.**
- Build a supervised binary classification model to predict `is_canceled` (1 = cancelled, 0 = not cancelled) using only information known at booking confirmation.
- Produce a per-booking risk score (0–1) plus an explanation of the main drivers (SHAP in Phase 7).
- Deliver a simple Streamlit decision-support app for reservations staff.
- Keep the workflow transparent and reproducible.

**Expected output.** A trained scikit-learn pipeline (preprocessing + model), per-booking risk score/label + SHAP explanation, and evaluation evidence (metrics, confusion matrix, error analysis, calibration).

**Success criteria (initial).** Beat `DummyClassifier` and a simple `LogisticRegression`; primary metric = F1 for the cancelled class; also report ROC-AUC and PR-AUC. Explanations should be business-sensible. The app must validate inputs and not crash.

**Scope note.** Decision-support only — the system does not automatically cancel/reject/penalize guests.

## 2. Dataset (provenance, license, limitations)
**Source.** Hotel Booking Demand dataset (Kaggle): https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. Local raw file: `data/raw/hotel_bookings.csv` (read-only).

**Collection method.** Booking records extracted from hotel property management systems (PMS) for two Portuguese hotels (City Hotel and Resort Hotel), then cleaned/anonymized by the dataset authors (Antonio et al., 2019).

**License.** CC BY 4.0 (confirmed on Kaggle, 2026-03-11): https://creativecommons.org/licenses/by/4.0/

**Citation.** Antonio, Nuno; Almeida, Ana; Nunes, Luis (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126

**Phase 1 inspection evidence (from `notebooks/01_problem_and_data_understanding.ipynb`).**
- Shape: 119,390 rows × 32 columns.
- Target: `is_canceled` (binary). Class balance: 75,166 not canceled (62.96%), 44,224 canceled (37.04%).
- Missing values: `company` 112,593 (94.31%), `agent` 16,340 (13.69%), `country` 488 (0.41%), `children` 4 (0.00%).
- Data-quality signals: 31,994 exact duplicate rows (26.80%), 180 zero-guest rows, 1 negative `adr` value, extreme `adr` max (5400), `meal` contains `Undefined`/`SC`.
- No direct personal identifiers (name/email/phone/credit card) in columns; `country`/`agent`/`company` are quasi-identifier/ID-like fields and are treated cautiously.
- Leakage/forbidden columns (booking-confirmation prediction moment): `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, raw `agent`, raw `company`, `country` (default excluded; investigate in Phase 3).

**Limitations.** Two hotels in Portugal only (arrivals 2015–2017); no booking ID; duplicates ambiguous; timing semantics for some fields rely on documentation/assumptions; potential time shift across years/months; results may not generalize to other properties/markets.

## 3. Data Cleaning
**Source:** `notebooks/02_data_cleaning.ipynb` (executed). Raw file unchanged: `data/raw/hotel_bookings.csv`. Cleaned output: `data/processed/hotel_bookings_clean.csv`.

**Before (evidence).** Raw shape 119,390 rows × 32 cols. Missingness: `company` 112,593 (94.31%), `agent` 16,340 (13.69%), `country` 488 (0.41%), `children` 4 (0.00%). Quality issues: 31,994 exact duplicate rows (26.80%), 180 zero-guest rows, 1 negative `adr` (-6.38), 1 extreme `adr` = 5400, 1,169 `meal == Undefined` (plus 10,650 `SC`).

**ADR outlier evidence (Decision #22).** Top ADR values: 5400, 510, 508, 451.5, 450, 437, 426.25, 402, 397.38, 392. The gap between 5400 and the next highest (510) is 4890 — an isolated jump. Negative ADR is a clear invalid value. Both rows were removed as fixed, evidence-based invalid-value rules (no data-driven cap/leakage).

**Actions (Decisions #20–#25).**
- Dropped 180 zero-guest rows (`adults+children+babies==0`).
- Dropped 1 row with negative ADR (-6.38).
- Dropped 1 row with ADR=5400 (isolated data-entry error); kept other high ADR values (no capping). Train-only capping can be reconsidered in Phase 4 if Logistic Regression is sensitive.
- Filled 4 missing `children` values with 0 and cast to integer.
- Standardized `meal` `Undefined` -> `SC`.
- Created `has_agent` / `has_company` flags from missingness, then dropped raw `agent`/`company` ID columns.

**Duplicates (Decision #18).** Exact duplicates were reported, not removed (no booking ID). Cleaned data still contains 31,997 exact duplicate rows (26.84%). A deduplicated-test sanity check is planned in Phase 6.

**After (evidence).** Cleaned shape 119,208 rows × 32 cols. No missing `children`/`agent`/`company` flags; only `country` remains missing (488, 0.41%) and stays excluded by default (Decision #16). `meal` has no `Undefined` (SC = 11,718). No zero-guest rows, no negative ADR, no ADR=5400; max ADR is now 510. Target balance remains stable: 75,010 not canceled (62.92%), 44,198 canceled (37.08%).

## 4. EDA Findings
**Source:** `notebooks/03_eda.ipynb` (executed). Input: `data/processed/hotel_bookings_clean.csv` (119,208 rows). 13 figures saved in `reports/figures/03_*.png`.

**A. Univariate (evidence).** Numeric features are heavily skewed/zero-inflated in places (`lead_time`, `adr`, `days_in_waiting_list`, previous-booking counts; many guests have 0 babies/children). Category sizes are uneven (e.g., No Deposit 104,460; Non Refund 14,586; Refundable 162; market segments/channels dominated by a few levels).

**B. Bivariate (evidence).**
- **Lead time:** cancellation rises with lead time (0–7d 9.60%, 8–30d 27.89%, 31–90d 37.73%, 91–180d 44.74%, 181–365d 55.46%, 366+d 67.65%; overall 37.08%).
- **Deposit type (quirk):** Non Refund 99.36% canceled (n=14,586) vs No Deposit 28.40% (n=104,460) and Refundable 22.22% (n=162). Diagnostic-only `reservation_status` check (not a feature) showed Non Refund rows are overwhelmingly `Canceled` (14,459/14,586). Context: Non Refund has longer lead times (mean 212.9, median 183) than No Deposit (mean 88.8, median 57) and is concentrated in Groups/Offline TA-TO; Groups+Non Refund cancel 99.32% (n=9,172) while Groups+No Deposit cancel 28.33% (n=10,488).
- **Hotel/segment/channel:** City Hotel cancels more than Resort Hotel; market segments/channels differ and show overlap (redundancy to handle in Phase 4).
- **Guest history:** repeated guests cancel less (14.65%, n=3,754) than non-repeated (37.81%, n=115,454); previous cancellations are a strong risk signal (0: 33.94%, 1: 94.44%, 2+: 52.90%).
- **Engagement:** more special requests/parking spaces associate with lower cancellation (0 requests 47.77% vs 5 requests 5.00%; parking 0 spaces 39.53% vs 1+ ~0%, small counts).
- **ADR:** non-trivial relationship by quantile bins; confounded by segment/season/hotel.
- **Time shift:** cancellation varies by year (2015 37.06%, 2016 35.89%, 2017 38.74%) and by month/year-month (seasonality/time shift) -> supports Phase 6 time-based robustness check.
- **Agent/company flags:** presence differs by cancellation rate (has_agent Yes 41.31% vs No 10.32%; has_company Yes 9.04% vs No 38.76%).
- **Country (Decision #16 investigation):** high cardinality (177), dominated by PRT (40,684). Cancellation rates vary by country, but country remains excluded by default due to leakage/timing/cardinality risk (Decision #27).

**C. Multivariate/quality.** Correlation heatmap shows expected relationships (stay-night components, guest-history variables; target associations with lead time/requests/parking/history flags). VIF (numeric candidates) is moderate overall (max ~1.68 for `has_company`), so no severe multicollinearity alarm, but redundancy still warrants feature-design choices. Rare categories (<1%) exist in market_segment, distribution_channel, meal, deposit_type, customer_type, reserved/assigned room types. Unusual combos remain (e.g., 645 zero-night rows, 223 adults==0 rows) as documented limitations; `assigned_room_type` used only diagnostically.

**D. Key insights for Phase 4.** (1) Lead time is a primary risk signal. (2) Non Refund is a dataset-specific/quasi-process artifact; keep as feature but avoid causal interpretation. (3) Engagement/history flags are strong actionable signals. (4) Time shift exists; keep time-based evaluation check.

## 5. Preprocessing & Feature Engineering
**Source:** `notebooks/04_preprocessing_and_features.ipynb` (executed top to bottom). Reusable code: `src/features.py`, `src/pipeline.py`. Figures: `reports/figures/04_*.png`.

**X and y.** Target `is_canceled`; 26 booking-time features (18 numeric, 8 categorical) defined in `src/features.py`. The five forbidden columns still present in the cleaned file (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country`) are excluded, and the exclusion is enforced by an assertion (`assert_no_forbidden`), not just by convention. Classes: 75,010 not canceled (62.92%) / 44,198 canceled (37.08%).

**Split.** Stratified 80/20 random split with `RANDOM_STATE=42`: 95,366 train / 23,842 test, both 37.08% canceled, disjoint and exhaustive. The row indices are saved to `data/processed/split_indices.csv` so every later phase reuses the identical split (Decision #30). All fitting in this phase happens inside 5-fold `StratifiedKFold` on the training rows; the test set is never scored.

**Preprocessing pipeline.** Numeric: median imputation (defensive only - the cleaned features have no missing values), followed by `StandardScaler` **only** in the Logistic Regression pipeline. Categorical: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)`. Everything lives in a `ColumnTransformer` inside a `Pipeline`, so the same object is fitted on each CV training fold and later reused unchanged by the app (Decisions #4, #31). The 0.1% merge threshold affects only three unusable levels (`market_segment=Undefined` 2 rows, `distribution_channel=Undefined` 5, `reserved_room_type=L` 6) and keeps informative small levels such as `deposit_type=Refundable` (162 rows). An unseen-category probe returns all-zero dummies instead of an error. The 24 final features expand to 65 model columns.

**Engineered features.** Five deterministic features were created and verified row by row against their definitions: `has_previous_cancellation` (`previous_cancellations > 0`), `arrival_weekday` (parsed from the arrival date), `has_children`, `total_nights` and `total_guests`. The raw-column evidence motivating them: cancellation rate is 91.68% for guests with a previous cancellation vs 33.94% without (the raw count is not monotone: 1 -> 94.44%, 2 -> 33.33%, 3+ -> 59.94% on only 114 and 317 rows), and it rises from 32.31% on Sunday to 41.22% on Thursday. `has_children` was expected to be weak (34.92% with children vs 37.26% without). `is_weekend_arrival` was rejected before implementation (37.34% vs 36.35%).

**Ablation (5-fold CV F1 for the canceled class, identical folds, training rows only).**

| Variant | Features | LR F1 | RF F1 | RF ROC-AUC | RF PR-AUC |
|---|---|---|---|---|---|
| V0 base only | 26 | 0.6978 | 0.8013 | 0.9254 | 0.9047 |
| V1 + `has_previous_cancellation`, `arrival_weekday` | 28 | 0.6998 | 0.8013 | 0.9256 | 0.9052 |
| V2 V1 + `has_children` | 29 | 0.6994 | 0.8008 | 0.9252 | 0.9049 |
| V3 V1 with totals swapped for components | 25 | 0.6994 | **0.8025** | 0.9259 | 0.9057 |
| V4 V1 - `distribution_channel` | 27 | 0.6993 | 0.8022 | 0.9258 | 0.9055 |
| V5 V1 - date fields | 25 | **0.7003** | 0.7936 | 0.9213 | 0.8996 |
| V6 V3 - date fields | 22 | 0.6997 | 0.7962 | 0.9223 | 0.9006 |
| **V7 V3 - `distribution_channel`** | **24** | 0.6990 | 0.8021 | **0.9264** | **0.9063** |
| V8 V6 - `distribution_channel` | 21 | 0.6993 | 0.7951 | 0.9218 | 0.9000 |

Fold-to-fold standard deviation is 0.0022-0.0036 for every cell. Findings: (1) Logistic Regression is flat across all nine variants (0.6978-0.7003), so the engineered features are neutral for a linear model; (2) Random Forest improves when the night/guest components are replaced by `total_nights`/`total_guests` (+0.12 pp) and loses 0.5-0.8 pp whenever the arrival date fields are removed, so those bytes of calendar information are genuinely used; (3) `has_children` is rejected (0.8008); (4) `distribution_channel` is redundant with `market_segment` and can be dropped at no measurable cost; (5) Random Forest beats Logistic Regression by ~10 pp with the same features, which sets the Phase 5 expectation.

**Final feature set (approved 2026-12-09, Decision #34): V7, 24 features.** 16 numeric: `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `days_in_waiting_list`, `adr`, `required_car_parking_spaces`, `total_of_special_requests`, `has_agent`, `has_company`, `has_previous_cancellation`, `total_nights`, `total_guests`. 8 categorical: `hotel`, `arrival_date_month`, `meal`, `market_segment`, `reserved_room_type`, `deposit_type`, `customer_type`, `arrival_weekday`. Removed vs the base 26: `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies` (replaced by the two totals, which also removes an exact linear dependency) and `distribution_channel`. Chosen over V3 (0.8025 RF F1) because the 0.04 pp gap is far inside the 0.22 pp fold noise while V7 leads on ROC-AUC, PR-AUC and simplicity.

**Duplicate overlap (Decision #35).** 8,505 of 23,842 test rows (35.67%) are exact duplicates of a training row on all model features plus the target. This is a property of the dataset, not of the split, and the split was deliberately left unchanged. Decision #36 adds a duplicate-robust `GroupKFold` comparison in Phase 5, and Decision #37 fixes the Phase 6 protocol: report the full test set and the deduplicated subset (15,337 rows) side by side.

**Side checks.** Capping ADR at the training-set 99th percentile (252.0) changed Logistic Regression F1 from 0.6990 to 0.6994 with unchanged ROC-AUC/PR-AUC, so ADR stays raw (Decision #32). `class_weight='balanced'` raised F1 from 0.6990 to 0.7139 while ROC-AUC stayed at 0.8513 and PR-AUC slipped from 0.8287 to 0.8283 - it moves the decision threshold rather than improving the ranking, so the imbalance question was carried into Phase 5 tuning and the threshold was fixed in Phase 6 from training-only OOF scores (Decision #42). No resampling is used anywhere.

**Known limitations carried forward.** `arrival_date_year` is retained because it improves CV F1, but it is not a genuine user input for the app (the model was trained on 2015-2017 arrivals). 645 zero-night bookings and 223 bookings with `adults == 0` remain in the data as documented Phase 2 limitations, and the ~36% train/test duplicate overlap will make Phase 6 test metrics optimistic.

## 6. Models (baseline vs tuned comparison table)
**Status: complete (2026-12-10).** Source: executed `notebooks/05_modeling.ipynb`, `src/modeling.py`,
`reports/05_model_comparison.csv`, and figures `reports/figures/05_default_vs_tuned.png` and
`reports/figures/05_cv_scheme_comparison.png`.

**Protocol.** 5-fold `StratifiedKFold` (seed 42) on the **training rows only** (95,366). Same 24 V7
features and same pipeline for all four models, so differences come from the algorithm, not the input.
Hyperparameters are tuned with `RandomizedSearchCV` on the training folds, ranked by F1 for the
cancelled class; ROC-AUC and PR-AUC are reported as support. The test set (23,842 rows) has not been
scored. `RANDOM_STATE = 42` everywhere.

| Stage | Model | CV F1 | ROC-AUC | PR-AUC | Mean fit | Complexity |
|---|---|---|---|---|---|---|
| baseline | DummyClassifier (`prior`) | 0.0000 ± 0.0000 | 0.5000 | 0.3708 | 0.8 s | floor |
| baseline | LogisticRegression (L2, `C=1.0`) | 0.6990 ± 0.0025 | 0.8513 | 0.8287 | 1.3 s | 65 coefficients |
| baseline | RandomForest (100 trees, defaults) | 0.8021 ± 0.0022 | 0.9264 | 0.9063 | 2.0 s | mean depth 46.4, 1.3 M leaves |
| baseline | XGBoost (defaults, `hist`) | 0.7683 ± 0.0042 | 0.9101 | 0.8852 | 1.5 s | 100 rounds, depth 6, 8,184 nodes |
| tuned | LogisticRegression | **0.7138 ± 0.0041** | 0.8513 | 0.8283 | 1.4 s | `C=0.4103`, `class_weight='balanced'`; search 146 s |
| tuned | RandomForest | **0.8077 ± 0.0045** | 0.9282 | 0.9086 | 11.8 s | 200 trees, depth 30, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`; search 428 s |
| tuned | XGBoost | **0.7920 ± 0.0054** | 0.9182 | 0.8953 | 6.3 s | 400 rounds, depth 7, lr 0.2, subsample/colsample 0.8, `min_child_weight=5`, `scale_pos_weight=1.7`; search 458 s |

There are **7 StratifiedKFold rows** (4 baselines + 3 tuned — the DummyClassifier has no tuned variant)
and **4 GroupKFold rows**, i.e. 11 measured rows. Earlier notes expecting "8 StratifiedKFold rows" were a
miscount. The tuned Random Forest row above is the trimmed grid (Decision #39): it replaced the original
grid's 0.8066 with 0.8077, a difference of 0.11 pp, at 428 s instead of 10,935 s.

**What the default-vs-tuned table shows.**

1. **Tuning Logistic Regression moved the threshold, not the ranking.** F1 rose 0.6990 -> 0.7138, but
   ROC-AUC stayed at exactly 0.8513 and PR-AUC slipped 0.8287 -> 0.8283. The search picked
   `class_weight='balanced'`, exactly the Phase 4 warning (Decision #33).
2. **Tuning helped XGBoost most** (+2.36 pp F1, 0.7683 -> 0.7920) and Random Forest least (+0.57 pp,
   0.8021 -> 0.8077). The trimmed forest search reproduced the original grid's 0.8066 within 0.11 pp
   in 428 s rather than 10,935 s, which is why Decision #39 chose it.
3. **Random Forest is the nominal leader under stratified CV** (0.8077, ROC-AUC 0.9282, PR-AUC 0.9086),
   followed by XGBoost (0.7920). The dummy's F1 of 0.0000 by construction is why F1 for the cancelled
   class, not accuracy, is primary.
4. **All tuned configurations were chosen under `StratifiedKFold`**, which lets duplicate rows appear in
   both training and validation folds. These scores are therefore optimistic. The duplicate-robust check
   below is the honest within-dataset estimate.

**Duplicate-robust check (Decision #36).** Group key = the 24 V7 feature columns only (target excluded);
no group appears in both train and validation in any of the 5 folds (verified count = 0 in every fold),
and validation cancellation rates span 0.3555-0.3810 (2.55 pp).

| Model (tuned) | Stratified F1 | GroupKFold F1 | Difference | Stratified ROC-AUC | Grouped ROC-AUC |
|---|---|---|---|---|---|
| DummyClassifier | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |
| LogisticRegression | 0.7138 | 0.7122 | -0.0016 | 0.8513 | 0.8501 |
| RandomForest | 0.8077 | 0.7536 | **-0.0541** | 0.9282 | 0.8911 |
| XGBoost | 0.7920 | 0.7522 | **-0.0398** | 0.9182 | 0.8887 |

The tree models lose 4-5 pp when duplicates are grouped, while the linear model barely moves: the trees
were partly memorising identical rows. Under this honest scheme RandomForest (0.7536) and XGBoost
(0.7522) are separated by only 0.14 pp against ~1 pp fold standard deviations — a tie within noise.

**Selected model (Decision #40): XGBoost, locked for Phases 6 and 7.** Configuration: 400 rounds, depth
7, learning rate 0.2, subsample/colsample_bytree 0.8, `min_child_weight=5`, `scale_pos_weight=1.7`,
`reg_lambda=1`. The agreed rule is highest F1 with ties going to the simpler model. Because the tuned
configs were selected on duplicate-inflated stratified scores, the honest grouped numbers decide the tie:
RandomForest's 0.14 pp lead is inside the fold noise, and its 200 trees reach depth 30 with **2,641,018
leaves**, about 100 times XGBoost's **25,545** leaves (depth 7), with 11.8 s vs 6.3 s mean fit time. That
size makes the saved model and SHAP explanations/app impractical. LogisticRegression is simpler still but
4 pp behind on the grouped check — a real gap, not a tie. The test set was never used in this decision.

**Phase 6 reporting rule (Decision #41).** The stratified CV F1 of 0.7920 must **not** be quoted as
expected performance. Phase 6 reports the grouped CV F1 (0.7522) alongside the full-test and
deduplicated-test (15,337 rows) numbers, with row counts and class balance.

## 7. Evaluation & Error Analysis
**Source:** `notebooks/06_evaluation.ipynb` (executed, 29 cells). Figures:
`reports/figures/06_threshold_tradeoff.png`, `06_confusion_matrices.png`, `06_error_by_deposit.png`.
The test set (23,842 rows) was scored **once**; every metric here reuses that single score array.

**Threshold (Decision #42).** Before scoring the test set, out-of-fold risk scores were built on the
95,366 training rows with `GroupKFold` (zero duplicate groups crossing folds) and the F1-maximising
threshold was selected: **0.499975**, effectively the default 0.5. OOF F1 was 0.752563 at the chosen
threshold vs 0.752528 at 0.5 (difference 0.000035), with OOF precision 0.7547 and recall 0.7505. The
reported 0.5 and chosen columns are therefore identical. The test set did not influence this choice.

**Three honest numbers (Decision #43).** The random-split test score must not be quoted alone.

| Evidence | F1 (canceled) | What it answers |
|---|---|---|
| Random-split test, full 23,842 rows | **0.8012** | Score on the held-out rows, but ~36% have a train copy and Non Refund is near-deterministic |
| `GroupKFold` CV (Phase 5) | **0.7522** | Duplicate-robust estimate within the training data |
| V7-deduplicated test, 15,315 rows | **0.6348** | Score on test bookings with no exact copy in train (primary dedup key) |
| Continuity row: Phase-4-key dedup, 15,337 rows | 0.6349 | Same calculation with the 31-feature key that produced the logged 15,337 |

**Realistic performance on genuinely unseen bookings lies between the last two, roughly 0.63-0.75.**
The drop is not purely a class-balance effect: the deduplicated subsets have 27.24% canceled vs 37.08%
on the full test, and ROC-AUC still falls from 0.9237 to 0.8432 (a prevalence-independent metric).

**Full test metrics (both thresholds identical).** Accuracy 0.8509, precision 0.7926, recall 0.8100,
F1 0.8012, ROC-AUC 0.9237, PR-AUC 0.8999; confusion matrix TN 13,128 / FP 1,874 / FN 1,680 / TP 7,160.
On the primary V7-deduplicated subset: accuracy 0.7972, precision 0.6230, recall 0.6472, F1 0.6348,
ROC-AUC 0.8432, PR-AUC 0.6888; TN 9,509 / FP 1,634 / FN 1,472 / TP 2,700.

**Sensitivity — Non Refund removed, same scores, no refit.** Non Refund is 99.45% canceled in this data:
a dataset quirk, **not a business rule**. Excluding it drops the full-test F1 from 0.8012 to **0.7059**
(20,923 rows, 28.38% canceled, ROC-AUC 0.8867) but moves the V7-deduplicated F1 only from 0.6348 to
**0.6316** (15,261 rows, ROC-AUC 0.8420). About 9.5 pp of the headline score comes from that one
near-deterministic category; **the app must warn staff about it**.

**Error analysis (chosen threshold, full test).** Rates are conditional within each segment: FP rate among
actually-not-canceled bookings, FN rate among actually-canceled bookings.

| Segment | n | Cancel rate | FP | FN | FP rate | FN rate |
|---|---|---|---|---|---|---|
| No Deposit | 20,892 | 28.38% | 1,873 | 1,676 | 12.52% | 28.26% |
| Non Refund | 2,919 | 99.45% | 1 | 3 | 6.25% | 0.10% |
| Refundable | 31 | 22.58% | 0 | 1 | 0.00% | 14.29% |
| Lead 0-7 days | 3,916 | 9.24% | 73 | 230 | 2.05% | **63.54%** |
| Lead 181+ days | 5,023 | 57.24% | 315 | 205 | 14.66% | 7.13% |
| City Hotel | 15,731 | 42.40% | 1,231 | 1,121 | 13.59% | 16.81% |
| Resort Hotel | 8,111 | 26.75% | 643 | 559 | 10.82% | **25.76%** |
| Prior cancellation = 1 | 1,322 | 91.60% | 18 | 12 | 16.22% | 0.99% |

Errors concentrate in **No Deposit** bookings and at **short lead times**: 63.5% of 0-7 day
cancellations are missed. Resort Hotel has a higher FN rate than City Hotel. The deduplicated subsets keep
the rarer, non-repeated booking profiles (27.24% canceled), so they are a sanity check, not the production
mix.

**Time-shift robustness (separate experiment, training rows only).** The data confirms the seasonal
confound: 2015 covers months 7-12, 2016 months 1-12 and 2017 only months 1-8. Training on 2015-2016
(62,882 rows) and evaluating on 2017 (32,484 rows) with the locked configuration gives ROC-AUC 0.8249,
PR-AUC 0.7862, F1 0.6740 at both thresholds. That is 12.7 pp below the full-test F1, but the year windows
cover different seasons, so the drop must not be read as pure time drift.

## 8. Reliability
**Source:** `notebooks/06_evaluation.ipynb` Section E; `reports/figures/06_calibration_curve.png`.
Calibration was **assessed only** — no calibrator was fitted and the pipeline was not changed.

Brier score on the full test set: **0.1063**. Reliability bins (quantile, 10 bins):

| Mean risk score | Observed cancel rate | Gap (observed − score) |
|---|---|---|
| 0.0022 | 0.0042 | +0.0019 |
| 0.0244 | 0.0269 | +0.0025 |
| 0.0670 | 0.0638 | −0.0033 |
| 0.1353 | 0.0977 | −0.0375 |
| 0.2368 | 0.1586 | −0.0782 |
| 0.3736 | 0.2785 | −0.0951 |
| 0.5608 | 0.4639 | −0.0969 |
| 0.7727 | 0.6820 | −0.0906 |
| 0.9572 | 0.9321 | −0.0251 |
| 1.0000 | 1.0000 | 0.0000 |

In the middle of the range the scores overstate cancellation by 3.8-9.7 pp. This is expected from
`scale_pos_weight=1.7`, tuned in Phase 5 to favour recall: it deliberately shifts the decision function,
so the outputs are **risk scores, not probabilities by design**. Every app output and report statement must
use "risk score" unless a separately approved calibration step justifies otherwise. Limitations carried
forward: 63.5% of short-lead cancellations missed, higher FN rate at Resort Hotel, Non Refund is a data
quirk the app must flag, and the deduplicated subset over-represents rare booking profiles.

## 9. Explainable AI
**Source:** `notebooks/06_evaluation.ipynb` was reused unchanged; explanations in
`notebooks/07_explainability.ipynb` (executed, 25 cells). Reusable helper: `src/explain.py` (to be reused by
the Phase 8 app). Figures: `reports/figures/07_global_bar.png`, `07_global_beeswarm.png`,
`07_nonrefund_effect.png`, and `07_local_1..4_*.png`.

**Units (important).** SHAP values are in the model's raw margin, i.e. **log-odds of the risk score**,
deliberately shifted by `scale_pos_weight=1.7`. They are **not** percentage points and **not** probabilities.

**Verification before explaining.** Two independent refits of the locked pipeline gave identical predictions;
the refit confusion matrix (TN 13,128 / FP 1,874 / FN 1,680 / TP 7,160) matches Phase 6 exactly. The base
value is 0.041713 (shifted log-odds), and base + sum of SHAP values reconstructs the XGBoost margin with a
maximum error of **1.104e-05** over 200 rows (1.177e-05 on the 2,000-row sample, 3.925e-06 on the four
local rows). The one-hot aggregation maps all 65 encoded columns back to the 24 booking-time features by
summing their contributions.

**Global ranking (2,000 fixed-seed full-test rows, mean |SHAP| in log-odds).**

| Rank | Feature | Mean \|SHAP\| | Rank | Feature | Mean \|SHAP\| |
|---|---|---|---|---|---|
| 1 | deposit_type | 1.29113 | 6 | customer_type | 0.38949 |
| 2 | lead_time | 0.61613 | 7 | market_segment | 0.35845 |
| 3 | total_of_special_requests | 0.61040 | 8 | previous_cancellations | 0.28096 |
| 4 | required_car_parking_spaces | 0.48353 | 9 | arrival_date_week_number | 0.20039 |
| 5 | adr | 0.45195 | 10 | hotel | 0.17730 |

**Robustness of the ranking.** On a fixed-seed 2,000-row sample of the V7-deduplicated test subset the
Spearman rank correlation with the full-test ranking is **0.9591**. The same five features lead, but their
order changes: full = deposit_type, lead_time, special_requests, parking, adr; dedup = parking, lead_time,
special_requests, deposit_type, adr. `deposit_type` moves 1 → 4, `previous_cancellations` 8 → 13 and
parking 4 → 1. Removing the 242 Non Refund rows from the 2,000-row sample pushes `deposit_type` from rank
**1 to 5** and makes `total_of_special_requests` rank 1: the category's dominance is a data artefact.

**Comparison with Phase 3 and domain knowledge.** Lead time (9.60% → 67.65% cancellation), special
requests (47.77% at zero vs 5.00% at five), parking, ADR, customer type and market segment all agree with
the EDA and with booking-time intuition. `previous_cancellations` ranks only 8th despite its 91.68% raw
rate, most likely because correlated features share credit — and on the deduplicated sample it falls to
13th, a caveat about attribution rather than evidence that history is unimportant. `deposit_type` ranks
first only because Non Refund is 99.45% canceled in this dataset — a **dataset quirk, not a business rule**.
The app must warn staff about it. **SHAP describes what the model uses — association in these data, not
causes of cancellation**; the ranking is not a causal ordering and does not transfer automatically.

**Four deterministic local explanations.**

| Case | Row | Actual | Risk score | Lead time | Deposit |
|---|---|---|---|---|---|
| Typical high-risk, No Deposit | 75689 | 1 | 1.0000 | 312 | No Deposit |
| Short-lead missed cancellation | 467 | 1 | 0.1782 | 6 | No Deposit |
| Non Refund (data quirk) | 75144 | 1 | 1.0000 | 292 | Non Refund |
| Typical low-risk, correct | 43736 | 0 | 0.0844 | 42 | No Deposit |

Waterfall figures: `07_local_1_typical.png`, `07_local_2_short_lead.png`, `07_local_3_Non.png`,
`07_local_4_typical.png`. The high-risk case was deliberately reselected among **No Deposit** bookings so
the three non-quirk examples cover a typical high-risk booking, a missed cancellation and a low-risk
booking; row 74013 was dropped because it duplicated the Non Refund quirk example. The missed short-lead
cancellation scores only 0.1782 despite being canceled — the mechanism behind the 63.5% FN rate in the
0-7 day segment; the low-risk case at 0.0844 is the app's "low risk" example.

Plain-language attributions — top three factors **raising** and **lowering the risk score** in each case,
described as associations with no percentages and no causal claims:

- **High-risk (row 75689):** raises — previous cancellations; a prior-cancellation indicator; a long lead
  time. Lowers — customer type; the No Deposit deposit type; arrival date year.
- **Short-lead miss (row 467):** raises — market segment; customer type; no parking request. Lowers — a
  short lead time; the No Deposit deposit type; special requests.
- **Non Refund quirk (row 75144):** raises — the Non Refund deposit type; previous cancellations; a
  prior-cancellation indicator. Lowers — customer type; a low daily rate; arrival date year.
- **Low-risk (row 43736):** raises — a short stay; no parking request; meal. Lowers — customer type; the
  No Deposit deposit type; special requests.

**Bias and limitations.** `hotel` and `market_segment` can act as proxies for guest or channel
characteristics and must not be used to discriminate. `country` is excluded (Decision #27). The data cover
only two Portuguese hotels with arrivals from 2015 to 2017, so generalisation to other properties,
countries or periods is unproven. Non Refund is a dataset artefact the app must flag. Correlated features
share SHAP credit; the beeswarm shows categoricals as arbitrary integer codes; scores are shifted risk
scores, not probabilities; and the deduplicated ranking reorders the top features. Explanations describe
this model on these data, not causes of cancellation.

## 10. Application & Deployment
**Artifacts (tracked in git):** `models/hotel_cancel_pipeline.joblib` (2.00 MB — preprocessing + locked
XGBoost) and `models/metadata.json` (5.5 KB). Metadata records the 24 features, fitted categorical
categories, training min/max/median, mode defaults, the fixed threshold 0.5, and the three honest F1 numbers
with their labels. The reloaded artifact reproduces Phase 6 exactly (confusion matrix
`[13128, 1874, 1680, 7160]`, F1 0.8012) and the four example scores match Phase 7.

**App (`app/streamlit_app.py`).** Staff enter **raw booking fields** — booking and arrival dates, lead time,
night and guest counts, ADR, history, deposit type, etc. The app derives `total_nights`, `total_guests`,
`has_previous_cancellation`, `arrival_weekday` and the date parts with `src/features.py`, replicating the
dataset's own week-number convention (`%U` + 1 for 2015-2016, plain `%U` from 2017) — verified on 2,000
real rows, then on all 119,208. Defaults are the training mode/median, so the first screen is a typical
booking (`Online TA`, `Transient`, `No Deposit`). The date convention is logged in Decision #47.

**Validation and warnings.** Required fields and unknown categories get friendly messages; zero total guests
and negative ADR are rejected; zero nights, out-of-training-range numerics and inconsistent date/lead-time
combinations warn rather than crash. Non Refund (dataset quirk) and short-lead bookings carry explicit
warnings, and an arrival year outside 2015-2017 shows an extrapolation warning. A fixed notice states that
this is decision-support only and no personal data is entered or stored.

**Output and explanation.** A **risk score** and higher/lower label at threshold 0.5 — never a probability —
plus plain-language factors from `src/explain.py`: categorical values are shown (`market segment: Online TA`),
and the five date columns are summed into one `arrival date / season` factor. All 24 per-feature SHAP values
remain available in a collapsed Technical details expander. `?arrival_year=2026` previews the future-year
warning.

**Tests and launch.** `tests/test_app.py` runs eight built-in `AppTest` checks (all passing), with no extra
test library. Launch locally with `.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py`.
Dependencies are pinned in `requirements.txt`; `requirements-app.txt` omits Jupyter and statsmodels.

**Deployment: not executed.** `docs/deployment.md` documents Streamlit Community Cloud steps, including a
private GitHub repo, and lists the actions the team must perform themselves. No credentials or deployment
command were used by the automation.

## 11. Limitations & Ethics
**Decision-support only.** The prototype never cancels, rejects or penalises a booking automatically;
staff make the final decision. No personal data is entered or stored by the app.

**Performance caveat.** The random-split test F1 (0.8012) is **optimistic, inflated by duplicate
bookings**. Report the deduplicated test F1 (0.6348) and grouped CV F1 (0.7522) alongside it; realistic
performance on new bookings lies between 0.6348 and 0.7522 (Decisions #41/#43).

**Arrival-year extrapolation.** The model was trained on 2015-2017 arrivals only, and `arrival_date_year`
is a model input. A 2026 booking is therefore outside the training range. The app shows a visible warning
that such a score is an extrapolation and that unseen years behave like the latest year seen (2017). A
sensitivity check on five fixed bookings (`reports/year_sensitivity.csv`) varied only the year across
2015/2016/2017: the risk score changed by **0.0582 on average** and at most **0.1866** (0.3496 / 0.1630 /
0.2059 for one booking). The 2026 score equalled the 2017 score for all five bookings. This is a limitation,
not a reason to change the locked model; validating 2026 would require recent labelled data.

**Bias and coverage.** `hotel` and `market_segment` can act as proxies for guest or channel characteristics
and must not be used to discriminate; `country` is excluded (Decision #27). Results come from two
Portuguese hotels with 2015-2017 arrivals and may not transfer to other properties, countries or periods.
Non Refund is a dataset artefact, not a business rule; the app warns about it and about short-lead bookings.

**Risk-score wording.** Scores are not probabilities: `scale_pos_weight=1.7` shifts the margin, calibration
gaps reach 9.7 pp and Brier is 0.1063. SHAP explains associations the model uses, not causes of cancellation.

## 12. Conclusion
The project delivers a reproducible end-to-end pipeline: leakage-safe booking-time features (V7, 24 inputs),
a documented split, a fair comparison of four algorithms, an honest evaluation, SHAP explanations and a
working Streamlit prototype.

XGBoost was selected because, under the duplicate-robust check the project commissioned, it was
statistically tied with Random Forest (0.7522 vs 0.7536 grouped F1) while being far smaller (25,545 leaves
versus 2.64 million) and cheaper to explain and serve. The headline random-split test F1 of 0.8012 is
**not** the expected real-world performance: with duplicates grouped the estimate is 0.7522 and on the
deduplicated test subset it is 0.6348. Realistic performance on unseen bookings lies between those two.

The main operational findings are that Non Refund is a near-deterministic dataset artefact rather than a
rule, short-lead (0-7 day) cancellations are the model's weakest segment, calibration is poor enough that
outputs must be called risk scores, and 2015-2017 training data cannot validate a 2026 booking. These are
reported openly in the app and in `docs/defense_notes.md`; the model was never changed to hide them. The
deliverable supports reservations staff — it does not make decisions for them.

## 13. How to Reproduce
1. **Environment.** Python 3.11+; create `.venv` and `pip install -r requirements.txt` (exact versions are
   pinned). For the app only, `pip install -r requirements-app.txt` is sufficient.
2. **Data.** Download `hotel_bookings.csv` as described in `data/README.md` and place it in `data/raw/`
   (never modify it). `data/processed/hotel_bookings_clean.csv` and `split_indices.csv` are git-ignored and
   regenerated by notebooks 01-04; the saved seed is 42.
3. **Analysis notebooks**, top to bottom: `01_problem_and_data_understanding.ipynb`,
   `02_data_cleaning.ipynb`, `03_eda.ipynb`, `04_preprocessing_and_features.ipynb`, `05_modeling.ipynb`,
   `06_evaluation.ipynb`, `07_explainability.ipynb`. Model selection and tuning use training rows only.
4. **Artifact (optional rebuild).** `.venv\Scripts\python.exe scripts\build_artifacts.py` refits the locked
   configuration, writes `models/hotel_cancel_pipeline.joblib` + `models/metadata.json`, and verifies the
   reloaded model reproduces Phase 6's confusion matrix. Arrival-year sensitivity:
   `.venv\Scripts\python.exe scripts\year_sensitivity.py`.
5. **App.** `.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py` (the app needs only `models/`
   and the pinned packages, not the dataset).
6. **Checks.** `.venv\Scripts\python.exe tests\test_app.py` runs eight `AppTest` checks.
7. **Deployment.** Follow `docs/deployment.md` for Streamlit Community Cloud; deployment is not performed
   by the repository automation.
