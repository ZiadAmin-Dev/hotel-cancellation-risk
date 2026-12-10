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

**Side checks.** Capping ADR at the training-set 99th percentile (252.0) changed Logistic Regression F1 from 0.6990 to 0.6994 with unchanged ROC-AUC/PR-AUC, so ADR stays raw (Decision #32). `class_weight='balanced'` raised F1 from 0.6990 to 0.7139 while ROC-AUC stayed at 0.8513 and PR-AUC slipped from 0.8287 to 0.8283 - it moves the decision threshold rather than improving the ranking, so the imbalance question is carried into Phase 5 tuning and the Phase 7 threshold decision (Decision #33). No resampling is used anywhere.

**Known limitations carried forward.** `arrival_date_year` is retained because it improves CV F1, but it is not a genuine user input for the app (the model was trained on 2015-2017 arrivals). 645 zero-night bookings and 223 bookings with `adults == 0` remain in the data as documented Phase 2 limitations, and the ~36% train/test duplicate overlap will make Phase 6 test metrics optimistic.

## 6. Models (baseline vs tuned comparison table)
> **Status: provisional — Phase 5 is not finished.** Every number below is a real measurement stored in
> `reports/05_model_comparison.csv`, but XGBoost tuning, the `GroupKFold` duplicate-robust check, the two
> Phase 5 figures and the final model selection are still outstanding. The tuned Random Forest row comes
> from the original (untrimmed) search space and will be replaced when the notebook is re-run
> (Decisions #38-#39). Do not quote this section as final.

**Protocol.** 5-fold `StratifiedKFold` (seed 42) on the **training rows only** (95,366). Same 24 V7
features and same pipeline for all four models, so differences come from the algorithm, not the input.
Hyperparameters are tuned with `RandomizedSearchCV` on the training folds, ranked by F1 for the
cancelled class; ROC-AUC and PR-AUC are reported as support. The test set (23,842 rows) has not been
scored. `RANDOM_STATE = 42` everywhere.

| Stage | Model | CV F1 | ROC-AUC | PR-AUC | Mean fit | Complexity |
|---|---|---|---|---|---|---|
| baseline | DummyClassifier (`prior`) | 0.0000 ± 0.0000 | 0.5000 | 0.3708 | 3.1 s | floor |
| baseline | LogisticRegression (L2, `C=1.0`) | 0.6990 ± 0.0025 | 0.8513 | 0.8287 | 4.9 s | 65 coefficients |
| baseline | RandomForest (100 trees, defaults) | 0.8021 ± 0.0022 | 0.9264 | 0.9063 | 9.2 s | mean depth 46.4, 1.3 M leaves |
| baseline | XGBoost (defaults, `hist`) | 0.7683 ± 0.0042 | 0.9101 | 0.8852 | 4.1 s | 100 rounds, depth 6, 8,184 nodes |
| tuned | LogisticRegression | **0.7138 ± 0.0041** | 0.8513 | 0.8283 | 4.7 s | `C=0.4103`, `class_weight='balanced'`; search 487 s |
| tuned | RandomForest | **0.8066 ± 0.0030** | 0.9286 | 0.9094 | 63.7 s | 400 trees, depth 30, `min_samples_leaf=1`, `max_features=0.5`, `class_weight='balanced'`; search 10,935 s |

**What the measurements already show.**

1. **Tuning Logistic Regression moved the threshold, not the ranking.** F1 rose 0.6990 -> 0.7138, but
   ROC-AUC stayed at exactly 0.8513 and PR-AUC slipped 0.8287 -> 0.8283. The search picked
   `class_weight='balanced'`, which is exactly the Phase 4 warning (Decision #33): weighting changes
   where the cut-off sits, not how well the model orders bookings.
2. **Random Forest is the strongest model so far, and tuning it bought +0.45 pp F1** (0.8021 ->
   0.8066) with ROC-AUC 0.9264 -> 0.9286. The gain is real but small, and it cost 3 h 02 m of search.
3. **XGBoost at library defaults is clearly behind Random Forest** (F1 0.7683 vs 0.8021), so it is the
   one model that must prove itself through tuning; it has not been tuned yet.
4. **The DummyClassifier's F1 is 0.0000 by construction** (it always predicts the majority class), which
   is why accuracy alone would be a misleading metric here and F1 for the cancelled class is primary.

**Still to add to this section.** Tuned XGBoost; the `StratifiedKFold` vs `GroupKFold` comparison on
identical rows (Decision #36); the default-vs-tuned figure and the CV-scheme figure; and the justified
selected candidate, which needs team approval before it is locked.

## 7. Evaluation & Error Analysis
_To be completed in Phase 6._

## 8. Reliability
_To be completed in Phase 6._

## 9. Explainable AI
_To be completed in Phase 7._

## 10. Application & Deployment
_To be completed in Phase 8._

## 11. Limitations & Ethics
_To be completed in Phase 8 (and refined after evaluation/XAI)._

## 12. Conclusion
_To be completed in Phase 8._

## 13. How to Reproduce
_To be completed in Phase 8._
