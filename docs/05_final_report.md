# Final Report — Hotel Cancellation Risk Manager

> Skeleton report. Fill each section during/after the corresponding phase. Every claim should be supported by evidence from notebooks, figures, or saved metrics.

## 1. Introduction & Objectives
**Problem.** Hotels lose revenue when bookings are cancelled, especially late cancellations that leave rooms empty. If reservations staff can estimate cancellation risk at booking confirmation time, they can act early (e.g., request a deposit, send a reminder, offer flexible rebooking, or carefully overbook).

**Intended users.** Hotel reservations and revenue-management staff.

**Why ML is useful.** Cancellation risk depends on many interacting factors (lead time, deposit type, guest history, channel, seasonality, etc.). A supervised ML model can learn patterns from historical bookings and produce a consistent risk score for new bookings. Rule-based heuristics are harder to maintain and may miss non-obvious combinations.

**Objectives (Phase 1).**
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
_To be completed in Phase 4._

## 6. Models (baseline vs tuned comparison table)
_To be completed in Phase 5._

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
