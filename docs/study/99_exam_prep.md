# Final Revision Pack

## 1. Five-minute pitch of the whole project
> "We predict hotel booking cancellation at **booking confirmation** for reservations staff, so they can act early on risky bookings. The data is Kaggle's Hotel Booking Demand: 119,390 bookings, two Portuguese hotels, July 2015 to August 2017, 37% cancelled. This is supervised binary classification on `is_canceled`.
>
> The single most important decision is the prediction moment: it forbids `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, raw IDs and by default `country`. We enforce this with an assertion in code. We cleaned only 182 clearly broken rows and kept the duplicates because there is no booking ID.
>
> We froze a stratified 80/20 split — 95,366 train, 23,842 test, both 37.08% cancelled — and a V7 feature set of 24 booking-time features that expand to 65 model columns inside a pipeline. Then we compared a dummy, a logistic regression, a random forest and XGBoost with the same folds. Defaults gave 0.80 F1 for the forest and 0.77 for XGBoost; tuning brought XGBoost to 0.792.
>
> But those scores were inflated by duplicates. With `GroupKFold`, identical rows stayed together and the forest fell to 0.7536 while XGBoost fell to 0.7522 — a tie. The forest has 2.64 million leaves versus XGBoost's 25,545, so we locked XGBoost. We then scored the test set once: full-test F1 0.8012, but deduplicated test 0.6348. We report all three numbers together and say realistic performance is between 0.6348 and 0.7522.
>
> Non Refund is 99.45% cancelled — a dataset quirk, not a rule — and errors concentrate in No Deposit and short-lead bookings, where we miss 63.5% of cancellations. Calibration is poor, so outputs are risk scores, not probabilities. SHAP explains what the model uses, with a warning that this is association, not causation. The Streamlit app serves the saved pipeline with validation and warnings; it never makes the decision itself, and we did not deploy it."

## 2. One-page cheat sheet
**Key numbers**
- Raw 119,390 × 32; cleaned 119,208 × 32; 182 rows removed; cancelled 37.04% -> 37.08%.
- Train 95,366 / test 23,842; duplicates 31,994 raw, 8,505 on the Phase 4 key, 8,527 on V7.
- Three F1 numbers: **dedup test 0.6348**, **grouped CV 0.7522**, **random-split test 0.8012**.
- Threshold **0.499975** computed from OOF, logged as **0.5**; Brier **0.1063**; ROC-AUC 0.9237 full / 0.8432 dedup.
- Non Refund 99.36% in EDA, 99.45% in test; short-lead FN rate 63.54%; Resort FN 25.76% vs City 16.81%.
- Model size: RF **2,641,018 leaves** vs XGBoost **25,545**.
- Year sensitivity: mean range 0.0582, max 0.1866; 2026 score = 2017 for five examples.

**Final feature set V7 (24):** numeric 16 — `lead_time`, `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `days_in_waiting_list`, `adr`, `required_car_parking_spaces`, `total_of_special_requests`, `has_agent`, `has_company`, `has_previous_cancellation`, `total_nights`, `total_guests`. Categorical 8 — `hotel`, `arrival_date_month`, `meal`, `market_segment`, `reserved_room_type`, `deposit_type`, `customer_type`, `arrival_weekday`. Expands to 65 columns.

**Final model and settings:** XGBClassifier, `tree_method='hist'`, 400 rounds, depth 7, learning rate 0.2, subsample 0.8, colsample_bytree 0.8, `min_child_weight=5`, `scale_pos_weight=1.7`, `reg_lambda=1`, `RANDOM_STATE=42`.

**Decisions in order:** #3 split; #4 pipeline; #7 model set; #10–#16 forbidden columns; #18 keep duplicates; #20–#25 cleaning; #26 diagnostic-only look; #27 country excluded; #28–#35 V7; #36 GroupKFold; #38–#39 trim RF grid; #40 XGBoost; #41–#43 honest reporting; #44–#46 SHAP wording; #47–#50 app, defaults, extrapolation warning, deployment not executed.

**Main limitations:** two Portuguese hotels, 2015–2017; duplicates inflate random scores; Non Refund artefact; short-lead weakness; scores not calibrated; 2017 time check confounded by season; 2026 is extrapolation; `hotel`/`market_segment` possible proxies; `country` excluded.

## 3. Practice order with `docs/defense_notes.md`
1. Read the 5-minute pitch above until you can say it without notes.
2. Open `docs/defense_notes.md` and answer questions 1–5 aloud (problem, why ML, data, leakage, cleaning).
3. Then 6–10 (algorithms, features, imbalance, model choice, honest numbers).
4. Then 11–14 (GroupKFold, errors, calibration, SHAP).
5. Finish with 15–18 (2026, Non Refund, fairness, deployment).
6. For any answer you cannot give in 30 seconds, go back to the matching phase file below.

**Ten most likely questions and where to prepare them**
| Question | Phase file |
|---|---|
| Why classification and F1, not accuracy? | `phase_01_problem_and_data.md` |
| Why not cap ADR / why keep duplicates? | `phase_02_cleaning.md` |
| Is Non Refund leakage? | `phase_03_eda.md` |
| Why V7 and not all columns? | `phase_04_preprocessing.md` |
| Why XGBoost and not RandomForest? | `phase_05_modeling.md` |
| Why not quote 0.80? | `phase_06_evaluation.md` |
| Where is the model weakest? | `phase_06_evaluation.md` |
| Are SHAP values probabilities? | `phase_07_explainability.md` |
| Does the model work for 2026 bookings? | `phase_08_app.md`, `docs/defense_notes.md` Q15 |
| Is it deployed, and does the app need the dataset? | `phase_08_app.md`, `docs/deployment.md` |

## 4. What I do NOT claim
- I do **not** claim 0.8012 is expected real-world performance. It is the optimistic random-split score.
- I do **not** claim a probability. Scores are risk scores; calibration was assessed but no calibrator was fitted.
- I do **not** claim Non Refund is a business rule. It is a dataset artefact.
- I do **not** say SHAP gives causes. It shows associations the model uses.
- I do **not** claim the model is validated for 2026 or other hotels/countries.
- I do **not** claim no bias. `hotel` and `market_segment` may be proxies; fairness needs review.
- I do **not** claim the app makes decisions. It is decision support and stores no personal data.
- I do **not** claim we deployed. Local launch works; Community Cloud steps are documented but not executed.
- I do **not** claim every cleaning or feature choice was obvious. Each is a logged decision with a rejected alternative.
