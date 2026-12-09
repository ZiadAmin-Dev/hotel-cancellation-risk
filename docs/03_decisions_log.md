# Decisions Log — Hotel Cancellation Risk Manager

Use this log to record every important project decision so future sessions (and the team) know **what** was decided, **why**, and **what alternatives were considered**.

## How to use
- Add a new row for any decision that affects data, features, modeling, evaluation, or the app.
- Do not silently change a previous decision; add a new row that supersedes it and explain why.
- Keep reasons short but specific (include evidence/phase when available).
- "Approved by" should name the team/person who confirmed the decision.

## Decision table

| # | Date | Phase | Decision | Reason | Alternatives considered | Approved by |
|---|---|---|---|---|---|---|
| 1 | 2026-03-11 | Setup | Use Python 3.11 and the listed core libraries (pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, statsmodels, joblib, streamlit, jupyter). | Matches course needs, simple stack, supports tabular ML + XAI + Streamlit app. | Add more frameworks/tools now; pin versions immediately. | Team (initial setup) |
| 2 | 2026-03-11 | Setup | Use `RANDOM_STATE = 42` everywhere randomness is involved. | Reproducibility and consistent comparisons across notebooks/models. | Different seeds per phase; no fixed seed. | Team (initial setup) |
| 3 | 2026-03-11 | Setup | Primary split: stratified 80/20 train/test on `is_canceled`; also run a time-based split as an extra reliability check in Phase 6. | Stratification preserves class balance; time-based check evaluates robustness to time shift. | Random split only; time split only; cross-validation only. | Team (initial setup) |
| 4 | 2026-03-11 | Setup | All preprocessing must live inside a scikit-learn `Pipeline`/`ColumnTransformer` and learned transforms fit on training data only. | Prevents leakage and guarantees the same preprocessing in training and app inference. | Manual preprocessing in notebooks; separate ad-hoc app preprocessing. | Team (initial setup) |
| 5 | 2026-03-11 | Setup | Categorical encoding default: `OneHotEncoder(handle_unknown="ignore")`; group rare categories where needed. | Simple, robust for unseen categories, works with linear and tree models. | Target encoding; ordinal encoding for nominal features; leave raw categories. | Team (initial setup) |
| 6 | 2026-03-11 | Setup | Apply scaling only where the model needs it (Logistic Regression); do not scale tree models unnecessarily. | Keeps pipelines appropriate to model assumptions and easier to explain. | Scale all features for all models; no scaling at all. | Team (initial setup) |
| 7 | 2026-03-11 | Setup | Model set: `DummyClassifier` (reference), `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`. | Covers trivial baseline + linear baseline + two meaningfully different nonlinear ensembles. | Use only one complex model; add many more models. | Team (initial setup) |
| 8 | 2026-03-11 | Setup | Model selection/tuning uses cross-validation on training data; test set is touched once at the end of Phase 6. | Honest evaluation and prevents test-set overfitting. | Tune on test set; repeated test-set checks during tuning. | Team (initial setup) |
| 9 | 2026-03-11 | Setup | Save plots to `reports/figures/` with clear names (e.g., `03_lead_time_vs_cancel.png`). | Reproducible reporting and easy reuse in final report/slides. | Keep plots only inside notebooks; ad-hoc filenames. | Team (initial setup) |
| 10 | 2026-03-11 | Setup | Mark `reservation_status` as FORBIDDEN (leakage). | It directly encodes the booking outcome. | Keep as feature; use for post-hoc analysis only without labeling as forbidden. | Team (initial setup) |
| 11 | 2026-03-11 | Setup | Mark `reservation_status_date` as FORBIDDEN (leakage). | It is set when final status is known (post-outcome). | Keep as feature; engineer features from it. | Team (initial setup) |
| 12 | 2026-03-11 | Setup | Mark `assigned_room_type` as FORBIDDEN by default (leakage/timing). | Room assignment happens at/near check-in and is not reliably known at booking time. | Treat as booking-time feature; revisit only with strong evidence. | Team (initial setup) |
| 13 | 2026-03-11 | Setup | Define prediction moment as booking confirmation; any information that can change after confirmation is forbidden. | Aligns feature availability with the real decision point and prevents post-booking leakage. | Predict at booking creation; predict at check-in; allow post-booking fields. | Team |
| 14 | 2026-03-11 | Setup | Mark `booking_changes` as FORBIDDEN. | It accumulates between booking and arrival/cancellation (post-booking information). | Keep as feature; use only changes known at confirmation (not available in dataset). | Team |
| 15 | 2026-03-11 | Setup | Keep `days_in_waiting_list` as a FEATURE. | It counts days before confirmation, so it is known at the prediction moment. | Treat as post-booking/process-dependent and exclude; binarize into waited/not-waited only. | Team |
| 16 | 2026-03-11 | Setup | Exclude `country` by default (FORBIDDEN for now), but investigate in Phase 3 EDA (cancellation rate by country and missingness). | Possible check-in recording leakage plus high cardinality; needs evidence before use. | Keep as feature now; drop permanently without investigation; group into regions immediately. | Team |
| 17 | 2026-03-11 | Setup | Replace `agent` and `company` raw ID columns with binary flags `has_agent` and `has_company` (created in Phase 2/4), then drop raw IDs. | Raw IDs are high-cardinality and missing-heavy; binary presence is simpler and less leaky/noisy. | Keep raw IDs as categoricals; group top-k IDs; drop entirely with no flags. | Team |
| 18 | 2026-03-11 | Setup | Duplicates: conservative rule — keep exact duplicates (likely genuine group bookings; no booking ID). Report count in Phase 2 and record as limitation. In Phase 6, also report test metrics on a deduplicated test set as a sanity check. | Avoid deleting potentially valid records without evidence; still test sensitivity to duplicates. | Drop all exact duplicates; dedupe only by a subset of columns; keep but weight rows. | Team |
| 19 | 2026-03-11 | Setup | Dataset license will be copied from the Kaggle page after download and recorded in `data/README.md` and the report. | License/terms must be captured accurately from the source. | Assume a license now; omit license note. | Team |
