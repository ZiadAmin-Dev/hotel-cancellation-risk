# Defense notes — likely examiner questions

Short, evidence-based answers for the presentation. Every number comes from a saved output in `reports/`,
a notebook, or `models/metadata.json`; `docs/phases/phase_01.md` … `phase_08.md` have the full detail.

## 1. What is the problem and who uses the output?
Hotels lose revenue when bookings are cancelled, especially late cancellations. The model estimates
cancellation risk **at booking confirmation** so reservations and revenue-management staff can act early
(deposit, reminder, flexible rebooking). It is decision support only — staff decide.

## 2. Why machine learning rather than rules?
Cancellation depends on many interacting signals (lead time, deposit, guest history, channel, season). A
model produces a consistent risk score from historical bookings and can capture combinations a hand-written
rule list would miss. DummyClassifier gives F1 0 by construction; the selected XGBoost clearly beats it and
a simple logistic regression.

## 3. What data, license and generalization limits?
Kaggle *Hotel Booking Demand*, CC BY 4.0, Antonio et al. (2019). Two Portuguese hotels, arrivals July 2015 -
August 2017. No booking ID; duplicates and timing quirks. Results may not transfer to other properties,
countries or periods.

## 4. How did you prevent leakage?
Prediction moment = booking confirmation. `reservation_status`, `reservation_status_date`,
`assigned_room_type`, `booking_changes`, `country` and raw IDs are forbidden; `assert_no_forbidden` enforces
this in code. All imputation, encoding, scaling and category grouping live inside a pipeline fitted per fold.

## 5. How did you handle missing values and duplicates?
Dropped 180 zero-guest rows, one negative ADR and one ADR=5400; filled 4 missing `children` with 0; mapped
`meal=Undefined` to SC; replaced raw agent/company IDs with presence flags. Exact duplicates were **kept**
(no booking ID) but measured: 35.67% of test rows have a train copy, which is why the evaluation is repeated
on deduplicated data.

## 6. Why those three algorithms?
Logistic Regression (linear, low variance, readable), Random Forest (averages deep trees, reduces variance)
and XGBoost (boosted shallow trees, reduces bias, regularised) fail differently on the same data, so the
comparison is meaningful. DummyClassifier is the floor.

## 7. Why the V7 feature set?
Nine variants were compared with identical folds. V7 (24 features) tied the best F1 within 0.22 pp fold
noise, led ROC-AUC (0.9264) and PR-AUC (0.9063) and dropped redundant `distribution_channel`. Removing the
arrival-date fields cost 0.5-0.8 pp F1, so the date parts stayed.

## 8. Why tune class weights and fix the threshold at 0.5?
`class_weight='balanced'` raised logistic-regression F1 from 0.6990 to 0.7138 while ROC-AUC stayed exactly
0.8513 — it moved the cut-off, not the ranking. The threshold was therefore chosen **before** test scoring
from GroupKFold out-of-fold scores: the F1 optimum was 0.499975, effectively the default 0.5 (Decision #42).

## 9. Why XGBoost and not Random Forest?
Under stratified CV RF scored 0.8077 vs XGB 0.7920, but that was duplicate-inflated. With `GroupKFold` the
gap collapsed to 0.7536 vs 0.7522 — noise. RF's 200 trees at depth 30 hold **2,641,018 leaves** (about 100x
XGBoost's 25,545 at depth 7), with 11.8 s vs 6.3 s mean fit time, making the saved model, SHAP and app
impractical. The tie-break goes to the smaller model (Decision #40).

## 10. Why not quote 0.80 as expected performance?
That is the random-split test F1 (0.8012), **optimistic, inflated by duplicate bookings**. The honest numbers
are deduplicated test **0.6348** and grouped CV **0.7522**; realistic performance on unseen bookings lies
between them. All three are shown together in the app and report.

## 11. What did GroupKFold prove?
Identical feature vectors were kept in one fold (zero groups crossed train/validation). RF fell 0.8077 →
0.7536 (-5.41 pp), XGB 0.7920 → 0.7522 (-3.98 pp), logistic regression barely moved (0.7138 → 0.7122).
The tree models were partly memorising duplicates.

## 12. Where is the model weak?
False positives and false negatives concentrate in **No Deposit** bookings (FP rate 12.52% among the
not-canceled, FN rate 28.26% among canceled). Short-lead (0-7 day) bookings miss **63.5%** of cancellations;
Resort Hotel's FN rate (25.76%) exceeds City Hotel's (16.81%). These are shown in the app as warnings.

## 13. Is the output a probability?
No. Brier score is 0.1063 and mid-range risk scores overstate cancellation by 3.8-9.7 pp. `scale_pos_weight=1.7`
deliberately shifts the decision function. Outputs are labelled **risk scores**, never probabilities; no
calibrator was fitted (Decision #43).

## 14. What does SHAP show, and is it causal?
TreeExplainer decomposes the risk score into log-odds contributions; the 65 one-hot columns are summed back
to the 24 booking-time features, and the five date columns are grouped into one "arrival date / season"
factor for staff (all raw values remain in a Technical details expander). SHAP describes **association in
these data**, not causes. `deposit_type` ranks first only because Non Refund is near-deterministic here.

## 15. Does the model work for 2026 bookings?
It is an extrapolation. Training covers 2015-2017 only and `arrival_date_year` is an input, so the app warns
when the year is outside that window; unseen years take the same tree branches as 2017. In a five-booking
sensitivity test (`reports/year_sensitivity.csv`) varying only the year across 2015/2016/2017, the risk score
changed by **0.0582 on average** and at most **0.1866**; the 2026 score equalled 2017 for all five. Treat the
score as indicative, not validated for 2026. The locked model was not changed (Decision #49).

## 16. Is Non Refund a real business rule?
No. It is a dataset artefact: 99.45% of those bookings are cancelled, and removing them drops full-test F1
from 0.8012 to 0.7059 (-9.5 pp) while moving deduplicated F1 only from 0.6348 to 0.6316. The app warns staff
not to treat it as universal.

## 17. What about bias and fairness?
`hotel` and `market_segment` can act as proxies for guest/channel characteristics and must not be used to
discriminate; `country` is excluded (Decision #27). Data cover only two Portuguese hotels in 2015-2017, so
fairness and generalization need review before operational use. SHAP explanations are part of that review.

## 18. Does the app need the dataset / how is it deployed?
No dataset is needed at runtime — only `models/hotel_cancel_pipeline.joblib` (2 MB) and `models/metadata.json`.
Local launch: `.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py`. Eight built-in `AppTest`
checks pass. Community Cloud steps (including a private repo) are documented in `docs/deployment.md`;
**no deployment was executed** and no credentials are held here.

## 19. Why is the cleaning in a notebook and not in `src/`?
Because notebook 02 is the place where the evidence belongs: the before/after table, the ADR top-10 gap and Decisions #20-#25 sit next to the code that produced the cleaned CSV. The cleaning runs once, is executed and reproducible, and is not reused by any other component — the app never cleans data, it only validates a new booking's inputs and scores it with the saved pipeline. `src/cleaning.py` is therefore only a pointer note, not an active module (Decision #51). Validation follows the same pattern: it lives in `app/streamlit_app.py` and is covered by `tests/test_app.py`, so `src/validation.py` is intentionally unused. This is a placement choice, not missing work.
