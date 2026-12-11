# Phase 8 — Application & Deployment (Streamlit)

**App:** `app/streamlit_app.py`
**Artifacts:** `models/hotel_cancel_pipeline.joblib` (2.00 MB), `models/metadata.json` (5.5 KB)
**Scripts:** `scripts/build_artifacts.py`, `scripts/year_sensitivity.py`
**Tests:** `tests/test_app.py` (8 built-in `AppTest` checks)
**Status:** complete 2026-12-11. Project complete. No online deployment was performed.

---

## 1. What this phase is for

Phases 1-7 produced evidence; Phase 8 makes it usable. A reservations employee enters a booking, gets a
risk score and an explanation, and sees the warnings that matter. The app is **decision support only**: it
does not cancel, reject or penalise any booking, and no personal data is entered or stored.

---

## 2. Artifact and metadata

`scripts/build_artifacts.py` fits the locked XGBoost pipeline on all 95,366 training rows, saves it with
`joblib`, and writes metadata containing: the 24 V7 features, fitted categorical categories, training
min/max/median for numeric inputs, mode categorical defaults, a typical arrival/booking date, threshold
**0.5**, and the three honest F1 numbers with labels. The reloaded artifact reproduces Phase 6 exactly:
confusion matrix `[13128, 1874, 1680, 7160]`, F1 0.8012, ROC-AUC 0.9237, PR-AUC 0.8999, and the four Phase 7
example scores (0.999990 / 0.178243 / 0.999967 / 0.084357). File sizes: 2.00 MB and 5.5 KB — small enough
to track, no data or personal information inside.

---

## 3. Raw-field form and derived features

The form collects **raw booking fields**: booking and arrival dates, lead time, weekend/week nights, adults,
children, babies, ADR, previous cancellations/bookings, waiting-list days, parking and special requests,
repeated-guest/agent/company flags, and the eight booking-time categoricals.

`src/features.py::add_engineered_features` derives `total_nights`, `total_guests`,
`has_previous_cancellation` and `arrival_weekday`; `arrival_date_parts` derives year, month, week number and
day from the date picker. The week number follows the **dataset's own inconsistent convention**:
`strftime('%U') + 1` for 2015-2016 and plain `%U` from 2017. Verified on 2,000 sampled rows and then all
119,208 cleaned rows (100% match for every date part). Form defaults are training modes/medians from
metadata, so the first screen shows `City Hotel / Online TA / Transient / No Deposit` rather than rare
categories (Decision #47).

---

## 4. Validation, warnings and fixed notice

- **Reject with friendly messages:** zero total guests, negative ADR, missing "Other..." category value,
  arrival before booking date.
- **Warn:** zero total nights; numeric values outside the training range stored in metadata; lead time
  inconsistent with the dates (>7 days difference); unknown categories (encoder ignores them, all-zero
  indicators).
- **Non Refund warning:** 99.45% canceled in training — a dataset quirk, not a business rule.
- **Short-lead warning:** 0-7 day bookings are the weakest segment, with 63.5% of cancellations missed.
- **Extrapolation warning:** arrival year outside 2015-2017 means an unverified future-year prediction;
  unseen years fall into the 2017 branches. `?arrival_year=2026` previews this.
- **Fixed notice:** decision-support prototype; no automatic cancellation/rejection/penalty; no personal
  data entered or stored.

No path crashes on bad input; explanation failures are caught and shown as a warning.

---

## 5. Output and explanation

The app shows a **risk score** and a higher/lower label at threshold 0.5 — never a probability — because
`scale_pos_weight=1.7` shifts the scores and calibration is poor (Brier 0.1063, gaps up to 9.7 pp).

`src/explain.py` supplies the same TreeExplainer + one-hot aggregation used in Phase 7. Categorical factors
show their **values** (`market segment: Online TA`, `customer type: Transient`), and the five date columns
are summed into one factor called **arrival date / season**. All 24 per-feature SHAP values remain visible
in a collapsed **Technical details** expander, so nothing is hidden (Decision #48). SHAP is described as
association, not causation.

The About-the-model panel shows the three numbers in the honest order: deduplicated test **0.6348**,
grouped CV **0.7522**, random-split test **0.8012** (labelled "optimistic, inflated by duplicate bookings"),
with the sentence that realistic performance on new bookings lies between the first two.

---

## 6. Arrival-year sensitivity

The locked model was **not** changed. Five fixed bookings were rescored with only `arrival_date_year`
varying across 2015/2016/2017 (`reports/year_sensitivity.csv`): the risk score changed by **0.0582 on
average** and at most **0.1866** (one booking: 0.3496 / 0.1630 / 0.2059). The 2026 score equalled the 2017
score for all five, confirming that future years are extrapolations rather than validated predictions.
Recorded as a report limitation, a defense-note question and an app warning (Decision #49).

---

## 7. Tests and how to run

`tests/test_app.py` uses the built-in `streamlit.testing.v1.AppTest` — no new library. All **8/8** checks
pass: valid input, missing field, unknown category, zero guests, Non Refund warning, SHAP section, grouped
factor wording, out-of-range year warning.

```powershell
.venv\Scripts\python.exe tests\test_app.py
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Dependencies are pinned in `requirements.txt`; `requirements-app.txt` omits Jupyter and statsmodels.

---

## 8. Decisions in this phase

| # | Decision |
|---|---|
| 47 | Dataset date convention, metadata-derived defaults, `?arrival_year` demo parameter |
| 48 | Categorical values and grouped "arrival date / season" factor; technical expander in `src/explain.py` |
| 49 | Extrapolation warning + year sensitivity as limitation; locked model unchanged |
| 50 | Pinned requirements, app-only requirements, tracked artifacts, AppTest checks, deployment not executed |

---

## 9. The 45-second version

> "Phase 8 delivers the Streamlit prototype. It collects raw booking fields and derives the engineered
> features with the same code used in training, including the dataset's quirky week-number convention that
> I verified on all 119,208 rows. Defaults are typical training values, so the first screen is an ordinary
> booking. Validation rejects zero guests and negative ADR and warns on unusual values, unknown categories,
> Non Refund, short lead times and future arrival years. The output is a risk score — not a probability —
> with plain-language SHAP factors that include category values and a grouped arrival-date factor, while a
> technical expander keeps all 24 per-feature values. The About panel shows 0.6348, 0.7522 and 0.8012 in
> that order. Eight built-in app tests pass; local launch works with no dataset needed. We did not deploy."

---

## 10. If the professor asks...

**"Does the app need the training data?"** No. It loads only the tracked pipeline and metadata; the CSVs are
git-ignored and never read at runtime.

**"Why do the form defaults come from metadata?"** So the first screen is a typical booking (Online TA,
Transient, No Deposit) rather than rare categories; modes/medians are stored at build time, not guessed.

**"How do you know the date maths is right?"** We replicated the dataset's inconsistent week convention and
checked year, month, week, day and weekday against all 119,208 cleaned rows — 100% agreement.

**"Why is 2026 not validated?"** The training data end in 2017. The app warns, and the five-booking
sensitivity test shows 2026 behaves exactly like 2017; that is extrapolation, not evidence of correctness.

**"Where is the deployment?"** Not executed by this project. `docs/deployment.md` lists the Community Cloud
steps, including private-repo access, and exactly what the team must do themselves.

---

## 11. What to show in the presentation

1. The live form with typical defaults and the three-number About panel.
2. The Non Refund and short-lead warnings in action.
3. A grouped explanation with category values, then open the Technical details expander.
4. `?arrival_year=2026` to show the extrapolation warning.
5. `python tests/test_app.py` — eight passing checks.
