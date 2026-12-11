# Phase 08 — Application and Deployment (Streamlit)

## 1. In one sentence (with an everyday analogy)
Phase 08 packages the trained pipeline as a tracked artifact and puts a safe interface in front of it — like shipping a versioned service with request validation, health checks and a runbook, rather than exposing raw model code.

## 2. Why this phase exists
A model that lives only in a notebook cannot help staff. But the interface must use exactly the training schema, must never crash on bad input, and must not overclaim what the score means.

## 3. Concepts you must understand first
- **joblib artifact** and **metadata**: see `02_glossary.md`. The app loads these only; it never reads the dataset.
- **raw fields vs engineered features**: staff enter nights, guests and a date; the app derives totals and date parts with `src/features.py`.
- **risk score vs probability**: outputs are labelled risk scores because `scale_pos_weight=1.7` shifts the margin.
- **AppTest**: built-in Streamlit testing, no extra library.

## 4. What we actually did, step by step
1. `scripts/build_artifacts.py` fits the locked pipeline on 95,366 rows, saves `models/hotel_cancel_pipeline.joblib` (**2.00 MB**) and `models/metadata.json` (**5.5 KB**). Metadata holds the 24 features, fitted categories, training min/max/median, mode defaults, threshold **0.5**, and the three honest F1 numbers. Reloading the artifact reproduced Phase 6 exactly: confusion matrix `[13128, 1874, 1680, 7160]` and example scores 0.999990 / 0.178243 / 0.999967 / 0.084357.
2. Built `app/streamlit_app.py` with **raw** fields: dates, lead time, weekend/week nights, adults/children/babies, ADR, history counters, waiting list, parking, special requests, repeated/agent/company flags, and eight categoricals. `add_engineered_features` derives totals, `has_previous_cancellation` and `arrival_weekday`; `arrival_date_parts` derives year/month/week/day from the date picker.
3. Date convention verified on **2,000 sampled rows and then all 119,208 cleaned rows**: weekday matches `strftime('%A')`; week number matches `strftime('%U') + 1` for 2015–2016 and plain `%U` from 2017 (Decision #47).
4. Defaults come from metadata: mode categoricals (`City Hotel`, `Online TA`, `Transient`, `No Deposit`, `BB`) and medians (lead time **69**, ADR 95, adults 2). The first screen is a typical booking, not a rare one.
5. Validation: reject zero total guests and negative ADR; warn on zero nights, out-of-training-range numerics, inconsistent date/lead-time, and unknown categories (encoder ignores them, all-zero dummies). Fixed notice: decision support only, no automatic cancellation, no personal data stored (Decision #50).
6. Warnings: Non Refund (99.45% cancelled in training, quirk not rule); short lead 0–7 days (63.5% of cancellations missed); arrival year outside 2015–2017 (extrapolation, unseen years behave like 2017). `?arrival_year=2026` previews this (Decision #49).
7. Output: **risk score** and higher/lower label at 0.5, never a probability. SHAP factors show categorical values and group the five date columns into **arrival date / season**; all 24 per-feature values stay in a Technical details expander, via `src/explain.py` (Decision #48).
8. About panel shows the three numbers in the honest order: **0.6348, 0.7522, 0.8012** with the "optimistic, inflated by duplicate bookings" label.
9. Eight `AppTest` checks pass: valid input, missing field, unknown category, zero guests, Non Refund warning, SHAP section, grouped factor wording, out-of-range year warning.
10. Dependencies pinned in `requirements.txt`; `requirements-app.txt` omits Jupyter and statsmodels. `docs/deployment.md` documents Streamlit Community Cloud, including private-repo access. **No deployment was executed.**

## 5. Decisions made in this phase
- **#47** Dataset date convention, metadata-derived defaults, `?arrival_year` demo parameter.
- **#48** Categorical values and grouped date factor; technical expander; helper in `src/explain.py`.
- **#49** Extrapolation warning and year sensitivity (mean range 0.0582, max 0.1866; 2026 = 2017 for five examples); model unchanged.
- **#50** Pinned requirements, app-only requirements, tracked artifacts, AppTest checks, deployment not executed.

## 6. Traps and examiner questions
**"Does the app need the training data?"** No — only the tracked pipeline and metadata.
**"Why do defaults come from metadata?"** So the first screen shows a typical booking; modes and medians are stored at build time.
**"How do you know the date maths is right?"** The convention was checked against all 119,208 cleaned rows with 100% agreement.
**"Why is 2026 not validated?"** Training ends in 2017; the app warns, and the sensitivity test shows 2026 behaves exactly like 2017.
**"Where is the deployment?"** Not executed. `docs/deployment.md` lists the Community Cloud steps and what the team must do.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `models/metadata.json` | Features, categories, ranges, defaults, threshold, three metrics | Long numeric ranges | 4 min |
| `app/streamlit_app.py` | Read top to bottom: load artifacts, form, validation, output, SHAP, expander | Styling details | 10 min |
| `src/features.py::arrival_date_parts` | The week-number convention and its docstring | Other functions | 3 min |
| `tests/test_app.py` | Eight check functions and the `main()` runner | AppTest internals | 4 min |
| `scripts/build_artifacts.py` | Save, metadata, reload verification | JSON assembly | 4 min |
| `docs/deployment.md` | Community Cloud steps and user-owned actions | — | 3 min |
| `docs/05_final_report.md` sections 10 and 13 | Written summary and reproduction steps | — | 4 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** `models/hotel_cancel_pipeline.joblib` and `models/metadata.json` tracked; Streamlit installed.
```powershell
.venv\Scripts\python.exe tests\test_app.py
```
Expected: eight `[PASS]` lines and `8/8 app checks passed`. This only exercises the app; no tracked file changes.

## 9. Self-test
1. What two files does the app load, and what is in each?
2. Name three raw fields and three derived features.
3. What validation rejects, and what only warns?
4. Why is the output called a risk score?
5. How are date features shown to staff, and where are the raw SHAP values?
6. What does `?arrival_year=2026` do?
7. Was the app deployed? Where are the steps?

## Answers
1. `hotel_cancel_pipeline.joblib` (preprocessing + model) and `metadata.json` (schema, ranges, defaults, threshold, metrics).
2. Raw: lead time, nights, guests, ADR, deposit type. Derived: `total_nights`, `total_guests`, `has_previous_cancellation`, `arrival_weekday`, date parts.
3. Rejects zero guests and negative ADR; warns on zero nights, out-of-range numbers, date mismatch, unknown categories, Non Refund, short lead, future year.
4. `scale_pos_weight=1.7` shifts the margin and calibration gaps reach 9.7 pp.
5. Grouped as one "arrival date / season" factor; all 24 values are in the Technical details expander.
6. It previews a future-year booking so the extrapolation warning appears.
7. No. Steps are in `docs/deployment.md`; local launch is the supported path.

## 10. Explain it in 2 minutes
> "Phase 8 delivers the Streamlit prototype. It collects raw booking fields and derives the engineered features with the same code used in training, including the dataset's quirky week-number convention verified on all 119,208 rows. Defaults are training modes and medians, so the first screen is an ordinary booking. Validation rejects zero guests and negative ADR and warns on unusual values, Non Refund, short lead times and future arrival years. The output is a risk score, never a probability, with plain-language SHAP factors that include category values and one grouped arrival-date factor, while a technical expander keeps all 24 per-feature values. The About panel shows 0.6348, 0.7522 and 0.8012 in that order. Eight built-in app tests pass; local launch works with no dataset needed. We did not deploy."
