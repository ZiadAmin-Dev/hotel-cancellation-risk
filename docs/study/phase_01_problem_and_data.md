# Phase 01 — Problem Definition and Data Understanding

## 1. In one sentence (with an everyday analogy)
Phase 01 answers: "What exactly are we predicting, for whom, from what information, and what could go wrong?" — like a backend engineer writing the API contract before writing the implementation.

## 2. Why this phase exists
If we never define the **prediction moment** and the target column, any model can look brilliant in a notebook and fail in production. If we do not describe the data accurately, we discover its defects after we have already built on top of them.

## 3. Concepts you must understand first
- **target** and **feature**: see `02_glossary.md`.
- **supervised binary classification**: learn from rows whose answer is known, then classify a new row.
- **leakage**: information not available at decision time. `reservation_status` *is* the answer.
- **prediction moment**: we chose **booking confirmation**. Anything that can change after that is forbidden.
- **mild imbalance**: 37.04% cancelled, not a rare class.

## 4. What we actually did, step by step
1. Wrote the business case: staff need risk **at booking time** to act; the app is decision support, not an automatic decision.
2. Loaded the raw file: **119,390 rows × 32 columns**.
3. Defined target `is_canceled` and chose **F1 for the cancelled class** as the primary metric, with ROC-AUC and PR-AUC as support.
4. Measured the balance: 75,166 not cancelled (**62.96%**) and 44,224 cancelled (**37.04%**); saved `reports/figures/01_target_balance.png`.
5. Catalogued defects without fixing them: `company` missing 112,593 (**94.31%**), `agent` 16,340 (**13.69%**), `country` 488, `children` 4, **31,994** duplicate rows (**26.80%**), 180 zero-guest rows, negative `adr` −6.38, `adr` = 5400, and `meal` with `Undefined` (1,169) and `SC` (10,650) meaning the same thing.
6. Listed forbidden columns: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country` (by default), and raw IDs `agent`/`company`. `days_in_waiting_list` was allowed because it is counted before confirmation.
7. Recorded provenance: Kaggle, CC BY 4.0, Antonio et al. 2019, two Portuguese hotels, July 2015 – August 2017.

## 5. Decisions made in this phase (with decision-log numbers)
- **#3** stratified 80/20 split as the primary split, so class ratios are preserved.
- **#4** all preprocessing inside a pipeline fitted on training rows only, to prevent leakage.
- **#7** four models to compare: DummyClassifier, LogisticRegression, RandomForest, XGBoost.
- **#10–#14** forbidden columns and their reason: the prediction moment is booking confirmation.
- **#15** `days_in_waiting_list` kept (known before confirmation).
- **#16** `country` excluded by default pending the Phase 3 investigation.
- **#18** duplicates kept, with a later sensitivity check.
Rejected alternatives: using `reservation_status` as a feature (it looks strong because it is the answer), and deleting duplicates (there is no booking ID).

## 6. Traps and "what the examiner could ask here"
**"Why classification and not regression?"** The outcome is a category, not a continuous number. Predicting revenue at risk would be a separate task.
**"Why F1 and not accuracy?"** Always predicting "not cancelled" gives 62.96% accuracy but F1 = 0 for the cancelled class.
**"Why F1 and not just recall?"** Recall can be gamed by flagging everything; the business needs a balance. We still report precision and recall separately in Phase 6.
**"Why is `reservation_status` forbidden?"** It is the answer. It appears once in Phase 3 as a labelled diagnostic, logged as Decision #26, never as a feature.
**"Is 37% enough for SMOTE?"** No — it is mild. Class weighting was treated as a tunable choice in Phase 5 (Decision #33).

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `docs/00_project_brief.md` | Problem, users, success criteria | Administrative detail | 4 min |
| `notebooks/01_problem_and_data_understanding.ipynb` | Read markdown sections A–D first, then value counts and missingness outputs | Individual pandas lines | 8 min |
| `reports/figures/01_target_balance.png` | The 62.96% / 37.04% bars | — | 1 min |
| `docs/02_data_dictionary.md` | Column statuses and FORBIDDEN marks | Long per-column descriptions | 4 min |
| `docs/03_decisions_log.md` rows 1–19 | Reasons, not just decisions | — | 3 min |

Read markdown cells first and code second. Do not try to understand every pandas line — only the what and the why.

## 8. Hands-on (verified, under 10 minutes)
**Prerequisite:** `data/raw/hotel_bookings.csv` downloaded as described in `data/README.md`.
```powershell
.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('data/raw/hotel_bookings.csv'); print(d.shape); print(d.is_canceled.value_counts().sort_index().to_dict()); print((d.is_canceled.value_counts(normalize=True).sort_index()*100).round(2).to_dict())"
```
Expected result: `(119390, 32)`, `{0: 75166, 1: 44224}`, `{0: 62.96, 1: 37.04}`. This only reads data; no tracked file changes.

## 9. Self-test
1. What is the prediction moment, and why does it matter?
2. What is the difference between `is_canceled` and `reservation_status`?
3. What percentage of raw bookings were cancelled?
4. Name two forbidden columns and explain why each is banned.
5. Why is `days_in_waiting_list` allowed?
6. Why did we not use SMOTE?
7. Which data defect has the largest share of rows?

## Answers
1. Booking confirmation; anything known later is unavailable at decision time.
2. `is_canceled` is the target; `reservation_status` is a recorded outcome and is forbidden.
3. 37.04% (44,224 of 119,390).
4. `reservation_status` (the answer), `reservation_status_date` (post-outcome), `assigned_room_type` (check-in), `booking_changes` (changes after booking), `country` (default), raw IDs.
5. It counts days *before* confirmation.
6. 37% is not rare; weighting was compared during tuning instead.
7. Duplicates: 31,994 rows (26.80%).

## 10. Explain it in 2 minutes
> "Phase 01 set the contract. We predict `is_canceled` at booking confirmation from 119,390 bookings at two Portuguese hotels, and 37% were cancelled — a mild imbalance. This is supervised binary classification and our main metric is F1 for the cancelled class. The most important decision is the prediction moment: it forbids `reservation_status` and `reservation_status_date` because they are the outcome, `assigned_room_type` because it is set at check-in, `booking_changes` because it keeps changing, and the raw IDs. `days_in_waiting_list` is allowed because it happens before confirmation. We also catalogued defects — 26.8% duplicates, 180 zero-guest rows, one negative ADR and one ADR of 5400 — without fixing anything yet. Cleaning comes in Phase 02."
