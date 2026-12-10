# Phase 1 — Problem Definition & Data Understanding

**Notebook:** `notebooks/01_problem_and_data_understanding.ipynb`
**Figure:** `reports/figures/01_target_balance.png`
**Status:** complete

---

## 1. What this phase is for

Before touching a single cell of data, the project has to answer one question honestly:

> *What exactly are we predicting, for whom, from what information, and what could go wrong?*

Phase 1 is deliberately **not** allowed to clean, engineer features, or model. It is the phase where
we look at the raw data, describe it accurately, and — most importantly — identify the columns that
would secretly hand the model the answer. Everything later depends on the answers given here.

The department's checklist for this phase (all ticked) asks for:

- the real-world problem, the intended users, and why ML helps;
- objectives, expected output, measurable success criteria;
- dataset source, collection method, license, limitations;
- loading the data, shape, types, sample records, statistics, unique counts;
- the task type, the target, and which columns are meaningful inputs;
- the target balance;
- flagged IDs, personal identifiers and potential leakage;
- who benefits and how the app will be used.

---

## 2. What we actually did

**Step 1 — Wrote the business case.**
Hotel revenue is lost when bookings are cancelled late and rooms stay empty. If risk is known *at
booking time*, staff can ask for a deposit, send a reminder, offer flexible rebooking, or overbook
carefully — but only for the bookings that deserve it, because each action costs money or goodwill.
The intended users are reservations and revenue-management staff. The output is decision **support**:
the system never cancels or rejects a booking by itself.

**Step 2 — Stated why ML rather than a rule.**
Cancellation risk depends on interactions (lead time × deposit type × guest history × channel ×
season × special requests). Hand-written rules become unmaintainable and miss non-obvious
combinations. A model learns the combination from history and produces a *consistent* score — and
because consistency is not the same as being right, SHAP explanations become a deliverable.

**Step 3 — Defined the prediction moment.**
**Booking confirmation.** This one sentence fixes the entire column policy: anything that can change
after confirmation is not allowed. It is the single most important sentence in the project, because
every "why can't we use this column?" answer traces back to it.

**Step 4 — Loaded the raw file and described it.**
Shape **119,390 rows × 32 columns**. Reviewed data types, per-column statistics and unique-value
counts, and inspected random rows to see what a booking record actually looks like.

**Step 5 — Identified the task.**
**Supervised binary classification.** Target `is_canceled`: 1 = cancelled, 0 = not cancelled. Inputs
are the remaining booking attributes that are known at confirmation.

**Step 6 — Measured the class balance and saved the figure.**

| Class | Count | Share |
|---|---|---|
| Not cancelled (0) | 75,166 | 62.96% |
| Cancelled (1) | 44,224 | 37.04% |

Saved as `reports/figures/01_target_balance.png`. 37% is a **mild** imbalance: neither class is rare.
That matters later — it is the reason we do not reach for SMOTE or aggressive resampling, and the
reason a simple 0.5 threshold is a defensible starting point.

**Step 7 — Catalogued what is wrong with the data.**
This is the phase where we name the problems without fixing them yet:

| Issue | Evidence |
|---|---|
| Missing values | `company` 112,593 (94.31%), `agent` 16,340 (13.69%), `country` 488 (0.41%), `children` 4 (0.00%) |
| Exact duplicate rows | **31,994** (26.80% of the file) |
| Invalid bookings | **180** rows with `adults + children + babies == 0` |
| Invalid price | 1 negative `adr` (**−6.38**) |
| Extreme value | 1 `adr` of **5400**, while the next highest is 510 |
| Misleading labels | `meal` contains both `Undefined` (1,169) and `SC` (10,650), which mean the same thing |

**Step 8 — Flagged the leakage and identifier columns.**
The forbidden list is the real deliverable of this phase:

| Column | Verdict | Reason |
|---|---|---|
| `reservation_status` | **FORBIDDEN** | It *is* the outcome (Canceled / Check-Out / No-Show). |
| `reservation_status_date` | **FORBIDDEN** | Set when the status became known — post-outcome. |
| `assigned_room_type` | **FORBIDDEN** | Assigned at/near check-in, not at booking. |
| `booking_changes` | **FORBIDDEN** | Accumulates between booking and arrival. |
| `country` | **FORBIDDEN by default** | 177 levels, possibly recorded at check-in; to be investigated in Phase 3. |
| `agent`, `company` (raw IDs) | **FORBIDDEN as raw IDs** | 333 and 352 IDs, 13.69% / 94.31% missing; replaced by presence flags later. |
| `days_in_waiting_list` | **KEPT** | It counts days *before* confirmation, so it is known at the prediction moment. |

**Step 9 — Recorded provenance and license.**
Kaggle "Hotel Booking Demand", **CC BY 4.0**, cited as Antonio, Almeida & Nunes (2019), *Hotel booking
demand datasets*, Data in Brief 22, 41–49. Two Portuguese hotels (City Hotel, Resort Hotel), arrivals
July 2015 – August 2017. License and citation stored in `data/README.md` and the final report.

**Step 10 — Set success criteria.**
Primary metric **F1 for the cancelled class**; also report ROC-AUC and PR-AUC. The model must clearly
beat `DummyClassifier` and a plain `LogisticRegression`. Explanations must make business sense. The
app must validate inputs and never crash.

---

## 3. The numbers to remember

| Number | Meaning |
|---|---|
| 119,390 × 32 | Raw shape |
| 62.96% / 37.04% | Not cancelled / cancelled |
| 31,994 (26.80%) | Exact duplicate rows |
| 112,593 (94.31%) | Missing `company` values |
| 180 | Rows with zero guests |
| −6.38 and 5400 | The invalid / extreme `adr` values |
| 7 | Columns excluded or restricted for leakage/identifier reasons |

---

## 4. Decisions taken in this phase

No new decisions were logged in Phase 1 itself — the policy decisions had already been made during
project setup and are applied here. The relevant ones are **#1–#19**, in particular:

- **#3** stratified 80/20 split as the primary split.
- **#4** all preprocessing inside a pipeline, fitted on training data only.
- **#7** the model set: `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`,
  `XGBClassifier`.
- **#10–#14** the forbidden columns and the *reason* (prediction moment = booking confirmation).
- **#15** `days_in_waiting_list` kept as a feature (it is known at confirmation).
- **#16** `country` excluded by default, to be investigated in Phase 3.
- **#18** duplicates kept, with a sensitivity check later.

Looking up a decision number during the defence is normal and looks professional — it shows the
choice was recorded rather than improvised.

---

## 5. What we deliberately did **not** do

- Did not clean anything (that is Phase 2). Naming a defect is not the same as fixing it.
- Did not decide which features survive (that is Phase 4, and it must be decided by measured evidence,
  not by intuition).
- Did not train any model.
- Did not delete duplicates — we have no booking ID, so a duplicate may be a genuine group booking.
- Did not open the test set concept yet; at this stage there is only "the data".

---

## 6. The 45-second version

> "Phase 1 fixes the target and the rules. The dataset is 119,390 real bookings from two Portuguese
> hotels, 32 columns, and 37% of bookings were cancelled — a mild imbalance, not an extreme one. The
> task is supervised binary classification on `is_canceled`. The decisive decision is the prediction
> moment: booking confirmation. That immediately forbids `reservation_status` and
> `reservation_status_date`, because they are the outcome; `assigned_room_type`, because it is set at
> check-in; `booking_changes`, because it keeps growing after booking; and the raw ID columns. The
> phase also catalogued the data defects — 26.8% exact duplicates, 180 zero-guest rows, one negative
> ADR, one ADR of 5400, and `meal` using two labels for the same thing — without fixing any of them
> yet. Success will be measured by F1 on the cancelled class, with ROC-AUC and PR-AUC as support, and
> the model has to beat a dummy and a plain logistic regression."

---

## 7. If the professor asks…

**"Why is this classification and not regression?"**
The outcome is categorical: a booking is either cancelled or not. There is no continuous quantity to
predict. (Predicting *how much* revenue is at risk would be a separate regression on top of this.)

**"Why F1 and not accuracy?"**
Because 62.96% of bookings are not cancelled, a model that always says "not cancelled" would already
be ~63% accurate while being completely useless — and its F1 for the cancelled class would be 0.
Accuracy hides that. F1 combines precision and recall for the class we actually care about.

**"Why F1 rather than recall, if missed cancellations cost money?"**
Recall alone can be gamed: flag everything as risky and recall becomes 1.0 while staff drown in false
alarms. F1 is the honest compromise between catching cancellations and not wasting effort on bookings
that would have been fine. We still *report* precision and recall separately in Phase 6 so the
trade-off is visible, and the final threshold is a business choice, not a default.

**"Why also ROC-AUC and PR-AUC?"**
F1 is measured at one threshold. ROC-AUC and PR-AUC measure whether the model *ranks* risky bookings
above safe ones, independent of the cut-off. PR-AUC is the more informative of the two when one class
is less common, which is our case.

**"Is 37% imbalanced enough to need special handling?"**
It is mild. Neither class is rare, so the standard threshold works; this is why no resampling is used
at the start (Decision #33). Class weighting was treated as a *tunable choice* in Phase 5, and the
threshold was fixed in Phase 6 (Decision #42), because Phase 4 showed weighting changes the cut-off more
than the ranking.

**"Why can't you use `reservation_status`? It's such a strong column."**
Exactly because it is strong — it is the answer. A model using it would look near-perfect in the
notebook and be worthless in production, where the status is unknown at booking time. It is used only
once, as a *labelled diagnostic* in Phase 3, and that use is logged as Decision #26.

**"What about `country`? Surely nationality matters?"**
It was investigated in Phase 3 rather than assumed: 177 distinct values, dominated by Portugal
(40,684 rows), and cancellation rates do vary by country. But it is high-cardinality and there is a
real risk it is recorded at check-in. After looking at the evidence it stayed excluded (Decision #27).

**"What is the biggest risk in this project?"**
Three, honestly: (1) leakage, handled by the forbidden list and enforced in code; (2) duplicates —
26.8% of rows repeat, so cross-validation and test scores are optimistic, handled by a grouped
cross-validation check in Phase 5 and dual test reporting in Phase 6; (3) generalisation — two hotels
in one country over 2015–2017, and behaviour shifts over time, so a time-based robustness check is
kept for evaluation.

**"Where is the fairness/ethics discussion?"**
Stated from Phase 1: decision support only, no automatic cancellation or penalty; features and
explanations must be reviewed for bias; and the model must not be used to discriminate against guests.
The concrete review happens once we can see which features drive predictions (Phase 7).

---

## 8. What to show in the presentation

1. `reports/figures/01_target_balance.png` — one sentence: "37% cancelled, a mild imbalance, which is
   why we do not resample."
2. The forbidden-columns table from §2 step 8 — this is the slide that proves you understand leakage.
3. The final report §2 (dataset provenance and limitations), for the citation and license.
