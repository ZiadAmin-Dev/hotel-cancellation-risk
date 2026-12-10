# Project Overview — Hotel Cancellation Risk Manager

> **What this folder is for.** Study and presentation material. Every phase gets one file
> (`phase_01.md` … `phase_08.md`) that explains *what the phase asked for*, *what we actually did*,
> *the numbers behind it*, *why we chose that option*, and *the questions a professor is likely to ask*.
>
> **This folder is a study aid, not the source of truth.** If anything here ever disagrees with the
> real docs, the real docs win: `docs/04_progress.md` (status), `docs/03_decisions_log.md`
> (decisions), `docs/01_requirements.md` (grading checklist), `docs/05_final_report.md`
> (formal report text). See also `docs/06_phase_guide.md` for the short navigation map.

---

## 1. The project in one page

**The business problem.**
A hotel earns money by selling rooms. When a booking is cancelled — especially late — the room often
stays empty and the revenue is gone. Hotels try to protect themselves by asking for a deposit, sending
reminders, offering flexible rebooking, or deliberately overbooking a little.

The problem is that these actions cost money and annoy guests if used on everyone. They only pay off
if they are aimed at the bookings that are actually likely to cancel. So the hotel needs a way to
estimate, **at the moment a booking is made**, how likely that booking is to be cancelled.

**Who uses it.**
Reservations and revenue-management staff. They see a booking, get a risk figure, and decide what to
do with it. The model never cancels or rejects anything on its own — it is **decision support**.

**What we build.**
A supervised binary classification model:

- **Input (X):** information known at booking confirmation.
- **Output (y):** `is_canceled` — 1 = the booking was cancelled, 0 = it was not.
- **Deliverable:** a trained pipeline, a risk score between 0 and 1, a plain-language explanation of
  *why* that booking got that score (SHAP), and a small Streamlit app where staff can enter a booking.

**Why machine learning instead of a rule?**
Cancellation risk depends on many factors that interact: how far in advance the booking was made, the
deposit type, whether the guest has cancelled before, the sales channel, the season, the number of
special requests. A single rule ("cancel risk is high if lead time > 90 days") quickly becomes a pile
of exceptions that nobody can maintain. A model learns the combination from historical bookings and
applies it consistently. The cost is that we must then be able to *explain* it — which is why SHAP is
part of the deliverable, not an afterthought.

**The one constraint that shapes everything.**
The prediction moment is **booking confirmation**. Only information available at that instant may be
used. This single rule is why several columns in the dataset are forbidden (see §4), and it is the
most common thing a professor will test you on.

---

## 2. The dataset

| Item | Value |
|---|---|
| Name | Hotel Booking Demand (Kaggle, `jessemostipak/hotel-booking-demand`) |
| Raw file | `data/raw/hotel_bookings.csv` — **never modified** |
| Raw shape | 119,390 rows × 32 columns |
| Content | Booking records from **two Portuguese hotels** (City Hotel, Resort Hotel) |
| Period | Arrivals from **July 2015 to August 2017** |
| License | **CC BY 4.0** (confirmed on the Kaggle page) |
| Citation | Antonio, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22, 41–49 |
| Target | `is_canceled` — 0 or 1 |
| Class balance (raw) | 75,166 not canceled (62.96%) / 44,224 canceled (37.04%) |

**Why this dataset suits the task.** It is real operational data, it has a clean binary outcome, and
it contains the awkwardness of real data: missing values, duplicates, invalid entries, extreme
outliers, and columns that would leak the answer. That last point matters — the dataset is a good
test of whether we can be disciplined about leakage.

**Limitations we state openly.**

- Only two hotels in one country, over a 2015–2017 window. Patterns may not transfer.
- **No booking ID**, so we cannot tell a genuine repeat booking from a duplicated record.
- 26.8% of the raw rows are exact duplicates of another row.
- Some columns (e.g. `country`, `agent`, `company`) are quasi-identifiers or high-cardinality IDs.
- Behaviour shifts over time (cancellation rate differs by year and month), so a time-based check
  is kept for the evaluation phase.

---

## 3. The eight phases

The course runs the project as eight phases. Each phase answers one question and produces evidence
that the next phase depends on. This is the whole map:

| # | Phase | The question it answers | Main output | Status |
|---|---|---|---|---|
| 1 | Problem Definition & Data Understanding | What are we predicting, for whom, from what, and what could go wrong? | Problem statement, dataset facts, target balance, leakage list | **Done** |
| 2 | Data Cleaning | What is broken in the data, and what is the justified fix? | `hotel_bookings_clean.csv` (119,208 × 32), cleaning log | **Done** |
| 3 | Exploratory Data Analysis | What actually drives cancellation, and what data quirks must shape the design? | 13 figures, 4 evidence-based insights | **Done** |
| 4 | Preprocessing & Feature Engineering | How do we turn clean rows into a leakage-safe model input? | Pipeline code, train/test split, final 24-feature set (V7) | **Done** |
| 5 | Build & Train Models | Which algorithm, tuned how, wins on fair evidence? | Baseline vs tuned table for 4 models, selected candidate | **In progress** |
| 6 | Evaluation, Error Analysis & Reliability | How good is it really, where does it fail, can we trust the score? | Test metrics, confusion matrix, error analysis, calibration | Pending |
| 7 | Explainable AI (XAI) | Why does the model say what it says? | SHAP global + local explanations | Pending |
| 8 | Application & Deployment | Can a staff member actually use it? | Saved model + metadata, Streamlit app | Pending |

**How the phases chain together.** Phase 1 decides *which columns are allowed*. Phase 2 fixes
*values*. Phase 3 tells us *which signals matter and which are traps*. Phase 4 turns that into a
*reproducible transformation plus a locked feature list*. Phase 5 searches *model space* on the
training rows only. Phase 6 measures *once* on the test rows. Phase 7 explains the winner. Phase 8
ships it. Every phase consumes the previous phase's artifact and adds no silent changes to it.

---

## 4. The golden rules (and why each exists)

These are enforced by the project's `AGENTS.md` and the decisions log. Learn them as *reasons*, not
as rules — the professor will ask "why".

**1. Use only booking-time information.**
Because a model that uses post-booking information cannot be used at booking time. The fraud is
called **leakage**: the model appears brilliant because it peeked at the answer.

| Forbidden column | Why |
|---|---|
| `reservation_status` | It **is** the outcome (Canceled / Check-Out / No-Show). Pure leakage. |
| `reservation_status_date` | The date the status was set — known only after the fact. |
| `assigned_room_type` | Room assignment happens at/near check-in, not at booking. |
| `booking_changes` | Counts amendments made **between** booking and arrival — it keeps growing. |
| `country` | High cardinality (177 levels) + possibly recorded at check-in. Investigated in Phase 3, stayed excluded. |
| raw `agent`, raw `company` | ID columns, sparse and high-cardinality; replaced by `has_agent` / `has_company`. |

**2. Never modify `data/raw/`.** The raw file is the evidence. Cleaning writes to
`data/processed/`, so any result can be traced back to the original.

**3. Learned transforms are fitted on training data only.**
An imputer's median, an encoder's category list, a scaler's mean — each is a *learned* number. If we
learn it from the whole dataset, information from the test rows sneaks into training. This is why all
of it lives inside a scikit-learn `Pipeline` / `ColumnTransformer`: the pipeline learns per fold.

**4. The test set is used once, at the end.**
If we tune against the test set, our reported score is optimistic and meaningless. That is why model
selection in Phase 5 uses cross-validation on the training rows only, and Phase 6 touches the test
rows exactly once.

**5. Fair comparison = same data, same folds, same pipeline.**
When two models differ, we want the *only* difference to be the model. So every model sees the same
24 features, the same 5 cross-validation folds, and the same preprocessing object.

**6. One fixed random seed.**
`RANDOM_STATE = 42` everywhere, so every split, every fold, every search is reproducible. Rerunning
the notebook reproduces the numbers.

**7. Never claim a finding you did not compute.**
Every number in the docs and in this folder comes from a displayed output, a saved figure, or a
printed table. No "the model probably learned…".

**8. Do not call a score a probability unless calibration is checked.**
A model outputs a number between 0 and 1, but that number is only a *probability* if a calibration
check supports it (Phase 6). Until then it is a **risk score**.

**9. Humans choose between alternatives.**
Whenever there is a real choice (drop or keep duplicates, impute or drop, which features, which
model), the options and a recommendation are presented and the team decides. The decision is then
logged with its reason and the alternatives that were rejected.

---

## 5. Numbers you should know cold

| Number | What it is |
|---|---|
| **119,390 × 32** | Raw dataset shape |
| **119,208 × 32** | Cleaned dataset shape (182 rows removed) |
| **37.04% / 37.08%** | Share of cancelled bookings, raw / cleaned — the "base rate" |
| **95,366 / 23,842** | Training / test rows (stratified 80/20, seed 42) |
| **37.08%** | Cancellation rate in **both** train and test — stratification worked |
| **24** | Final number of features (V7) |
| **65** | Model columns after one-hot encoding |
| **31,997** | Exact duplicate rows remaining in the cleaned data (kept, by decision) |
| **8,505 / 23,842 = 35.67%** | Test rows that have an exact copy in train — why Phase 6 reports two numbers |
| **0.8021 / 0.9264 / 0.9063** | Random Forest baseline CV: F1 / ROC-AUC / PR-AUC (Phase 4/5) |
| **0.6990 / 0.8513 / 0.8287** | Logistic Regression baseline CV: F1 / ROC-AUC / PR-AUC |
| **~10 percentage points** | How much better Random Forest is than Logistic Regression on F1 |

(Phase 5 and later numbers are added to `phase_05.md` and onward when those phases finish.)

---

## 6. Words you must be able to define

| Term | Meaning (in our project) |
|---|---|
| **Supervised classification** | Learning from labelled examples: rows where we know the answer (`is_canceled`). |
| **Binary** | Two classes only: cancelled (1) and not cancelled (0). |
| **Feature (X)** | An input column the model may use. |
| **Target (y)** | The column being predicted. |
| **Class balance / imbalance** | The split between classes. Ours is 62.9% / 37.1% — mildly imbalanced. |
| **Leakage** | Using information that would not be available at prediction time, or that encodes the answer. |
| **Train / test split** | Rows used to fit vs rows held back to measure. Ours: 80% / 20%. |
| **Stratified split** | The split keeps the same class ratio in both parts. |
| **Cross-validation (CV)** | Split the training rows into k parts; fit on k−1, validate on the last; repeat k times; average. Ours: k = 5. |
| **Fold** | One of those k parts. |
| **Precision** | Of the bookings we flagged as risky, how many really cancelled: TP / (TP + FP). |
| **Recall** | Of the bookings that really cancelled, how many we flagged: TP / (TP + FN). |
| **F1** | Harmonic mean of precision and recall — our **primary** metric. |
| **ROC-AUC** | Ranking quality across all thresholds: 0.5 = random, 1.0 = perfect. |
| **PR-AUC** | Precision/recall area; more informative than ROC-AUC when one class is less common. |
| **Baseline** | A deliberately simple reference (here: `DummyClassifier` and untuned models). |
| **Hyperparameter** | A model setting chosen *before* fitting (e.g. tree depth, regularisation strength). |
| **Tuning** | Searching for good hyperparameters, on training data only. |
| **Overfitting** | Fitting the training data so closely that new data does worse. |
| **Pipeline** | One object that chains preprocessing + model, so they can never be applied inconsistently. |
| **One-hot encoding** | Turning a category into 0/1 columns, one per level. |
| **Imputation** | Filling a missing value (median for numbers, most frequent for categories). |
| **Scaling** | Putting numeric features on a comparable range; only the linear model needs it. |
| **Calibration** | Whether a score of 0.7 really corresponds to a 70% cancellation rate. Phase 6. |
| **Threshold** | The score cut-off above which a booking is labelled "at risk". |
| **SHAP** | A method that attributes one prediction to its input features. Phase 7. |

---

## 7. The 45-second version (say this first in the presentation)

> "Hotels lose money when bookings are cancelled late, and they can only defend themselves if they
> know the risk early. We built a model that estimates, at the moment of booking, whether a booking
> will be cancelled — using only information that exists at that moment. The dataset is 119,390 real
> bookings from two Portuguese hotels, 37% of which were cancelled. We cleaned it down to 119,208
> rows, explored what actually drives cancellation, and locked a 24-feature set that is free of
> leakage. Then we compared four models on identical cross-validation folds — a dummy reference, a
> logistic regression, a random forest and XGBoost — with default settings first and tuned settings
> after. The model selection is based on F1 for the cancelled class, with ROC-AUC and PR-AUC as
> support. Finally the chosen model is evaluated once on held-out data, explained with SHAP, and
> served in a small Streamlit app for reservations staff."

---

## 8. Where everything lives

| Path | What it contains |
|---|---|
| `data/raw/hotel_bookings.csv` | Original data — read-only |
| `data/processed/hotel_bookings_clean.csv` | Cleaned data (generated, git-ignored) |
| `data/processed/split_indices.csv` | The exact train/test row indices, so every phase reuses the same split |
| `notebooks/01…08_*.ipynb` | One notebook per phase, each runnable top to bottom |
| `src/config.py` | Paths, `RANDOM_STATE`, target name, forbidden columns |
| `src/features.py` | Feature lists, engineered features, the V0–V8 variants, split helper |
| `src/pipeline.py` | The preprocessing `ColumnTransformer` and pipeline builders |
| `src/modeling.py` | Phase 5: model factories, CV evaluation, search spaces, duplicate groups |
| `reports/figures/` | Saved figures (`01_`, `03_`, `04_`, …) |
| `reports/05_model_comparison.csv` | Phase 5 results table |
| `docs/` | Brief, requirements, data dictionary, decisions log, progress, report, this folder |

---

## 9. Status at a glance

- **Phases 1–4: complete**, with notebooks executed, figures saved, decisions logged.
- **Phase 5: in progress** — see `phase_05.md` (written when the run finishes).
- **Phases 6–8: not started.** Their study files will be added the same way.

---

## 10. How to study with this folder

1. Read this overview once, slowly. If a term in §6 is unclear, stop there.
2. Read `phase_01.md`, then open `notebooks/01_problem_and_data_understanding.ipynb` and scroll it.
3. For each following phase, read the file, then the notebook, then say the phase's
   "45-second version" out loud without looking.
4. Practise the **"If the professor asks…"** section at the end of each file. Those are the questions
   that actually get asked: *why this metric, why this feature, why not that column, how do you know
   it is not leakage, what would you do differently.*
5. Keep the decision table (`docs/03_decisions_log.md`) open during the defence. Almost every
   "why did you…" question has a numbered answer (#20, #34, #36, …).
