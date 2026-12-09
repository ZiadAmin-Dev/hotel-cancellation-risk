# Project Setup Prompt — Hotel Cancellation Risk Manager

> **Status: historical setup prompt (used for initial project setup).**  
> This file is kept for context only. It is **not** the current source of truth.
> For current status and next steps, read: `AGENTS.md`, `docs/04_progress.md`, `docs/00_project_brief.md`, `docs/01_requirements.md`, `docs/03_decisions_log.md`, `docs/02_data_dictionary.md`.
> Some details below (e.g., "notebooks not created yet", old config snippet, DECIDE columns) are historical and were resolved in later phases.

> Paste this whole file into OpenCode as your first message, inside an empty project folder.
> Your job in THIS session is **setup only**: create the folder structure and write the documentation files described below. Do **not** start any analysis, cleaning or modeling yet.

---

## 1. Who we are and how we work

- We are a small university team doing a final Machine Learning course project. Our knowledge is intermediate. **Understanding matters more than speed**: every one of us must be able to explain every decision in the project discussion (viva).
- You (the AI agent) write most of the code, but humans make the decisions. You propose, explain the reason, and wait for approval on anything important.
- We work **one phase at a time** (spec-driven). Each phase has its own notebook, its own checklist, and ends with updated docs so the next session (or the next agent) can continue without being re-briefed.
- Keep things simple and readable. No over-engineering, no extra frameworks, no classes where a function is enough.

---

## 2. The project

**Name:** Hotel Cancellation Risk Manager
**Task type:** Supervised binary classification (tabular data)

**Real-world problem:** Hotels lose revenue when bookings are cancelled, especially late cancellations that leave rooms empty. If a hotel knows which bookings are at high risk of cancellation *at the time of booking*, it can act early: ask for a deposit, send a reminder, offer a flexible rebooking, or carefully overbook.

**Intended users:** Hotel reservations and revenue-management staff.

**What the model does:** Given the details known when a booking is made, it outputs a cancellation risk score (0–1) and explains which factors pushed the score up or down.

**What the app is NOT:** It is a decision-support prototype. It does not automatically cancel, reject or penalize any guest. Staff make the final decision.

**Target:** `is_canceled` (1 = booking was cancelled, 0 = not cancelled).

**Success criteria (initial, may be refined in Phase 1 and logged):**
- The best model clearly beats a trivial baseline (DummyClassifier) and a simple Logistic Regression.
- Primary metric: **F1 score for the cancelled class**, with **ROC-AUC** and **PR-AUC** reported alongside it. Recall matters because a missed cancellation costs revenue.
- Explanations (SHAP) make business sense, for example longer lead time leads to higher risk.
- A working Streamlit app that validates input and shows score + explanation.

---

## 3. The dataset

- **Name:** Hotel Booking Demand
- **Source:** Kaggle — https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand (originally from Antonio, Almeida & Nunes, "Hotel booking demand datasets", *Data in Brief*, 2019)
- **File:** `hotel_bookings.csv`. A team member downloads it manually and places it in `data/raw/`. You cannot download from Kaggle; if the file is missing, say so and stop.
- **Size (expected):** about 119,390 rows × 32 columns. Two hotels (City Hotel, Resort Hotel) in Portugal, arrivals from July 2015 to August 2017.
- Verify all of these facts against the actual file in Phase 1. Do not trust this prompt over the data.

**Columns:** hotel, is_canceled, lead_time, arrival_date_year, arrival_date_month, arrival_date_week_number, arrival_date_day_of_month, stays_in_weekend_nights, stays_in_week_nights, adults, children, babies, meal, country, market_segment, distribution_channel, is_repeated_guest, previous_cancellations, previous_bookings_not_canceled, reserved_room_type, assigned_room_type, booking_changes, deposit_type, agent, company, days_in_waiting_list, customer_type, adr, required_car_parking_spaces, total_of_special_requests, reservation_status, reservation_status_date.

### 3.1 Leakage: the most important risk in this project

The model must only use information available **at booking time**.

| Column | Status | Reason |
|---|---|---|
| `reservation_status` | **FORBIDDEN** | Literally contains the outcome (Canceled / Check-Out / No-Show). |
| `reservation_status_date` | **FORBIDDEN** | Date of the final status. It is set after the outcome is known. |
| `assigned_room_type` | **FORBIDDEN (default)** | Assigned at check-in. Cancelled bookings never really get one. |
| `booking_changes` | **DECIDE in Phase 1** | Can change between booking and arrival. Discuss with the team, then log the decision. |
| `days_in_waiting_list` | **DECIDE in Phase 1** | Same concern as above. |
| `country` | **DECIDE in Phase 1** | Known data-quality concern: country may be recorded/corrected at check-in, and it is high-cardinality. Investigate before using. |
| `agent`, `company` | **DECIDE in Phase 1/2** | ID columns with many values and many missing values (`company` is mostly missing). Treat as categorical IDs, group or drop them. Never use them as numbers. |

### 3.2 Known data-quality issues to check (Phase 2)

- Missing values: `children` (a few), `country` (some), `agent` (many), `company` (most rows).
- Rows with zero guests (adults + children + babies = 0): invalid bookings.
- `adr` (average daily rate): at least one negative value and at least one extreme outlier.
- `meal` has both `Undefined` and `SC`, which mean the same thing (no meal package).
- Many exact duplicate rows. There is **no booking ID**, so duplicates might be real separate bookings or might be data errors. Investigate, decide and justify. Do not just drop them silently.
- Class balance: roughly 37% cancelled. This is not severe, so resampling is probably unnecessary. Confirm in Phase 1.
- Time shift: cancellation behaviour may differ across years. Check it in EDA and again in evaluation.

---

## 4. Course requirements (the grading checklist)

The official requirements file has 8 phases. Every item below must be visibly covered in the notebooks and the final report. Copy this list into `docs/01_requirements.md` as a checklist with `[ ]` boxes.

### Phase 01 — Problem Definition & Data Understanding
- State the real-world problem, intended users and why ML is useful.
- Define objectives, expected output and measurable success criteria.
- Describe dataset source, collection method, license and limitations.
- Load the data, inspect random records, report shape and data types.
- Review column names, statistics and unique-value counts.
- Identify the task type; define the target and meaningful input features.
- Inspect target balance and class frequencies.
- Flag IDs, personal identifiers and potential target leakage.
- Explain who benefits and how the application will be used.

### Phase 02 — Data Cleaning
- Find missing values; justify imputation, retention or removal.
- Detect duplicates; drop only genuinely duplicated records.
- Correct invalid values, inconsistent types or misleading labels.
- Detect outliers with IQR, Z-scores or visualizations.
- Justify keeping, capping, transforming or removing outliers.
- Show before/after data-quality evidence and cleaning choices.

### Phase 03 — Exploratory Data Analysis (EDA)
- **A. Univariate:** histograms/density plots for numeric features, boxplots, count plots for key categoricals. Optional: skewness, kurtosis, transformations.
- **B. Bivariate:** correlation heatmap (where meaningful), scatter plots, feature vs target plots, GroupBy summaries.
- **C. Multivariate & quality:** multicollinearity (VIF) if relevant, unusual patterns and invalid combinations, rare categories. Optional: pairplot, PCA.
- **D. Insights:** at least 3 evidence-based findings. Explain what each important figure shows, and relate findings to feature design and risks.

### Phase 04 — Data Preprocessing
- Define X and y.
- Create an appropriate train/test split (stratified; consider time-awareness, see section 6).
- Fit imputation, encoding, scaling and other learned transforms **on training data only** (use a scikit-learn Pipeline + ColumnTransformer).
- Create useful new features if justified (e.g., total_nights, total_guests, has_children, arrival weekday/season, is_room_upgrade_requested...). Only booking-time info is allowed.
- Record which features were created, modified or removed, and why.
- Compare validation results with and without new features where feasible.
- Address class imbalance only if needed, without leaking into validation data.

### Phase 05 — Build & Train Models
- Research and justify **three meaningfully different algorithms**. Planned: Logistic Regression, Random Forest, XGBoost (plus DummyClassifier as a trivial reference).
- Use the same features and pipeline structure for a fair comparison.
- Train default baselines first, before any tuning.
- Record validation scores, runtime and model complexity.
- Use cross-validation (StratifiedKFold) on the training set.
- Tune a sensible, documented set of hyperparameters (RandomizedSearchCV is fine) on training data only.
- Compare default vs tuned models and justify the selected candidate.

### Phase 06 — Model Evaluation, Error Analysis & Reliability
- Classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix (add PR-AUC).
- Error analysis: study misclassified bookings (false positives vs false negatives) and the segments where the model is weak.
- Reliability: check whether scores behave like probabilities (calibration curve). Do not call raw scores "probabilities" unless calibration justifies it.
- Select the model using validation evidence; use the untouched test set **once**, at the end.

### Phase 07 — Explainable AI (XAI)
- Use SHAP (TreeExplainer for tree models).
- Global behaviour: the features that influence predictions overall (summary/bar plots).
- Local behaviour: why individual bookings got their scores (waterfall plots for 2–3 examples, including one error).
- Plain-language explanation of the key factors; compare with domain knowledge; note bias and limitations.

### Phase 08 — Application & Deployment (Streamlit)
- Save and reload the complete fitted pipeline (preprocessing + model) with joblib, plus a metadata JSON (features, version, metrics, threshold).
- Build a Streamlit interface that matches the use case: a booking form for reservations staff.
- Validate required fields, types, ranges, missing entries and unknown categories. Show friendly errors, never crash.
- Use exactly the same feature schema as the trained pipeline.
- Show a clear risk score/label and its SHAP explanation for that booking.
- Label the output "risk score" unless calibration is justified.
- Deploy online (Streamlit Community Cloud) or give reproducible local launch instructions.

### Final submission
- Organized source code, dataset provenance, and an environment/dependency file.
- Written workflow: objectives, EDA findings, cleaning and feature choices.
- Baseline/tuned comparison, error analysis, reliability and XAI findings.
- Saved model, working app, deployment link or launch guide, and a short demo.

---

## 5. Folder structure to create

```
hotel-cancellation-risk/
├── AGENTS.md                      # Rules for any AI agent (read first, every session)
├── README.md                      # Human-facing overview + how to run
├── requirements.txt               # Python dependencies
├── .gitignore
│
├── docs/                          # Project memory: the single source of truth
│   ├── 00_project_brief.md        # Problem, users, objectives, success criteria
│   ├── 01_requirements.md         # Course requirements as a checklist per phase
│   ├── 02_data_dictionary.md      # Every column: meaning, type, booking-time?, status
│   ├── 03_decisions_log.md        # Every decision + reason + alternatives + date
│   ├── 04_progress.md             # Current phase, done, next steps, open questions
│   └── 05_final_report.md         # Report skeleton, filled phase by phase
│
├── data/
│   ├── README.md                  # Provenance, license, download steps
│   ├── raw/                       # hotel_bookings.csv (NEVER modified)
│   └── processed/                 # Cleaned data output from Phase 2
│
├── notebooks/                     # One notebook per phase, run in order
│   ├── 01_problem_and_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_preprocessing_and_features.ipynb
│   ├── 05_modeling.ipynb
│   ├── 06_evaluation.ipynb
│   └── 07_explainability.ipynb
│
├── src/                           # Reusable code shared by notebooks and the app
│   ├── __init__.py
│   ├── config.py                  # Paths, target, forbidden columns, RANDOM_STATE=42
│   ├── cleaning.py                # Cleaning functions (Phase 2)
│   ├── features.py                # Feature-engineering functions (Phase 4)
│   ├── pipeline.py                # Build preprocessing + model pipelines (Phase 4–5)
│   └── validation.py              # Input schema + checks used by the app (Phase 8)
│
├── models/                        # Saved pipeline (.joblib) + metadata.json
├── reports/
│   └── figures/                   # Saved plots used in the final report
│
└── app/
    └── streamlit_app.py           # The Streamlit application (Phase 8)
```

In this setup session, create:
- All folders. Add an empty `.gitkeep` in `data/raw/`, `data/processed/`, `models/` and `reports/figures/`.
- All docs files, with real content as specified in section 7.
- `src/config.py` with real content (section 7). Other `src/*.py` files get only a module docstring and a `# TODO (Phase N)` comment.
- `app/streamlit_app.py` with only a docstring and a TODO.
- Notebooks: **do not create them yet**. Each one is created at the start of its own phase.

---

## 6. Technical decisions already made (defaults)

These are defaults. Changing any of them requires team approval and an entry in `docs/03_decisions_log.md`.

- Python 3.11, pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, statsmodels (for VIF), joblib, streamlit, jupyter.
- `RANDOM_STATE = 42` everywhere.
- Split: stratified 80/20 train/test on `is_canceled`. As an extra reliability check in Phase 6, also evaluate a time-based split (train on earlier arrivals, test on the latest months) and report any performance drop. This covers the "time shift" risk.
- All preprocessing lives inside a scikit-learn `Pipeline`/`ColumnTransformer`, so the exact same object is saved and used by the app.
- Categorical encoding: OneHotEncoder(handle_unknown="ignore"). Group rare categories where needed.
- Scaling only where the model needs it (Logistic Regression).
- Models: DummyClassifier (reference), LogisticRegression, RandomForestClassifier, XGBClassifier.
- Model selection on cross-validated training scores. The test set is touched once.
- Plots saved to `reports/figures/` with clear file names, e.g. `03_lead_time_vs_cancel.png`.

---

## 7. Content of each file to write now

### 7.1 `AGENTS.md` (write exactly this, adjusting only formatting)

```markdown
# AGENTS.md — Rules for AI agents on this project

## Read first, every session
1. `docs/04_progress.md` — where we are and what is next.
2. `docs/00_project_brief.md` — what we are building and why.
3. `docs/01_requirements.md` — the grading checklist for the current phase.
4. `docs/03_decisions_log.md` — decisions already made (do not re-decide them silently).
5. `docs/02_data_dictionary.md` — column meanings and which columns are forbidden.

## Project in one paragraph
Binary classification on the Kaggle "Hotel Booking Demand" dataset: predict `is_canceled`
using only information known at booking time, explain predictions with SHAP, and serve the
model in a Streamlit app for hotel reservations staff. University team project; the team
must understand every step.

## How we work
- One phase at a time. Do not jump ahead to later phases.
- Plan before code: for any non-trivial step, first propose a short plan with reasons and wait
  for approval. Then implement.
- Humans decide. For any choice with alternatives (dropping data, imputation method, feature
  removal, model choice, threshold), present the options, recommend one with a reason, then wait.
- Explain as you go: every notebook section starts with a markdown cell saying what we do and
  why, and ends with a markdown cell interpreting the result in plain language.
- Keep code simple and readable. Prefer functions in `src/` over long notebook cells when code
  is reused (cleaning, features, pipeline, validation). No unnecessary abstractions.

## Hard rules (never break)
- Never modify files in `data/raw/`. Write outputs to `data/processed/`.
- Never use forbidden columns as features: `reservation_status`, `reservation_status_date`,
  `assigned_room_type`, plus any column marked FORBIDDEN in `docs/02_data_dictionary.md`.
  Only booking-time information is allowed.
- Fit every learned transform (imputer, encoder, scaler, feature selector, resampler) on
  training data only, inside a scikit-learn Pipeline.
- The test set is used once, at the end of Phase 6. Model selection and tuning use cross-validation
  on the training set.
- Use `RANDOM_STATE` from `src/config.py` everywhere.
- Never invent findings. Every insight must come from an output you actually computed and
  displayed (a number, a table or a saved figure). If you cannot see a plot, describe the
  numbers behind it instead of guessing what it looks like.
- Do not call model scores "probabilities" unless calibration has been checked and justified.
- Do not install new libraries without asking. If one is approved, add it to `requirements.txt`.

## End of every session (mandatory)
1. Update `docs/04_progress.md`: what was done, what is next, open questions.
2. Add any new decisions to `docs/03_decisions_log.md`.
3. Tick completed items in `docs/01_requirements.md`.
4. Add the phase's findings to the matching section of `docs/05_final_report.md`.
5. Suggest a git commit message for the work done.

## Conventions
- Notebooks: `notebooks/NN_name.ipynb`, run top to bottom without errors.
- Figures: `reports/figures/NN_description.png`.
- Model artifacts: `models/hotel_cancel_pipeline.joblib` + `models/metadata.json`.
- Code, comments and docs in English. When chatting with the team, reply in the language
  they write in.
```

### 7.2 `docs/00_project_brief.md`
Write the content of section 2 of this prompt, organized under headings: Problem, Users, Why ML, Objectives, Expected Output, Success Criteria, Scope & Limitations (decision-support only, data from two Portuguese hotels 2015–2017, may not generalize).

### 7.3 `docs/01_requirements.md`
The full checklist from section 4 of this prompt, with `- [ ]` boxes grouped by phase. At the top, add a line saying which notebook covers each phase.

### 7.4 `docs/02_data_dictionary.md`
A table with one row per column (all 32): `Column | Description | Type | Known at booking? | Status | Notes`. Status is one of: `FEATURE`, `TARGET`, `FORBIDDEN`, `DECIDE`. Fill it using section 3 and your knowledge of this dataset. Mark uncertain descriptions with "(verify in Phase 1)". Add a short "Known data-quality issues" section from 3.2.

### 7.5 `docs/03_decisions_log.md`
A short explanation of how to use it, then a table: `# | Date | Phase | Decision | Reason | Alternatives considered | Approved by`. Pre-fill rows for the decisions already made in section 6 and the three default FORBIDDEN columns, with today's date, phase "Setup", approved by "Team (initial setup)".

### 7.6 `docs/04_progress.md`
Sections: Current Phase (Setup complete, next is Phase 1), Done, Next Steps (concrete list for Phase 1, starting with "Team downloads hotel_bookings.csv into data/raw/"), Open Questions (the DECIDE columns, and how to handle duplicates), Session History (one line per session with the date).

### 7.7 `docs/05_final_report.md`
A skeleton only. Headings follow the final submission: 1. Introduction & Objectives, 2. Dataset (provenance, license, limitations), 3. Data Cleaning, 4. EDA Findings, 5. Preprocessing & Feature Engineering, 6. Models (baseline vs tuned comparison table), 7. Evaluation & Error Analysis, 8. Reliability, 9. Explainable AI, 10. Application & Deployment, 11. Limitations & Ethics, 12. Conclusion, 13. How to Reproduce. Under each heading put `_To be completed in Phase N._`

### 7.8 `data/README.md`
Dataset name, Kaggle link, original paper citation, what the file is, manual download steps (download from Kaggle, unzip, place `hotel_bookings.csv` in `data/raw/`), license note ("check the license on the Kaggle page and record it here in Phase 1"), and the rule that `raw/` is never modified.

### 7.9 `README.md`
Project title, a two-sentence summary, the folder structure with a one-line purpose for each folder, setup steps (create venv, `pip install -r requirements.txt`, download data), how to run notebooks in order, how to run the app (`streamlit run app/streamlit_app.py`), and a link to `docs/` as the project memory. Mark the demo link and results as TBD.

### 7.10 `requirements.txt`
List: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, statsmodels, joblib, streamlit, jupyter. No pinned versions yet. Pin them after the environment works (add a TODO comment at the top).

### 7.11 `.gitignore`
Python defaults, `.venv/`, `.ipynb_checkpoints/`, `__pycache__/`, `data/raw/*.csv`, `data/processed/*.csv` (keep `.gitkeep`), `.env`, `.DS_Store`. Keep `models/` tracked but add a comment saying large model files can be ignored if needed.

### 7.12 `src/config.py`
```python
"""Central configuration: paths, target, column rules, constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "hotel_bookings.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "hotel_bookings_clean.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"

# Never use as features (leakage: known only after booking/outcome)
FORBIDDEN_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
]

# To be decided in Phase 1 (see docs/03_decisions_log.md)
DECIDE_COLUMNS = ["booking_changes", "days_in_waiting_list", "country", "agent", "company"]
```

---

## 8. When you finish this setup session

1. Show the final folder tree.
2. List every file you created, with one line saying what it is for.
3. Confirm you did **not** start any analysis.
4. Tell us the exact next steps: download the dataset, create a virtual environment, install requirements, `git init` + first commit, then start Phase 1 with a prompt like: *"Read AGENTS.md and the docs, then propose a plan for Phase 1."*
5. Ask us any questions you have about the DECIDE columns or anything unclear in this prompt.
