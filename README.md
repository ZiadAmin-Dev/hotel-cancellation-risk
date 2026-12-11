# Hotel Cancellation Risk Manager

University ML project: predict hotel booking cancellations (`is_canceled`) from **booking-time information only**, explain predictions with SHAP, and serve them in a Streamlit decision-support app for reservations staff. Two Portuguese hotels, arrivals 2015-2017, Kaggle *Hotel Booking Demand* dataset (CC BY 4.0).

**This is a decision-support prototype.** It never cancels, rejects or penalises a booking automatically, and no personal data is entered or stored. Staff make the final decision.

## Project summary
- **Task:** supervised binary classification; primary metric F1 for the canceled class, with ROC-AUC and PR-AUC as support.
- **Final model:** XGBoost (locked in Phase 5, Decision #40), threshold 0.5 (Decision #42), SHAP explanations via `src/explain.py`.
- **Honest performance:** see [Results](#results) — **do not quote 0.80 alone**.
- **Source of truth:** `docs/04_progress.md`, `docs/03_decisions_log.md`, `docs/01_requirements.md`, `docs/05_final_report.md`, `docs/defense_notes.md`.

## Folder structure
- `AGENTS.md` — project rules for agents and humans (read first)
- `docs/` — brief, requirements checklist, data dictionary, decisions, progress, final report, phase guide, defense notes, deployment guide
- `docs/phases/` — `00_project_overview.md` plus `phase_01.md` … `phase_08.md` study notes
- `docs/study/` — English study guide for a teammate learning the project from zero; start at `docs/study/00_START_HERE.md`
- `data/raw/` — original dataset (never modified; download separately, see `data/README.md`)
- `data/processed/` — locally generated cleaned data and split indices (git-ignored)
- `notebooks/` — one notebook per phase, run in order
- `src/` — reusable code: config, features, pipeline, modeling, explain
- `models/` — tracked artifact `hotel_cancel_pipeline.joblib` (2 MB) and `metadata.json`
- `reports/figures/` — saved plots; `reports/05_model_comparison.csv`, `reports/year_sensitivity.csv`
- `app/` — Streamlit app
- `scripts/` — `build_artifacts.py`, `year_sensitivity.py`
- `tests/` — `test_app.py` (Streamlit `AppTest` checks)

## Setup
Python 3.14 in this project's `.venv` (Python 3.11+ should also work):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions used. For a lighter deployment environment use `pip install -r requirements-app.txt` (no Jupyter, no statsmodels). To rebuild data artifacts, download the raw CSV as described in `data/README.md` and run notebooks 01-04.

## Run the app

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). The app loads **only** the tracked model artifact and metadata; it does not need the dataset. The first screen is a typical booking (mode categorical values, median numeric values from training).

Optional demo URL parameter: `?arrival_year=2026` previews the extrapolation warning for a future-year booking.

## Run the app tests

```powershell
.venv\Scripts\python.exe tests\test_app.py
```

Eight built-in `streamlit.testing.v1.AppTest` checks: valid input, missing field, unknown category, zero guests, Non Refund warning, SHAP section, grouped factor wording, out-of-range year warning. No extra test library is needed.

## Rebuild the model artifact (optional)

```powershell
.venv\Scripts\python.exe scripts\build_artifacts.py
.venv\Scripts\python.exe scripts\year_sensitivity.py
```

The build script refits the locked configuration on the training rows, writes `models/hotel_cancel_pipeline.joblib` + `models/metadata.json`, and verifies that the reloaded pipeline reproduces Phase 6 exactly.

## Results

Three honest F1 numbers for the canceled class, reported together:

| Evidence | F1 | Interpretation |
|---|---|---|
| Deduplicated test (15,315 rows, V7 key) | **0.6348** | Honest test estimate on bookings with no train duplicate |
| Grouped CV (`GroupKFold`, duplicates kept together) | **0.7522** | Duplicate-robust training estimate |
| Random-split test (23,842 rows) | **0.8012** | **Optimistic, inflated by duplicate bookings** |

Realistic performance on new bookings lies between **0.6348** and **0.7522**. See `docs/05_final_report.md` §6-§9 and `docs/defense_notes.md`. Non Refund is a dataset quirk (99.45% canceled in training), not a business rule; the app warns about it and about short-lead bookings.

## Deployment

**Not deployed.** Local launch is the supported path. `docs/deployment.md` documents the Streamlit Community Cloud steps (including a private GitHub repo) and lists exactly what the team must do themselves. No credentials or deploy command are executed by this repository's automation.

## Project status
Phases 1-8 complete. Notebook order:

1. `01_problem_and_data_understanding.ipynb`
2. `02_data_cleaning.ipynb`
3. `03_eda.ipynb`
4. `04_preprocessing_and_features.ipynb`
5. `05_modeling.ipynb`
6. `06_evaluation.ipynb`
7. `07_explainability.ipynb`

Phase 8 evidence: `app/streamlit_app.py`, `tests/test_app.py`, `scripts/`, `models/`.

## Final submission
- Dataset provenance/license: `data/README.md` and report §2.
- Workflow, cleaning and feature choices: report §3-§5; `docs/phases/`.
- Baseline/tuned comparison, error analysis, reliability and XAI: report §6-§9.
- Saved model, working app and launch guide: `models/`, `app/`, this README.
- Likely examiner questions: `docs/defense_notes.md`.
