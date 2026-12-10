# Hotel Cancellation Risk Manager

A university ML project that predicts hotel booking cancellation risk (`is_canceled`) using only booking-time information from the Kaggle **Hotel Booking Demand** dataset. The project includes explainable predictions (SHAP) and a Streamlit decision-support app for hotel reservations staff.

## Project summary
- **Task:** Supervised binary classification (tabular data)
- **Goal:** Estimate cancellation risk at booking time so staff can take preventive actions
- **Important:** This is a decision-support prototype, not an automated decision system
- **Main docs (source of truth):** `docs/04_progress.md` (status/handoff), `docs/03_decisions_log.md` (decisions), `docs/01_requirements.md` (checklist), `docs/02_data_dictionary.md` (feature rules), `docs/06_phase_guide.md` (all-phases description/map)

## Folder structure (purpose)
- `AGENTS.md` — Rules for AI agents/humans working in this repo (read first)
- `docs/` — Project memory: brief, requirements checklist, data dictionary, decisions log, progress, report skeleton
- `docs/phases/` — Study notes for the presentation: `00_project_overview.md` plus one plain-language `phase_NN.md` per phase (what we did, the numbers, why, and likely questions)
- `data/raw/` — Original dataset file (`hotel_bookings.csv`, never modified)
- `data/processed/` — Cleaned/derived datasets created by notebooks/scripts
- `notebooks/` — Phase-by-phase notebooks (created one per phase, run in order)
- `src/` — Reusable Python code (config, cleaning, features, pipeline, validation)
- `models/` — Saved model pipeline and metadata
- `reports/figures/` — Saved plots for EDA/evaluation/report
- `app/` — Streamlit application

## Setup
1. **Create a virtual environment (Python 3.11 recommended)**
   - Windows (PowerShell): `python -m venv .venv` then `.venv\Scripts\Activate.ps1`
2. **Install dependencies**
   - `pip install -r requirements.txt`
3. **Download the dataset manually**
   - See `data/README.md`
   - Place `hotel_bookings.csv` in `data/raw/`

## Current status
- Phase 1 complete: `notebooks/01_problem_and_data_understanding.ipynb`
- Phase 2 complete: `notebooks/02_data_cleaning.ipynb` (cleaned output: `data/processed/hotel_bookings_clean.csv`)
- Phase 3 complete: `notebooks/03_eda.ipynb`
- Phase 4 complete: `notebooks/04_preprocessing_and_features.ipynb` (final feature set V7, 24 features; `src/features.py`, `src/pipeline.py`)
- Next: Phase 5 model building & training (not started)

See `docs/04_progress.md` for the detailed handoff.

## Run notebooks (in order)
Run notebooks from the project environment after installing requirements.
Note: `data/processed/hotel_bookings_clean.csv` is generated locally by Phase 2 and is ignored by git (`.gitignore`); regenerate it by running `notebooks/02_data_cleaning.ipynb` if missing.

Notebook order:
1. `notebooks/01_problem_and_data_understanding.ipynb` (done)
2. `notebooks/02_data_cleaning.ipynb` (done)
3. `notebooks/03_eda.ipynb` (done)
4. `notebooks/04_preprocessing_and_features.ipynb` (planned)
5. `notebooks/05_modeling.ipynb` (planned)
6. `notebooks/06_evaluation.ipynb` (planned)
7. `notebooks/07_explainability.ipynb` (planned)

## Run the app (Phase 8)
After the model pipeline is trained and saved:

```bash
streamlit run app/streamlit_app.py
```

## Results / demo
- **Demo link:** TBD (Phase 8)
- **Model metrics:** TBD (will be filled after Phase 6 evaluation)
- **Final report:** see `docs/05_final_report.md`

## Project memory
See the `docs/` folder for the project brief, requirements checklist, decisions log, and progress tracker. This is the source of truth for continuing work across sessions.
