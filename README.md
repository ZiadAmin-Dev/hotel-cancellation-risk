# Hotel Cancellation Risk Manager

A university ML project that predicts hotel booking cancellation risk (`is_canceled`) using only booking-time information from the Kaggle **Hotel Booking Demand** dataset. The project includes explainable predictions (SHAP) and a Streamlit decision-support app for hotel reservations staff.

## Project summary
- **Task:** Supervised binary classification (tabular data)
- **Goal:** Estimate cancellation risk at booking time so staff can take preventive actions
- **Important:** This is a decision-support prototype, not an automated decision system

## Folder structure (purpose)
- `AGENTS.md` — Rules for AI agents/humans working in this repo (read first)
- `docs/` — Project memory: brief, requirements checklist, data dictionary, decisions log, progress, report skeleton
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

## Run notebooks (in order)
Notebooks are created one per phase (none created yet during setup).

Planned order:
1. `notebooks/01_problem_and_data_understanding.ipynb`
2. `notebooks/02_data_cleaning.ipynb`
3. `notebooks/03_eda.ipynb`
4. `notebooks/04_preprocessing_and_features.ipynb`
5. `notebooks/05_modeling.ipynb`
6. `notebooks/06_evaluation.ipynb`
7. `notebooks/07_explainability.ipynb`

## Run the app (Phase 8)
After the model pipeline is trained and saved:

```bash
streamlit run app/streamlit_app.py
```

## Results / demo
- **Demo link:** TBD
- **Model metrics:** TBD (to be filled after evaluation)
- **Final report:** see `docs/05_final_report.md`

## Project memory
See the `docs/` folder for the project brief, requirements checklist, decisions log, and progress tracker. This is the source of truth for continuing work across sessions.
