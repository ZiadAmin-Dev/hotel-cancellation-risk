# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Setup complete. Next: Phase 1 — Problem Definition & Data Understanding.**

## Done
- Created project folder structure (`docs/`, `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `reports/figures/`, `app/`).
- Added `.gitkeep` files for empty tracked folders (`data/raw/`, `data/processed/`, `models/`, `reports/figures/`).
- Wrote setup documentation: `AGENTS.md`, `README.md`, `requirements.txt`, `.gitignore`, and all `docs/` starter files.
- Wrote `src/config.py` with paths, constants, target, forbidden columns, and DECIDE columns.
- Created placeholder module files in `src/` and `app/streamlit_app.py` (docstring + TODO only).
- Did **not** create notebooks, load data, or start analysis.

## Next Steps (Phase 1)
1. Team downloads `hotel_bookings.csv` from Kaggle and places it in `data/raw/` (do not modify the raw file).
2. After download, paste the Kaggle license/terms into the chat so it can be recorded in `data/README.md` and the report.
3. Create a Python 3.11 virtual environment and install dependencies from `requirements.txt`.
4. Initialize git (`git init`) and make the first setup commit.
5. Start Phase 1 in a new session with a prompt like: *"Read AGENTS.md and the docs, then propose a plan for Phase 1."*
6. In Phase 1: load the CSV, inspect shape/types/sample rows, verify column meanings, check target balance, and document leakage/ID/quality risks using evidence. Confirm setup decisions against the actual data (especially `country` missingness/patterns, `agent`/`company` missingness, and duplicate counts).

## Open Questions
- `booking_changes`: is this value guaranteed to be known at booking time, or can it change after booking? (DECIDE in Phase 1)
- `days_in_waiting_list`: is this known at booking time or process-dependent/later-updated? (DECIDE in Phase 1)
- `country`: is it reliably captured at booking time, and how should high cardinality/missingness be handled? (DECIDE in Phase 1)
- `agent` and `company`: keep, group, or drop? If kept, treat as categorical IDs (not numeric). (DECIDE in Phase 1/2)
- Duplicates: there is no booking ID. Are exact duplicate rows true repeated bookings or data errors? What evidence-based rule will we use? (DECIDE in Phase 2)
- What is the dataset license on the Kaggle page, and how should it be recorded in `data/README.md` / report? (verify in Phase 1)

## Session History
- 2026-03-11: Setup session completed (project structure + documentation + placeholders created; no analysis started).
- 2026-03-11: Applied team setup decisions (prediction moment = booking confirmation; resolved DECIDE columns; updated config/docs/log; no analysis started).
