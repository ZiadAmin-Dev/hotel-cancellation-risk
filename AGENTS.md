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
5. Handle git (see "Git (agent responsibility)" below).

## Git (agent responsibility)
- At the end of every completed phase or session, after updating the docs:
  1. Run `git status` and show me what changed.
  2. `git add .`
  3. `git commit -m "<clear message, e.g. Phase 1: problem and data understanding>"`
  4. `git push`

## Conventions
- Notebooks: `notebooks/NN_name.ipynb`, run top to bottom without errors.
- Figures: `reports/figures/NN_description.png`.
- Model artifacts: `models/hotel_cancel_pipeline.joblib` + `models/metadata.json`.
- `docs/study/` is human study material; agents do not need to read it at session start and must not edit it unless explicitly asked.
- Code, comments and docs in English. When chatting with the team, reply in the language
  they write in.
