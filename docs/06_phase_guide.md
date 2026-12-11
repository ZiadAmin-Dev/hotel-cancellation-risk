# Phase Guide ? Hotel Cancellation Risk Manager

This file is a quick map of the project phases. It is a navigation/help document, not a replacement for the source-of-truth docs.

**Source-of-truth docs (read first in a new session):**
- `docs/04_progress.md` ? current status, next steps, open questions, session history
- `docs/00_project_brief.md` ? problem, users, goals, scope
- `docs/01_requirements.md` ? grading checklist (tick only when evidence exists)
- `docs/03_decisions_log.md` ? decisions already made (do not re-decide silently)
- `docs/02_data_dictionary.md` ? column meanings and feature/leakage rules
- `docs/05_final_report.md` ? report section filled phase by phase

**Study / presentation material:** `docs/phases/` ? start with `00_project_overview.md`, then one `phase_NN.md` per phase (plain-language explanation, the numbers, why each choice was made, and likely defence questions). Written for a human studying the project, not for the agent.

## Global rules (apply to every phase)
- One phase at a time. Plan before non-trivial work and get approval for choices with alternatives.
- Prediction moment = **booking confirmation**. Use only booking-time information.
- Never modify `data/raw/`. Write derived outputs to `data/processed/`.
- Forbidden as features: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, raw `agent`, raw `company`, `country` (default excluded; Decision #27).
- Fit learned transforms on training data only (inside sklearn Pipeline/ColumnTransformer).
- Test set is used once, at the end of Phase 6.
- Use `RANDOM_STATE` from `src/config.py` everywhere.
- Every claim must be backed by computed evidence (number/table/figure).

## Phase map

| Phase | Notebook / Artifact | Goal | Main outputs / evidence | Status |
|---|---|---|---|---|
| 1. Problem & Data Understanding | `notebooks/01_problem_and_data_understanding.ipynb` | Understand the business problem, dataset, target, leakage risks, and data quality. | Problem/objectives in docs, target balance figure (`reports/figures/01_target_balance.png`), initial data-quality/leakage notes. | Done |
| 2. Data Cleaning | `notebooks/02_data_cleaning.ipynb` | Clean data with justified, logged decisions; preserve raw data. | `data/processed/hotel_bookings_clean.csv` (local, git-ignored), before/after evidence, Decisions #20?#25. | Done |
| 3. EDA | `notebooks/03_eda.ipynb` | Explore patterns and risks to inform feature design/modeling. | 13 saved figures (`reports/figures/03_*.png`), univariate/bivariate/multivariate evidence, >=3 insights, Decisions #26?#27. | Done |
| 4. Preprocessing & Feature Engineering | `notebooks/04_preprocessing_and_features.ipynb` (+ `src/features.py`, `src/pipeline.py`) | Define X/y, split data, build leakage-safe preprocessing pipeline, engineer justified booking-time features. | Reusable pipeline code, feature list/rationale (final set V7, 24 features), train/test split evidence, ablation with/without engineered features. | Done |
| 5. Modeling | `notebooks/05_modeling.ipynb` (+ `src/modeling.py`) | Train and compare baselines/tuned models fairly. | Dummy + Logistic Regression + Random Forest + XGBoost, 7 StratifiedKFold + 4 GroupKFold rows, default-vs-tuned and CV-scheme figures, XGBoost selected (Decision #40); study notes in `docs/phases/phase_05.md`. | **Done (2026-12-10)** |
| 6. Evaluation, Error Analysis & Reliability | `notebooks/06_evaluation.ipynb` | Evaluate selected model honestly and check reliability. | One-time test scoring at 0.5 and a training-only threshold, three-number report (test 0.8012 / grouped CV 0.7522 / dedup test 0.6348), FP/FN by segment with Non Refund sensitivity, calibration (risk scores), separate time-shift check; study notes in `docs/phases/phase_06.md`. | **Done (2026-12-10)** |
| 7. Explainable AI (XAI) | `notebooks/07_explainability.ipynb` (+ `src/explain.py`) | Explain global and local model behavior. | TreeExplainer aggregated to the 24 booking features, global bar/beeswarm plus deduplicated and Non Refund-removed rankings, 4 deterministic local waterfalls, margin reconstruction check; study notes in `docs/phases/phase_07.md`. | **Done (2026-12-10)** |
| 8. App & Deployment | `app/streamlit_app.py` (+ `models/`, `src/`, `scripts/`, `tests/`) | Deliver a usable decision-support prototype. | Tracked pipeline + metadata, raw-field form with validation and typical defaults, risk score + grouped SHAP with technical details, 8 AppTest checks, pinned requirements, local launch guide and Community Cloud steps (not executed); study notes in `docs/phases/phase_08.md`. | **Done (2026-12-11)** |

## Phase details

### Phase 1 ? Problem Definition & Data Understanding
- **Purpose:** Make sure the team understands the task before touching data.
- **Key questions:** What is the business problem? Who uses the output? What is the target? What is known at booking time? What can leak?
- **Must not do:** cleaning, feature engineering, modeling.
- **Exit evidence:** problem brief/report section filled; raw data inspected; target balance checked; leakage/forbidden columns identified.

### Phase 2 ? Data Cleaning
- **Purpose:** Fix clear data-quality issues with transparent, evidence-based decisions.
- **Key questions:** What is missing/invalid/duplicated? What should be dropped vs fixed? Why?
- **Must not do:** silent row drops, model training, using test-set statistics.
- **Exit evidence:** cleaned CSV saved to `data/processed/`; before/after summary; cleaning decisions logged.

### Phase 3 ? EDA
- **Purpose:** Understand distributions and relationships that matter for modeling.
- **Key questions:** What drives cancellation? Which features are skewed/rare/redundant? Any data quirks/leakage risks?
- **Must not do:** preprocessing pipeline, model training, feature transforms that belong to Phase 4.
- **Exit evidence:** required A?D EDA sections, saved figures, evidence-based insights linked to Phase 4.

### Phase 4 ? Preprocessing & Feature Engineering
- **Purpose:** Convert cleaned data into a leakage-safe modeling input.
- **Key questions:** What is X/y? How to split? Which features are useful/allowed? Which transforms are needed?
- **Must not do:** fit encoders/scalers/imputers on full data; use forbidden columns; tune on test set.
- **Exit evidence:** Pipeline/ColumnTransformer design, feature rationale, split rationale, reproducible preprocessing.

### Phase 5 ? Build & Train Models
- **Purpose:** Compare meaningfully different models fairly.
- **Key questions:** Which algorithms? Same features? Default baseline first? What CV/tuning is justified?
- **Must not do:** compare on test set; tune without documenting search space; claim winner without evidence.
- **Exit evidence:** baseline/tuned comparison table, CV scores, runtime/complexity notes, selected candidate.

### Phase 6 ? Evaluation, Error Analysis & Reliability
- **Purpose:** Measure real performance and failure modes.
- **Key questions:** Where is the model wrong? Is the score calibrated? Does it beat baselines on the right metric?
- **Must not do:** reuse test set for tuning; hide bad segments; call scores probabilities without calibration check.
- **Exit evidence:** metrics/confusion matrix/error analysis/calibration; final untouched-test evaluation once.

### Phase 7 ? Explainable AI (XAI)
- **Purpose:** Make predictions understandable and trustworthy.
- **Key questions:** Which features drive predictions globally? Why did this booking get this score? Do explanations make business sense?
- **Must not do:** invent explanations not supported by SHAP/model outputs; ignore limitations/bias.
- **Exit evidence:** global SHAP plots, local examples, plain-language interpretation.

### Phase 8 ? Application & Deployment
- **Purpose:** Package the model as a safe decision-support tool.
- **Key questions:** Can staff input a booking and get a clear risk + explanation? Does app validate inputs and avoid crashes?
- **Must not do:** train inside the app; use different features than training pipeline; present as automated decision system.
- **Exit evidence:** saved model + metadata, working Streamlit app, launch/deploy instructions, final report/demo.

## Practical note
If this guide and another doc ever disagree, follow: `docs/04_progress.md` for current status, `docs/03_decisions_log.md` for decisions, and `docs/01_requirements.md` for checklist/evidence requirements.
