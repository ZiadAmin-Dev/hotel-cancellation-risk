# Requirements Checklist — Hotel Cancellation Risk Manager

This checklist tracks the course project requirements (8 phases). Tick items only when the evidence exists in notebooks/docs/code.

**Phase → notebook mapping**
- Phase 01 (Problem Definition & Data Understanding) → `notebooks/01_problem_and_data_understanding.ipynb`
- Phase 02 (Data Cleaning) → `notebooks/02_data_cleaning.ipynb`
- Phase 03 (EDA) → `notebooks/03_eda.ipynb`
- Phase 04 (Data Preprocessing) → `notebooks/04_preprocessing_and_features.ipynb`
- Phase 05 (Build & Train Models) → `notebooks/05_modeling.ipynb`
- Phase 06 (Model Evaluation, Error Analysis & Reliability) → `notebooks/06_evaluation.ipynb`
- Phase 07 (Explainable AI / XAI) → `notebooks/07_explainability.ipynb`
- Phase 08 (Application & Deployment / Streamlit) → `app/streamlit_app.py` (+ supporting `src/` and `models/` artifacts)

## Phase 01 — Problem Definition & Data Understanding
- [x] State the real-world problem, intended users and why ML is useful.
- [x] Define objectives, expected output and measurable success criteria.
- [x] Describe dataset source, collection method, license and limitations.
- [x] Load the data, inspect random records, report shape and data types.
- [x] Review column names, statistics and unique-value counts.
- [x] Identify the task type; define the target and meaningful input features.
- [x] Inspect target balance and class frequencies.
- [x] Flag IDs, personal identifiers and potential target leakage.
- [x] Explain who benefits and how the application will be used.

## Phase 02 — Data Cleaning
- [x] Find missing values; justify imputation, retention or removal.
- [x] Detect duplicates; drop only genuinely duplicated records.
- [x] Correct invalid values, inconsistent types or misleading labels.
- [x] Detect outliers with IQR, Z-scores or visualizations.
- [x] Justify keeping, capping, transforming or removing outliers.
- [x] Show before/after data-quality evidence and cleaning choices.

## Phase 03 — Exploratory Data Analysis (EDA)
- [x] **A. Univariate:** histograms/density plots for numeric features, boxplots, count plots for key categoricals. Optional: skewness, kurtosis, transformations.
- [x] **B. Bivariate:** correlation heatmap (where meaningful), scatter plots, feature vs target plots, GroupBy summaries.
- [x] **C. Multivariate & quality:** multicollinearity (VIF) if relevant, unusual patterns and invalid combinations, rare categories. Optional: pairplot, PCA.
- [x] **D. Insights:** at least 3 evidence-based findings. Explain what each important figure shows, and relate findings to feature design and risks.

## Phase 04 — Data Preprocessing
- [x] Define X and y.
- [x] Create an appropriate train/test split (stratified; consider time-awareness, see section 6).
- [x] Fit imputation, encoding, scaling and other learned transforms **on training data only** (use a scikit-learn Pipeline + ColumnTransformer).
- [x] Create useful new features if justified (e.g., total_nights, total_guests, has_children, arrival weekday/season, is_room_upgrade_requested...). Only booking-time info is allowed.
- [x] Record which features were created, modified or removed, and why.
- [x] Compare validation results with and without new features where feasible.
- [x] Address class imbalance only if needed, without leaking into validation data.

## Phase 05 — Build & Train Models
> Status 2026-12-10: **complete.** Executed notebook (29 cells), 11 measured rows in
> `reports/05_model_comparison.csv` — **7 StratifiedKFold** (4 baselines + 3 tuned; there is deliberately
> no tuned DummyClassifier, so the earlier "8 rows" note was a miscount) **and 4 GroupKFold** — both
> figures, and XGBoost locked as the selected model for Phases 6-7 (Decision #40). Model selection used
> training-set CV only; the test set was never scored. Details: `docs/04_progress.md`,
> `docs/05_final_report.md` section 6, `docs/phases/phase_05.md`.
> Phase 6 note: do not quote XGBoost's stratified F1 0.7920 as expected performance (Decision #41).
- [x] Research and justify **three meaningfully different algorithms**. Implemented: Logistic Regression, Random Forest, XGBoost (plus DummyClassifier as a trivial reference).
- [x] Use the same features and pipeline structure for a fair comparison.
- [x] Train default baselines first, before any tuning.
- [x] Record validation scores, runtime and model complexity.
- [x] Use cross-validation (StratifiedKFold) on the training set.
- [x] Tune a sensible, documented set of hyperparameters (RandomizedSearchCV is fine) on training data only.
- [x] Compare default vs tuned models and justify the selected candidate.

## Phase 06 — Model Evaluation, Error Analysis & Reliability
> Status 2026-12-10: **complete.** Threshold fixed at 0.5 (computed 0.499975) from GroupKFold OOF scores
> before any test scoring (Decision #42); test scored once; three numbers reported side by side —
> random-split test F1 0.8012, grouped CV 0.7522, V7-deduplicated test F1 0.6348 (15,315 rows, primary;
> the 15,337-row Phase 4 key is a continuity row, Decision #37). Scores are risk scores, not probabilities
> (Decision #43). Test set was not used for selection or tuning.
- [x] Classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix (add PR-AUC).
- [x] Error analysis: study misclassified bookings (false positives vs false negatives) and the segments where the model is weak.
- [x] Reliability: check whether scores behave like probabilities (calibration curve). Do not call raw scores "probabilities" unless calibration justifies it.
- [x] Select the model using validation evidence; use the untouched test set **once**, at the end.

## Phase 07 — Explainable AI (XAI)
> Status 2026-12-10: **complete.** `notebooks/07_explainability.ipynb` (25 cells, executed), reusable
> `src/explain.py`, 7 figures, report §9 filled. SHAP values are log-odds of the shifted risk score (not
> probabilities); margin reconstruction error 1.104e-05; refit reproduces Phase 6's confusion matrix exactly.
> Four deterministic local cases, full-vs-deduplicated ranking (Spearman 0.9591) and a Non Refund sensitivity.
- [x] Use SHAP (TreeExplainer for tree models).
- [x] Global behaviour: the features that influence predictions overall (summary/bar plots).
- [x] Local behaviour: why individual bookings got their scores (waterfall plots for 2–3 examples, including one error).
- [x] Plain-language explanation of the key factors; compare with domain knowledge; note bias and limitations.

## Phase 08 — Application & Deployment (Streamlit)
> Status 2026-12-11: **complete.** Tracked `models/hotel_cancel_pipeline.joblib` (2 MB) + `metadata.json`;
> raw-field Streamlit form with chained validation, typical training-derived defaults, risk score (never a
> probability), grouped plain-language SHAP factors plus a technical expander, and explicit Non Refund,
> short-lead and extrapolation warnings. Eight `AppTest` checks pass. Local launch guide in README and
> report §13; Community Cloud steps documented but **not executed** (`docs/deployment.md`).
- [x] Save and reload the complete fitted pipeline (preprocessing + model) with joblib, plus a metadata JSON (features, version, metrics, threshold).
- [x] Build a Streamlit interface that matches the use case: a booking form for reservations staff.
- [x] Validate required fields, types, ranges, missing entries and unknown categories. Show friendly errors, never crash.
- [x] Use exactly the same feature schema as the trained pipeline.
- [x] Show a clear risk score/label and its SHAP explanation for that booking.
- [x] Label the output "risk score" unless calibration is justified.
- [x] Deploy online (Streamlit Community Cloud) or give reproducible local launch instructions — local launch guide provided; online deployment deliberately not executed.

## Final submission
> Status 2026-12-11: complete. Source in `src/`, `app/`, `scripts/`, `tests/`; provenance/license in
> `data/README.md` and report §2; pinned `requirements.txt` + lighter `requirements-app.txt`. Report
> §1-§13 filled, no placeholders. No hosted demo: a reproducible local launch guide is provided instead,
> per the team's decision not to deploy.
- [x] Organized source code, dataset provenance, and an environment/dependency file.
- [x] Written workflow: objectives, EDA findings, cleaning and feature choices.
- [x] Baseline/tuned comparison, error analysis, reliability and XAI findings.
- [x] Saved model, working app, deployment link or launch guide, and a short demo — local launch guide and built-in form demo; no online deployment by decision.
