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
- [ ] State the real-world problem, intended users and why ML is useful.
- [ ] Define objectives, expected output and measurable success criteria.
- [ ] Describe dataset source, collection method, license and limitations.
- [ ] Load the data, inspect random records, report shape and data types.
- [ ] Review column names, statistics and unique-value counts.
- [ ] Identify the task type; define the target and meaningful input features.
- [ ] Inspect target balance and class frequencies.
- [ ] Flag IDs, personal identifiers and potential target leakage.
- [ ] Explain who benefits and how the application will be used.

## Phase 02 — Data Cleaning
- [ ] Find missing values; justify imputation, retention or removal.
- [ ] Detect duplicates; drop only genuinely duplicated records.
- [ ] Correct invalid values, inconsistent types or misleading labels.
- [ ] Detect outliers with IQR, Z-scores or visualizations.
- [ ] Justify keeping, capping, transforming or removing outliers.
- [ ] Show before/after data-quality evidence and cleaning choices.

## Phase 03 — Exploratory Data Analysis (EDA)
- [ ] **A. Univariate:** histograms/density plots for numeric features, boxplots, count plots for key categoricals. Optional: skewness, kurtosis, transformations.
- [ ] **B. Bivariate:** correlation heatmap (where meaningful), scatter plots, feature vs target plots, GroupBy summaries.
- [ ] **C. Multivariate & quality:** multicollinearity (VIF) if relevant, unusual patterns and invalid combinations, rare categories. Optional: pairplot, PCA.
- [ ] **D. Insights:** at least 3 evidence-based findings. Explain what each important figure shows, and relate findings to feature design and risks.

## Phase 04 — Data Preprocessing
- [ ] Define X and y.
- [ ] Create an appropriate train/test split (stratified; consider time-awareness, see section 6).
- [ ] Fit imputation, encoding, scaling and other learned transforms **on training data only** (use a scikit-learn Pipeline + ColumnTransformer).
- [ ] Create useful new features if justified (e.g., total_nights, total_guests, has_children, arrival weekday/season, is_room_upgrade_requested...). Only booking-time info is allowed.
- [ ] Record which features were created, modified or removed, and why.
- [ ] Compare validation results with and without new features where feasible.
- [ ] Address class imbalance only if needed, without leaking into validation data.

## Phase 05 — Build & Train Models
- [ ] Research and justify **three meaningfully different algorithms**. Planned: Logistic Regression, Random Forest, XGBoost (plus DummyClassifier as a trivial reference).
- [ ] Use the same features and pipeline structure for a fair comparison.
- [ ] Train default baselines first, before any tuning.
- [ ] Record validation scores, runtime and model complexity.
- [ ] Use cross-validation (StratifiedKFold) on the training set.
- [ ] Tune a sensible, documented set of hyperparameters (RandomizedSearchCV is fine) on training data only.
- [ ] Compare default vs tuned models and justify the selected candidate.

## Phase 06 — Model Evaluation, Error Analysis & Reliability
- [ ] Classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix (add PR-AUC).
- [ ] Error analysis: study misclassified bookings (false positives vs false negatives) and the segments where the model is weak.
- [ ] Reliability: check whether scores behave like probabilities (calibration curve). Do not call raw scores "probabilities" unless calibration justifies it.
- [ ] Select the model using validation evidence; use the untouched test set **once**, at the end.

## Phase 07 — Explainable AI (XAI)
- [ ] Use SHAP (TreeExplainer for tree models).
- [ ] Global behaviour: the features that influence predictions overall (summary/bar plots).
- [ ] Local behaviour: why individual bookings got their scores (waterfall plots for 2–3 examples, including one error).
- [ ] Plain-language explanation of the key factors; compare with domain knowledge; note bias and limitations.

## Phase 08 — Application & Deployment (Streamlit)
- [ ] Save and reload the complete fitted pipeline (preprocessing + model) with joblib, plus a metadata JSON (features, version, metrics, threshold).
- [ ] Build a Streamlit interface that matches the use case: a booking form for reservations staff.
- [ ] Validate required fields, types, ranges, missing entries and unknown categories. Show friendly errors, never crash.
- [ ] Use exactly the same feature schema as the trained pipeline.
- [ ] Show a clear risk score/label and its SHAP explanation for that booking.
- [ ] Label the output "risk score" unless calibration is justified.
- [ ] Deploy online (Streamlit Community Cloud) or give reproducible local launch instructions.

## Final submission
- [ ] Organized source code, dataset provenance, and an environment/dependency file.
- [ ] Written workflow: objectives, EDA findings, cleaning and feature choices.
- [ ] Baseline/tuned comparison, error analysis, reliability and XAI findings.
- [ ] Saved model, working app, deployment link or launch guide, and a short demo.
