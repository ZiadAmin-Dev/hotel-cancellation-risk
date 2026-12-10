# Phase 5 — Build & Train Models

**Notebook:** `notebooks/05_modeling.ipynb` (executed top to bottom, 29 cells)
**Code:** `src/modeling.py`
**Results:** `reports/05_model_comparison.csv` (7 StratifiedKFold + 4 GroupKFold rows)
**Figures:** `reports/figures/05_default_vs_tuned.png`, `reports/figures/05_cv_scheme_comparison.png`
**Status:** complete 2026-12-10

---

## 1. What this phase is for

Phase 4 froze the input (V7, 24 features, 65 encoded columns). Phase 5 answers one question: **which
algorithm should Phase 6 evaluate on the untouched test set?** Everything is measured on the 95,366
training rows with 5-fold cross-validation; the 23,842 test rows are loaded only to confirm their count
and are never fitted or scored.

The checklist for this phase: justify three meaningfully different algorithms, use the same pipeline for
all of them, train defaults first, tune a documented search space, compare default vs tuned, record
scores/runtime/complexity, and justify the selected candidate.

---

## 2. Protocol

- **Folds:** one `StratifiedKFold(5, shuffle=True, random_state=42)` object, reused for every model and
  configuration so comparisons are paired. Validation sizes 19,074 / 19,073 x 4; training class rate
  37.08%.
- **Search:** `RandomizedSearchCV`, ranked by F1 for the cancelled class. Budget: 20 iterations for
  Logistic Regression, 15 each for Random Forest and XGBoost (approved 2026-12-09). ROC-AUC and PR-AUC
  are recorded for every candidate as support.
- **Leakage discipline:** every learned transform (imputer, encoder, scaler) stays inside the Phase 4
  pipeline and is fitted per training fold. `RANDOM_STATE = 42` everywhere.
- **Runtime:** the final run took ~23 minutes (LR search 146 s, RF 428 s, XGB 458 s, grouped check ~63 s)
  on a machine that was less loaded than the earlier attempts.

### Why three algorithms are genuinely different

| Model | How it predicts | What it reduces | What it cannot do |
|---|---|---|---|
| Logistic Regression | one weight per encoded column, `logit(p) = w.x + b` | variance (low complexity) | additive, monotone effects only; no automatic interactions |
| Random Forest | hundreds of deep decorrelated trees, averaged | variance | axis-aligned splits and interactions; piecewise constant |
| XGBoost | shallow trees added sequentially to residuals | bias | same splits, but greedy and regularisation-sensitive |
| DummyClassifier | always predicts the training prior | nothing | the floor: F1 = 0, ROC-AUC = 0.5 |

---

## 3. Default baselines first

| Model | Configuration | CV F1 | ROC-AUC | PR-AUC | Mean fit |
|---|---|---|---|---|---|
| DummyClassifier | `strategy='prior'` | 0.0000 | 0.5000 | 0.3708 | 0.8 s |
| LogisticRegression | L2, `C=1.0` | 0.6990 ± 0.0025 | 0.8513 | 0.8287 | 1.3 s |
| RandomForest | 100 trees, `max_depth=None` | 0.8021 ± 0.0022 | 0.9264 | 0.9063 | 2.0 s |
| XGBoost | library defaults, `hist`, 100 rounds | 0.7683 ± 0.0042 | 0.9101 | 0.8852 | 1.5 s |

The untuned forest is already the strongest, and default XGBoost is clearly behind it — so XGBoost is the
model with something to prove through tuning. The dummy's exactly-zero F1 is why accuracy is not the
primary metric.

---

## 4. Tuning, and the Random Forest grid that was trimmed twice

- **Logistic Regression:** `C` log-uniform 1e-3..1e2, `class_weight` None/balanced. Best:
  `C=0.4103`, balanced, F1 **0.7138** (+1.48 pp). ROC-AUC stayed exactly 0.8513 and PR-AUC slipped
  0.8287 -> 0.8283: **a threshold shift, not a better ranking** (Decision #33 confirmed).
- **Random Forest:** the original grid included `max_depth=None` and `max_features=None/0.5`, whose
  15 candidates x 5 folds took **10,935 s (3 h 02 m)** and scored 0.8066. Decision #38 trimmed it to
  200/400 trees, depth 10/20/30, `min_samples_leaf` 1/2/5/10, `max_features='sqrt'`, class weight
  None/balanced; Decision #39 made that trimmed space final. The final run selected 200 trees, depth 30,
  leaf 1, sqrt, balanced, F1 **0.8077** — **+0.11 pp over the original grid in 428 s instead of 10,935 s**.
- **XGBoost:** rounds 200/400/800, lr 0.03-0.2, depth 3/5/7, `min_child_weight` 1/5/10, subsample and
  colsample 0.8/1.0, `reg_lambda` 1/5, `scale_pos_weight` {1, 1.7, 3}. Best: 400 rounds, depth 7,
  lr 0.2, subsample/colsample 0.8, `min_child_weight=5`, `scale_pos_weight=1.7`, `reg_lambda=1`,
  F1 **0.7920** — the largest tuning gain, +2.36 pp.

---

## 5. Default vs tuned (5-fold StratifiedKFold)

| Model | Default F1 | Tuned F1 | Gain | Tuned ROC-AUC | Tuned PR-AUC | Complexity of tuned model |
|---|---|---|---|---|---|---|
| DummyClassifier | 0.0000 | — | — | — | — | floor |
| LogisticRegression | 0.6990 | 0.7138 | +1.48 pp | 0.8513 | 0.8283 | 65 coefficients |
| RandomForest | 0.8021 | 0.8077 | +0.57 pp | 0.9282 | 0.9086 | 200 trees, depth 30, **2,641,018 leaves** |
| XGBoost | 0.7683 | 0.7920 | **+2.36 pp** | 0.9182 | 0.8953 | 400 rounds, depth 7, **25,545 leaves** |

Under stratified CV the forest is the nominal winner. **But every tuned configuration above was chosen
on these duplicate-inflated scores** — a normal fold can put identical bookings in both training and
validation. The next section is the correction.

---

## 6. The duplicate-robust check (Decision #36)

Group key = the **24 V7 feature columns only** (the target is excluded), so two bookings the model cannot
tell apart always land in the same fold.

- **Zero groups shared between train and validation in all 5 folds** (verified, not assumed).
- Validation cancellation rates: 0.3555, 0.3763, 0.3810, 0.3799, 0.3555 — a 2.55 pp spread.

| Model (tuned) | Stratified F1 | GroupKFold F1 | Drop |
|---|---|---|---|
| DummyClassifier | 0.0000 | 0.0000 | 0.0000 |
| LogisticRegression | 0.7138 | 0.7122 | -0.16 pp |
| RandomForest | 0.8077 | **0.7536** | **-5.41 pp** |
| XGBoost | 0.7920 | **0.7522** | **-3.98 pp** |

The tree models were partly memorising duplicate rows; the linear model was not. Under the honest
estimate, RandomForest 0.7536 and XGBoost 0.7522 differ by **0.14 pp** against ~1 pp fold standard
deviations — **a tie within noise**. This is the result that changes the selection.

---

## 7. Selected model: XGBoost (Decision #40), locked for Phases 6 and 7

Selection rule agreed in advance: highest CV F1, ROC-AUC/PR-AUC as support, ties resolved toward the
simpler model. Applying it to the duplicate-robust numbers:

1. RF and XGB are tied on F1 (0.7536 vs 0.7522) — the forest's stratified lead was mostly duplicate
   inflation, and RF also has the largest grouped drop (-5.41 pp).
2. **Size decides the tie:** RF's 200 trees at depth 30 hold **2,641,018 leaves**, about 100x XGBoost's
   **25,545 leaves** at depth 7. That makes the saved model and SHAP explanations/app impractical, while
   XGBoost keeps the same signal in a far smaller artifact (mean fit 6.3 s vs 11.8 s per fold).
3. Logistic Regression is simpler still, but 0.7122 is ~4 pp behind the trees on the grouped check — a
   real gap, not a tie.

**Locked configuration:** 400 rounds, depth 7, learning rate 0.2, subsample/colsample_bytree 0.8,
`min_child_weight=5`, `scale_pos_weight=1.7`, `reg_lambda=1`, `tree_method='hist'`.

**Phase 6 rule (Decision #41):** the stratified CV F1 of 0.7920 must **not** be quoted as expected
performance. Phase 6 reports grouped CV 0.7522 next to the full-test and deduplicated-test (15,337 rows)
numbers, with row counts and class balance. The test set has not been touched.

---

## 8. Decisions in this phase

| # | Decision |
|---|---|
| 36 | Add a `GroupKFold` duplicate-robust check alongside `StratifiedKFold`; group key = 24 feature columns only |
| 38 | Trim the RF search space (remove `max_depth=None` and wide `max_features`) after the 3 h 02 m original search |
| 39 | Final RF grid = the trimmed space (200/400 trees, depth 10/20/30, leaf 1/2/5/10, sqrt, None/balanced) |
| 40 | Lock XGBoost for Phases 6 and 7; grouped CV ties RF/XGB and RF's 2.64 M leaves are impractical |
| 41 | Do not quote stratified 0.7920 as expected performance; report grouped CV + full-test + deduplicated test |

---

## 9. What we deliberately did not do

- Did not score the test set, even once.
- Did not tune on the grouped folds (they are a check, not a second search).
- Did not reuse the original-grid RF number as the final comparison (Decision #39).
- Did not call model outputs probabilities: calibration is Phase 6's job.

---

## 10. The 45-second version

> "Phase 5 compared four algorithms with the same 24-feature pipeline on five stratified folds of the
> 95,366 training rows. Defaults gave 0.80 F1 for random forest, 0.77 for XGBoost and 0.70 for logistic
> regression. Tuning helped XGBoost most, reaching 0.792, and the forest reached 0.8077 — but those
> configurations were chosen on folds that let duplicate rows appear on both sides. So we repeated the
> comparison with `GroupKFold`, keeping every identical feature vector in one fold: zero groups crossed
> folds, and the forest fell to 0.7536 and XGBoost to 0.7522, while logistic regression barely moved.
> The forest's apparent lead was duplicate inflation, and its 2.64 million leaves versus XGBoost's
> 25,545 make it impractical for the saved model and SHAP app. We therefore locked XGBoost, and Phase 6
> will report the grouped 0.7522 next to the full-test and deduplicated-test numbers — not the 0.7920."

---

## 11. If the professor asks...

**"Why not just take the highest F1, Random Forest?"**
Because that 0.8077 was measured on folds where identical bookings could be in train and validation.
The duplicate-robust check gives 0.7536 for RF and 0.7522 for XGBoost — a 0.14 pp difference with ~1 pp
fold noise. Our rule breaks ties toward the simpler model, and RF is ~100x larger.

**"Is GroupKFold not just making the numbers worse?"**
It is removing an optimistic bias, not creating a pessimistic one. 6,964 training rows share their exact
feature vector with another row. A model that scores well by recognising those rows will not do that on
new bookings. The grouped number is the honest within-dataset estimate; Phase 6 adds the deduplicated
test subset as the independent confirmation.

**"Why did the RF search change twice?"**
The first grid included `max_depth=None` with `max_features=None/0.5`, which cost 10,935 s (3 h 02 m) and
scored 0.8066. We timed individual trimmed fits (13.6-31.6 s), cut the expensive corner (Decision #38),
and the team chose that trimmed space as final (Decision #39). It reproduced 0.8066 as 0.8077 in 428 s.

**"Did class weighting help?"**
For logistic regression it raised F1 from 0.6990 to 0.7138 while ROC-AUC stayed exactly 0.8513 — it
moved the cut-off, not the ranking. Both tree searches also chose `balanced` weights. The threshold
itself was fixed in Phase 6 from training-only OOF scores (Decision #42), not declared here.

**"Why is XGBoost better than the forest if the F1 difference is noise?"**
It is not claimed to be better on F1; it is chosen because it is *tied* on the honest estimate and is
far cheaper to save, explain and serve. That is a defensible engineering tie-break, and it is logged.

---

## 12. What to show in the presentation

1. The default-vs-tuned table (§5) — tuning gains, with the +2.36 pp XGB gain highlighted.
2. The GroupKFold table (§6) — the -5.41 pp / -3.98 pp drops and the near-tie at 0.7536 / 0.7522.
3. `05_default_vs_tuned.png` and `05_cv_scheme_comparison.png`.
4. The leaf counts: 2,641,018 (RF) vs 25,545 (XGB) — the application argument in one line.
