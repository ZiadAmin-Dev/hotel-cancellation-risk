# Phase 05 — Build and Train Models

## 1. In one sentence (with an everyday analogy)
Phase 05 compares four genuinely different algorithms fairly and picks one on cross-validation evidence — like a bake-off between services with the same request schema and the same test harness, not three spellings of the same implementation.

## 2. Why this phase exists
A single model could be lucky. Baselines tell us how much the algorithm adds; tuning tells us what configuration adds; duplicate-robust validation tells us whether the lead came from memorising repeated rows. The test set is still untouched.

## 3. Concepts you must understand first
- **baseline / DummyClassifier**, **hyperparameter / RandomizedSearchCV**, **cross-validation**: see `02_glossary.md`.
- **bagging vs boosting**: RandomForest averages independent trees; XGBoost adds trees that correct previous errors.
- **paired comparison**: same folds, same features, same pipeline for every model.

## 4. What we actually did, step by step
1. Used one `StratifiedKFold(5, shuffle=True, random_state=42)` on the 95,366 training rows; validation folds ~19,073 rows.
2. Justified three different families: LogisticRegression (linear, readable), RandomForest (bagging, variance reduction), XGBoost (boosting, bias reduction), plus DummyClassifier as the floor.
3. Measured defaults first: Dummy F1 **0.0000**, ROC-AUC 0.5000; LR F1 **0.6990 ± 0.0025**, ROC-AUC 0.8513; RF F1 **0.8021 ± 0.0022**, ROC-AUC 0.9264; XGBoost F1 **0.7683 ± 0.0042**, ROC-AUC 0.9101.
4. Tuned with `RandomizedSearchCV` ranked by F1: 20 iterations for LR, 15 each for RF and XGBoost. Results: LR `C=0.4103`, `class_weight='balanced'`, F1 **0.7138** (ROC-AUC unchanged at 0.8513, PR-AUC 0.8287 -> 0.8283 — a threshold shift, Decision #33). RF tuned **0.8077** with 200 trees, depth 30, `max_features='sqrt'`, `balanced`; search 428 s. XGBoost tuned **0.7920** with 400 rounds, depth 7, lr 0.2, subsample/colsample 0.8, `min_child_weight=5`, `scale_pos_weight=1.7`; search 458 s.
5. The first RF search used an expensive grid (`max_depth=None`, `max_features=0.5/None`) and took **10,935 s (3 h 02 m)** for 15 candidates × 5 folds, scoring 0.8066. Decision #38 trimmed the space; Decision #39 made the trimmed space final. It reproduced 0.8066 as **0.8077** in 428 s — a +0.11 pp change.
6. Duplicate-robust check with `GroupKFold(5)` (Decision #36): zero groups crossed folds. F1 fell: RF 0.8077 -> **0.7536** (−5.41 pp), XGBoost 0.7920 -> **0.7522** (−3.98 pp), LR 0.7138 -> 0.7122 (−0.16 pp). Tree models were memorising duplicates; the linear model was not.
7. Selection rule: highest CV F1, ROC/PR-AUC as support, ties toward the simpler model. Under grouped CV RF and XGB are separated by **0.14 pp** with ~1 pp fold std — a tie. RF's 200 trees at depth 30 hold **2,641,018 leaves** versus XGBoost's **25,545** at depth 7, and fit 11.8 s vs 6.3 s per fold. **XGBoost was locked** for Phases 6 and 7 (Decision #40). Test set still untouched.

## 5. Decisions made in this phase
- **#36** Add the duplicate-robust `GroupKFold` check with the 24 V7 features as group key.
- **#38** Trim the RF search space after the 3 h 02 m run; rejected keeping the expensive grid.
- **#39** Final RF grid = trimmed space; the 0.8066 original-grid number stays as history only.
- **#40** Lock XGBoost. Rejected RandomForest (nominal F1 leader but ~100× the leaves and largest grouped drop) and LogisticRegression (~4 pp behind on grouped CV).

## 6. Traps and examiner questions
**"Why not just take the highest F1, RandomForest?"** That 0.8077 was measured on folds where duplicates appear on both sides. The honest grouped numbers are 0.7536 vs 0.7522 — noise.
**"Why change the RF grid twice?"** The original grid held the most expensive corner of RF and cost 3 h 02 m; trimmed fits were timed at 13.6–31.6 s each, so the final notebook runs in about 23 minutes.
**"Did class weighting help?"** For LR it raised F1 from 0.6990 to 0.7138 while ROC-AUC stayed exactly 0.8513 — it moved the cut-off. Both tree searches also chose `balanced`.
**"Is XGBoost better than the forest?"** Not claimed on F1; it is tied and much cheaper to save, explain and serve.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `src/modeling.py` | `make_estimator`, `build_pipeline`, `evaluate_cv`, `param_grid`, `randomized_search`, `grouped_fold_report` | `_max_xgb_tree_depth` helper | 6 min |
| `notebooks/05_modeling.ipynb` | Markdown B–I; sections C baselines, G default-vs-tuned, H GroupKFold, I selection | Search setup code | 12 min |
| `reports/05_model_comparison.csv` | 7 stratified rows + 4 grouped rows; `search_best_params` column | Complexity JSON | 3 min |
| `reports/figures/05_*.png` | Two comparison charts | — | 2 min |
| `docs/03_decisions_log.md` rows 36–40 | Why the grid changed and why XGBoost | — | 3 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisite:** `reports/05_model_comparison.csv` exists (it is tracked).
```powershell
.venv\Scripts\python.exe -c "import pandas as pd; r=pd.read_csv('reports/05_model_comparison.csv'); s=r[(r.model=='XGBoost') & (r.cv_scheme.isin(['StratifiedKFold','GroupKFold']))]; print(s[['stage','cv_scheme','f1_mean','f1_std']].round(4).to_string(index=False))"
```
Expected rows: baseline / StratifiedKFold **0.7683 ± 0.0042**, tuned / StratifiedKFold **0.7920 ± 0.0054**, groupkfold / GroupKFold **0.7522 ± 0.0097**. Read-only.

## 9. Self-test
1. Name the four models and why the three real ones are meaningfully different.
2. Give the default F1 of RF and XGBoost.
3. What did tuning buy for each family?
4. Why was the RF grid trimmed?
5. What did `GroupKFold` show?
6. Why was XGBoost chosen over RF?
7. Was the test set used in this phase?

## Answers
1. Dummy floor, LR linear, RF bagging, XGBoost boosting; they fail differently.
2. RF 0.8021, XGBoost 0.7683.
3. LR +1.48 pp (threshold only), RF +0.57 pp, XGBoost +2.36 pp.
4. Original grid cost 10,935 s; trimmed reproduced the score in 428 s.
5. Tree scores dropped 4–5 pp; RF and XGB became a tie within noise.
6. Tied on honest F1; RF has ~100× more leaves and a larger grouped drop.
7. No — only training rows and CV.

## 10. Explain it in 2 minutes
> "Phase 05 compared four models with the same pipeline and the same five folds on training rows only. Defaults gave 0.80 F1 for random forest, 0.77 for XGBoost and 0.70 for logistic regression. Tuning helped XGBoost most, reaching 0.792, and the forest reached 0.8077 — but those configurations were chosen on folds that let duplicate rows appear on both sides. We repeated the comparison with groups keeping identical rows together: zero groups crossed folds, and the forest fell to 0.7536 and XGBoost to 0.7522, while logistic regression barely moved. The forest's lead was duplicate inflation, and its 2.64 million leaves versus XGBoost's 25,545 make it impractical for the saved model and the app. We locked XGBoost. The test set was not touched."
