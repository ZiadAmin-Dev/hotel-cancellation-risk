# Phase 04 — Preprocessing and Feature Engineering

## 1. In one sentence (with an everyday analogy)
Phase 04 turns cleaned rows into something a model can consume, without leakage, and freezes the feature list — like defining the request schema and the serialisation layer before any service calls it.

## 2. Why this phase exists
Without a pipeline, each notebook would preprocess slightly differently and the app would not match training. Without a saved split, every phase could silently redraw different train/test rows, making comparisons meaningless. Without a measured ablation, feature choices become opinion.

## 3. Concepts you must understand first
- **X and y**, **train/test split**, **stratified**: see `02_glossary.md`.
- **pipeline / ColumnTransformer**: imputation, encoding and scaling wrapped as one object, fitted per fold on training rows only.
- **one-hot encoding** and **min_frequency**: text categories become 0/1 columns; very rare levels merge into one bucket.
- **ablation**: try variants with features removed or swapped and compare with the same folds.

## 4. What we actually did, step by step
1. Defined **y = `is_canceled`** and **X = booking-time columns only**. Started from 26 features (18 numeric + 8 categorical). Five forbidden columns still present in the cleaned file are excluded **and blocked by `assert_no_forbidden()`** inside `get_xy()` — a running assertion, not a comment.
2. Split stratified 80/20 with `RANDOM_STATE = 42`: **95,366 train / 23,842 test**, both **37.08%** cancelled. Saved to `data/processed/split_indices.csv` so later phases reuse identical rows. Checked disjoint and exhaustive.
3. Built the pipeline (`src/pipeline.py`): median imputation for numeric, most-frequent for categorical, `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)`, and `StandardScaler` **only** for LogisticRegression (Decision #6). `min_frequency=0.001` affects only three junk levels (`market_segment=Undefined` 2 rows, `distribution_channel=Undefined` 5, `reserved_room_type=L` 6); a 1% threshold would have merged 9 informative levels including `deposit_type=Refundable` (162 rows).
4. Created five engineered features (`src/features.py`): `has_previous_cancellation`, `arrival_weekday`, `total_nights`, `total_guests`, `has_children`. Rejected `is_weekend_arrival` before implementation (37.34% vs 36.35%).
5. Ran a 9-variant × 2-model ablation with identical folds. V0 base RF F1 0.8013; V3 with totals swap 0.8025; V7 (V3 minus `distribution_channel`) **0.8021** with best ROC-AUC **0.9264** and PR-AUC **0.9063**. Fold std was 0.0022–0.0036, so the 0.04 pp gap between V3 and V7 is noise. LogisticRegression was flat at 0.6978–0.7003 across all variants.
6. Locked **V7 = 24 features** (16 numeric + 8 categorical), expanding to **65 model columns** (16 numeric + 49 one-hot).
7. Measured duplicate overlap: **8,505 of 23,842 test rows (35.67%)** have an exact train copy on the Phase 4 key (26 base + 5 engineered features + target). Decision #37 was later corrected: the primary deduplicated subset uses the 24 V7 features and has 15,315 rows; 15,337 belongs to the older key.

Side checks: capping ADR at train p99 (252.0) moved LR F1 0.6990 -> 0.6994 with ROC/PR-AUC unchanged, so it was rejected (Decision #32). `class_weight='balanced'` raised LR F1 0.6990 -> 0.7139 with ROC-AUC unchanged at 0.8513 — a threshold shift, not a better ranking (Decision #33).

## 5. Decisions made in this phase
- **#28** Start from 26 booking-time columns; forbidden list enforced by `assert_no_forbidden`.
- **#29** Five engineered features created; `is_weekend_arrival` rejected.
- **#30** Stratified 80/20 split, seed 42, indices saved.
- **#31** Median / most-frequent imputation, `min_frequency=0.001`, scaling only for LR.
- **#32** ADR kept raw after the p99 test.
- **#33** No fixed class weights or resampling; treated as tuning questions.
- **#34** Final feature set V7, 24 features; rejected V3 (higher literal F1 but worse on noise), rejected dropping date fields (cost 0.5–0.8 pp RF F1).
- **#35** Duplicate overlap measured and split kept.

## 6. Traps and examiner questions
**"Why V7 when V3 scored 0.8025?"** Gap of 0.04 pp is far below the 0.22 pp fold noise; V7 leads ROC-AUC and PR-AUC and has one feature fewer.
**"Is `min_frequency` leakage?"** No — the encoder is inside the pipeline and refitted per training fold.
**"Why is `country` still out?"** Decision #27; high cardinality and uncertain timing.
**"Why scale only the linear model?"** Trees split on thresholds and are invariant to monotone scaling; scaling them adds cost for zero benefit.
**"Why save split indices?"** So every later phase uses the same rows; otherwise comparisons are meaningless.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `notebooks/04_preprocessing_and_features.ipynb` | Markdown A–H first; sections D (split), E (pipeline), F (ablation table) | pandas details | 12 min |
| `src/features.py` | `FEATURE_SETS`, `V7_*`, `add_engineered_features`, `get_xy`, `assert_no_forbidden` | Variant lists V0–V8 beyond V7 | 5 min |
| `src/pipeline.py` | `build_preprocessor`, `build_model_pipeline`, `QuantileClipper` (unused) | Docstrings only | 4 min |
| `reports/figures/04_feature_variants_cv.png` | Nine variants, two models | — | 1 min |
| `data/processed/split_indices.csv` | Column names and row counts | Individual rows | 2 min |
| `docs/03_decisions_log.md` rows 28–35 | Exact alternatives rejected | — | 3 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** cleaned CSV and `split_indices.csv` exist (notebook 02 and 04 have been run); model artifact saved.
```powershell
.venv\Scripts\python.exe -c "import sys,pathlib,joblib,pandas as pd; sys.path.insert(0,'.'); from src.features import FEATURE_SETS,FINAL_FEATURE_SET,add_engineered_features,get_xy; d=add_engineered_features(pd.read_csv('data/processed/hotel_bookings_clean.csv')); s=pd.read_csv('data/processed/split_indices.csv'); tr=s.loc[s.split=='train','row_index'].to_numpy(); te=s.loc[s.split=='test','row_index'].to_numpy(); print('train',len(tr),'test',len(te)); n,c=FEATURE_SETS[FINAL_FEATURE_SET]; X,_=get_xy(d.loc[tr],n,c); p=joblib.load('models/hotel_cancel_pipeline.joblib'); print('features',X.shape[1],'encoded',p.named_steps['preprocess'].transform(X.head(1)).shape[1])"
```
Expected: `train 95366 test 23842`, then `features 24 encoded 65`. Read-only.

## 9. Self-test
1. What are X and y?
2. Give the train/test sizes and their cancellation rate.
3. Why is `assert_no_forbidden` worth mentioning in the viva?
4. What does `min_frequency=0.001` do, and why not 0.01?
5. Name the five engineered features and one rejected candidate.
6. What is ablation, and what did V7 prove?
7. How many model columns do 24 features become, and why?

## Answers
1. y = `is_canceled`; X = 24 booking-time features from V7.
2. 95,366 / 23,842; both 37.08% cancelled.
3. It enforces the leakage rule in code, so a banned column stops execution.
4. Merges levels below 0.1%; 0.01 would merge 9 informative levels including `Refundable`.
5. `has_previous_cancellation`, `arrival_weekday`, `total_nights`, `total_guests`, `has_children`; rejected `is_weekend_arrival`.
6. Comparing measured variants; V7 tied the best F1 within noise and led ROC-AUC/PR-AUC.
7. 65 columns: 16 numeric plus 49 one-hot columns.

## 10. Explain it in 2 minutes
> "Phase 04 froze the modeling input. X is booking-time features, y is `is_canceled`, and forbidden columns are blocked by an assertion in the code. We saved a stratified 80/20 split — 95,366 training and 23,842 test rows, both 37.08% cancelled — so every later phase reuses the same rows. Preprocessing lives in a pipeline: median imputation for numbers, most-frequent for categories, one-hot encoding with a 0.1% merge threshold, and scaling only for logistic regression. We then ran nine feature-set variants with the same folds. Logistic regression was flat around 0.70; random forest gained from replacing night and guest components with totals and lost 0.5 to 0.8 points when date fields were removed. We chose V7 with 24 features because its tiny F1 gap to V3 was below fold noise and it led on ROC-AUC and PR-AUC. We also measured that a third of test rows have a train duplicate, which matters later."
