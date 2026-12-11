# Phase 06 — Evaluation, Error Analysis and Reliability

## 1. In one sentence (with an everyday analogy)
Phase 06 scores the locked model once on the untouched test set and reports where it fails — like running one final production smoke test after freezing the build, not repeatedly tweaking against production traffic.

## 2. Why this phase exists
A high random-split score can be an artefact of duplicates and of a near-deterministic category. Without error analysis and calibration we would not know who gets hurt by the model or whether its score can be called a probability.

## 3. Concepts you must understand first
- **threshold**, **precision / recall / F1**, **confusion matrix**, **calibration / Brier score**: see `02_glossary.md`.
- **OOF (out-of-fold) predictions**: predictions for training rows made by models that did not train on those rows.
- **dedup subset**: test rows with no exact train copy; the V7 key gives 15,315 rows.

## 4. What we actually did, step by step
1. Fixed the threshold **before** scoring the test set: `GroupKFold` OOF scores on training rows (zero groups crossed), F1-optimal threshold **0.499975**, logged as **0.5** (Decision #42). OOF F1 0.752563 vs 0.752528 at 0.5 — effectively identical. OOF precision 0.7547, recall 0.7505.
2. Scored the test set **once** with the locked pipeline and reused that score array for every metric. Full test: accuracy **0.8509**, precision **0.7926**, recall **0.8100**, F1 **0.8012**, ROC-AUC **0.9237**, PR-AUC **0.8999**; confusion matrix TN 13,128 / FP 1,874 / FN 1,680 / TP 7,160.
3. Deduplicated test (V7 key, 15,315 rows, 27.24% cancelled): F1 **0.6348**, ROC-AUC **0.8432**, PR-AUC **0.6888**. Continuity row using the older 31-feature key (15,337 rows): F1 **0.6349**.
4. Reported three numbers together, in this order: deduplicated test **0.6348**, grouped CV **0.7522**, random-split test **0.8012** labelled "optimistic, inflated by duplicate bookings" (Decision #43). Realistic unseen-bookings performance lies between the first two.
5. Error analysis at the chosen threshold: No Deposit n=20,892, cancel rate 28.38%, FP rate 12.52%, FN rate 28.26%; Non Refund n=2,919, cancel rate 99.45%, only 3 FN and 1 FP; lead 0–7 days n=3,916, **63.54%** of cancellations missed; lead 181+ days FN rate 7.13%; City Hotel FN rate 16.81% vs Resort Hotel **25.76%**.
6. Non Refund sensitivity without refit: removing it drops full-test F1 0.8012 -> **0.7059** but moves deduplicated F1 only 0.6348 -> **0.6316**. The headline is propped up by that quirk.
7. Reliability: Brier **0.1063**; mid-range risk scores overstate cancellation by 3.8–9.7 pp. `scale_pos_weight=1.7` shifts the margin, so outputs are **risk scores, not probabilities** (Decision #43). No calibrator was fitted.
8. Separate time-shift experiment on training rows only: train 2015–2016 (62,882 rows), test 2017 (32,484 rows): ROC-AUC 0.8249, PR-AUC 0.7862, F1 **0.6740**. Seasonal confound: 2015 covers months 7–12, 2017 only 1–8, so this is a robustness flag, not pure drift.

## 5. Decisions made in this phase
- **#37** (wording corrected): V7 deduplicated subset is primary (15,315); 15,337 is a continuity row.
- **#41** Do not quote stratified CV 0.7920 as expected performance.
- **#42** Threshold 0.5, computed as 0.499975 from training-only OOF.
- **#43** Report three numbers together; Non Refund is a quirk and the app must warn; scores are risk scores.

## 6. Traps and examiner questions
**"Which number goes in the presentation?"** All three, side by side, in the honest order. Quoting 0.80 alone overstates performance.
**"Why is the chosen threshold 0.5?"** It was optimised on training-only OOF; the peak was 0.499975, 0.000035 above the value at 0.5.
**"Why is deduplicated F1 so much lower?"** Partly the lower cancellation rate (27.24%), but ROC-AUC also drops 0.9237 -> 0.8432, so ranking on unique bookings is genuinely weaker.
**"Can we call the output a probability?"** No. Brier 0.1063 and calibration gaps up to 9.7 pp; `scale_pos_weight=1.7` shifts scores by design.
**"Does the 2017 drop prove time drift?"** No — 2017 covers only January–August and 2015 only July–December.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `notebooks/06_evaluation.ipynb` | Markdown A–G; B threshold trade-off, C test table, D errors, E calibration, F time shift | Widget/plot setup | 12 min |
| `reports/figures/06_threshold_tradeoff.png` | Precision/recall/F1 vs threshold | — | 1 min |
| `reports/figures/06_confusion_matrices.png` | Full vs dedup, both thresholds | — | 1 min |
| `reports/figures/06_error_by_deposit.png` | FP/FN rates by deposit type | — | 1 min |
| `docs/05_final_report.md` sections 7–8 | All numbers in text | — | 5 min |
| `docs/03_decisions_log.md` rows 41–43 | Exact wording of the honesty rules | — | 3 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** cleaned CSV, `split_indices.csv`, and the saved model artifact exist.
```powershell
.venv\Scripts\python.exe -c "import sys,joblib,pandas as pd; sys.path.insert(0,'.'); from sklearn.metrics import confusion_matrix; from src.features import FEATURE_SETS,FINAL_FEATURE_SET,add_engineered_features,get_xy; d=add_engineered_features(pd.read_csv('data/processed/hotel_bookings_clean.csv')); s=pd.read_csv('data/processed/split_indices.csv'); te=s.loc[s.split=='test','row_index'].to_numpy(); n,c=FEATURE_SETS[FINAL_FEATURE_SET]; X,y=get_xy(d.loc[te],n,c); p=joblib.load('models/hotel_cancel_pipeline.joblib'); sc=p.predict_proba(X)[:,1]; print(confusion_matrix(y,(sc>=0.5).astype(int),labels=[0,1]).ravel().tolist())"
```
Expected: `[13128, 1874, 1680, 7160]`. This recomputes metrics but does not select or change anything. Read-only.

## 9. Self-test
1. Where did the threshold come from?
2. Give the three F1 numbers in the required order.
3. What share of test rows lack a train copy under the V7 key?
4. Which segment has the highest false-negative rate?
5. What happens to full-test F1 when Non Refund is removed?
6. What is the Brier score, and what does it imply about wording?
7. Why must the 2017 drop not be over-interpreted?

## Answers
1. Training-only `GroupKFold` OOF scores; optimum 0.499975, logged as 0.5.
2. Dedup test 0.6348, grouped CV 0.7522, random-split test 0.8012.
3. 15,315 of 23,842 rows; 27.24% cancelled.
4. Short lead 0–7 days: 63.54% of cancellations missed.
5. It falls from 0.8012 to 0.7059.
6. 0.1063; scores are risk scores, not probabilities.
7. Months differ (2015 Jul–Dec, 2017 Jan–Aug), so season is confounded with time.

## 10. Explain it in 2 minutes
> "Phase 06 fixed the threshold from training-only grouped out-of-fold scores — it came out at 0.499975, effectively 0.5 — and then scored the test set exactly once. The full test F1 is 0.8012, but I never quote that alone: grouped CV is 0.7522 and the deduplicated test is 0.6348, and realistic performance on new bookings is between the last two. Errors concentrate in No Deposit bookings and short lead times: we miss 63.5% of cancellations within seven days, and Resort Hotel has a higher false-negative rate. Non Refund is 99.45% cancelled and removing it costs the headline 9.5 points but almost nothing deduplicated — it is a quirk, not a rule. Calibration gaps reach 9.7 points, so the output is a risk score, not a probability. The 2017 check is a robustness flag with a seasonal confound, not proof of drift."
