# Phase 6 — Evaluation, Error Analysis & Reliability

**Notebook:** `notebooks/06_evaluation.ipynb` (executed top to bottom, 29 cells)
**Source of evidence:** `reports/figures/06_*.png` (4 figures), report §7–§8
**Selected model:** XGBoost, locked in Phase 5 (Decision #40)
**Status:** complete 2026-12-10

---

## 1. What this phase is for

Phase 5 chose the model on training data only. Phase 6 finally uses the held-out test set — **once** — and
answers three questions: how well the model really works, where it fails, and whether its scores can be
called probabilities. The team's checklist: classification metrics, error analysis, a reliability check,
and a single evaluation with the untouched test set.

The hard rule is that the test set must not influence any choice. So the decision threshold was fixed
before the test set was scored, and every test number afterwards reuses the same single `predict_proba`
array.

---

## 2. Threshold from training data only (Decision #42)

We rebuilt out-of-fold risk scores on the 95,366 training rows with `GroupKFold` — the same duplicate-safe
scheme as Phase 5. Zero duplicate groups crossed any fold; validation cancel rates spanned 0.3555–0.3810.
OOF ROC-AUC was 0.8889 and PR-AUC 0.8616.

| Quantity | Value |
|---|---|
| F1-maximising threshold | **0.499975** |
| OOF F1 at chosen threshold | 0.752563 |
| OOF F1 at 0.5 | 0.752528 |
| OOF precision / recall | 0.7547 / 0.7505 |

The optimum is effectively the library default 0.5: the F1 difference is **0.000035**. We therefore log
**0.5** as the decision, noting it was computed as 0.499975. Because the two thresholds are numerically
the same, the 0.5 and "chosen" columns in every test table are identical. `06_threshold_tradeoff.png`
shows precision falling and recall rising as the threshold drops, with the F1 peak at the default.

---

## 3. One scoring pass, three honest numbers

The locked pipeline was fitted once on all training rows and produced 23,842 test risk scores in a single
call. Every metric, confusion matrix, error table and calibration bin below reuses that array.

| Evidence | F1 (canceled) | What it means |
|---|---|---|
| Random-split test, 23,842 rows | **0.8012** | Held-out score, but ~36% of rows have a train copy and Non Refund is near-deterministic |
| Grouped CV (Phase 5) | **0.7522** | Duplicate-robust estimate within the training data |
| V7-deduplicated test, 15,315 rows | **0.6348** | Test bookings with no exact copy in train — primary dedup key |
| Continuity: Phase-4-key dedup, 15,337 rows | 0.6349 | Same calculation with the older 31-feature key |

**Do not present 0.80 as expected performance.** Realistic performance on genuinely unseen bookings lies
between the last two — roughly **0.63–0.75**. The drop is not only a class-balance effect: the deduplicated
subsets have 27.24% canceled versus 37.08% on the full test, yet ROC-AUC still falls from 0.9237 to 0.8432.

Full test (both thresholds): accuracy 0.8509, precision 0.7926, recall 0.8100, F1 0.8012, ROC-AUC 0.9237,
PR-AUC 0.8999; TN 13,128 / FP 1,874 / FN 1,680 / TP 7,160.
V7-deduplicated test: accuracy 0.7972, precision 0.6230, recall 0.6472, F1 0.6348, ROC-AUC 0.8432,
PR-AUC 0.6888; TN 9,509 / FP 1,634 / FN 1,472 / TP 2,700.

### The dedup definition that had to be corrected (Decision #37)

Decision #37 said "24 V7 features + target → 15,337 rows", but the Phase 4 code that actually produced
15,337 used **26 base + 5 engineered features + target**. Both keys were measured in Phase 6:

- **Primary (V7 key):** 24 model features + target → **15,315 rows**, 8,527 duplicates removed,
  27.24% canceled. This matches the Phase 5 `GroupKFold` group key and is the model's own view.
- **Continuity (Phase 4 key):** 31 features + target → **15,337 rows**, 8,505 removed, same class balance.

The metrics differ by 0.0001 F1, so no conclusion changes; the decision wording was corrected in the log.

---

## 4. Error analysis and the Non Refund sensitivity

Rates below are conditional within the segment: FP rate among actually-not-canceled bookings, FN rate
among actually-canceled bookings.

| Segment | n | Cancel rate | FP | FN | FP rate | FN rate |
|---|---|---|---|---|---|---|
| No Deposit | 20,892 | 28.38% | 1,873 | 1,676 | 12.52% | 28.26% |
| Non Refund | 2,919 | 99.45% | 1 | 3 | 6.25% | 0.10% |
| Lead 0-7 days | 3,916 | 9.24% | 73 | 230 | 2.05% | **63.54%** |
| Lead 181+ days | 5,023 | 57.24% | 315 | 205 | 14.66% | 7.13% |
| City Hotel | 15,731 | 42.40% | 1,231 | 1,121 | 13.59% | 16.81% |
| Resort Hotel | 8,111 | 26.75% | 643 | 559 | 10.82% | **25.76%** |

Errors live in **No Deposit** bookings and at **short lead times**: the model misses 63.5% of 0-7 day
cancellations. Resort Hotel has the higher FN rate. The deduplicated subsets keep the rarer, non-repeated
profiles and are a sanity check, not the production mix.

**Sensitivity (same scores, no refit).** Non Refund is 99.45% canceled in this data — a dataset quirk,
**not a business rule**. Removing it drops full-test F1 from 0.8012 to **0.7059** (20,923 rows, ROC-AUC
0.8867) but moves the V7-deduplicated F1 only from 0.6348 to **0.6316** (15,261 rows, ROC-AUC 0.8420).
About 9.5 pp of the headline score comes from that one category. **The app must warn staff about it.**

---

## 5. Reliability — risk scores, not probabilities

Brier score **0.1063**. Middle-range risk scores overstate cancellation by 3.8–9.7 pp (mean score 0.3736
→ observed 0.2785; 0.5608 → 0.4639). That is expected from `scale_pos_weight=1.7`, tuned in Phase 5 to
favour recall: it deliberately shifts the decision function. Calibration was assessed only — no calibrator
was fitted and the pipeline is unchanged. Outputs must be labelled **risk scores, not probabilities**
until a separately approved calibration step justifies otherwise. See `06_calibration_curve.png`.

---

## 6. Time-shift robustness — separate experiment

The data confirms the seasonal confound: 2015 covers months 7–12, 2016 months 1–12, 2017 only months 1–8.
Using training-split rows only (so the held-out test set is still scored once), we trained on 2015–2016
(62,882 rows) and evaluated on 2017 (32,484 rows) with the locked configuration: ROC-AUC 0.8249,
PR-AUC 0.7862, F1 0.6740 at both thresholds. That is 12.7 pp below the full-test F1, but the year windows
cover different seasons, so the drop must not be read as pure time drift.

---

## 7. Decisions in this phase

| # | Decision |
|---|---|
| 37 | Wording corrected: V7 key (15,315) is primary; Phase 4's 31-feature key (15,337) is a continuity row |
| 41 | Do not quote stratified CV 0.7920 as expected performance |
| 42 | Threshold 0.5 (computed 0.499975) from GroupKFold OOF scores before test scoring |
| 43 | Report three numbers (0.8012 / 0.7522 / 0.6348); Non Refund is a quirk and the app must warn; risk scores not probabilities |

---

## 8. What we deliberately did not do

- Did not score the test set more than once, and did not use it to choose the threshold or model.
- Did not fit a calibrator or change the pipeline because of the calibration diagnostic.
- Did not use the near-deterministic Non Refund group as a business rule.
- Did not present the 0.80 full-test F1 as expected real-world performance.

---

## 9. The 45-second version

> "Phase 6 scored the locked XGBoost once on the 23,842 held-out rows. The threshold came from training-only
> grouped out-of-fold scores and turned out to be essentially 0.5. The full test F1 is 0.8012, but I will not
> quote that alone: duplicate-robust grouped CV is 0.7522 and the deduplicated test is 0.6348, so realistic
> performance on new bookings is probably 0.63–0.75. Non Refund is 99.45% canceled — a data quirk, not a
> business rule — and removing it costs the headline 9.5 pp but the deduplicated score almost nothing.
> Errors concentrate in No Deposit and short-lead bookings: 63.5% of 0–7 day cancellations are missed, and
> Resort Hotel misses more than City Hotel. Calibration gaps reach 9.7 pp because `scale_pos_weight=1.7`
> shifts the scores, so the app will show a risk score, not a probability."

---

## 10. If the professor asks...

**"Which number should we put in the presentation?"**
All three, side by side: test 0.8012, grouped CV 0.7522, deduplicated test 0.6348. Quoting only the first
would overstate performance because a third of test rows have a train copy and Non Refund is nearly
deterministic. Realistic performance on unseen bookings is between the last two.

**"Why is the chosen threshold just 0.5?"**
It was optimised on training-only grouped OOF scores, not guessed. The F1 surface peaks at 0.499975 —
0.000035 above the value at 0.5 — so the library default is already the honest optimum here.

**"Why did the dedup row count change from 15,337?"**
The old number came from Phase 4 code that matched on 31 features, not the 24 V7 columns the decision
claimed. We measured both: 15,315 with the V7 key (primary, consistent with the model and the group CV) and
15,337 with the old key. F1 differs by 0.0001, so the conclusion is unchanged; the decision wording was fixed.

**"Is Non Refund a real business signal?"**
It is a dataset quirk: 99.45% of those bookings are canceled and the model misses only 3 of 2,916. It is not
a rule to apply to new hotels. The app must warn staff so nobody treats it as a universal fact.

**"Can we call the output a probability?"**
No. `scale_pos_weight=1.7` shifts the decision function; mid-range scores overstate cancellation by up to
9.7 pp. Brier is 0.1063. We assessed calibration but did not fit a calibrator, so it stays a risk score.

**"Does the 2017 drop prove time drift?"**
No. 2017 contains only January–August and 2015 only July–December, so season and time are confounded. It is
a robustness flag, not a pure drift estimate.

---

## 11. What to show in the presentation

1. The three-number table (§3) — the core honesty message.
2. `06_threshold_tradeoff.png` — the threshold was chosen, not assumed.
3. `06_error_by_deposit.png` — Non Refund versus No Deposit error rates.
4. `06_calibration_curve.png` — why the output is a risk score.
5. `06_confusion_matrices.png` — full versus deduplicated, at both thresholds.
