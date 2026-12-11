# Reading and Using Our Figures in the Presentation

All figures live in `reports/figures/`. There are **30** PNG files. They are evidence, not decoration: each one exists to support one claim. This guide says what each figure shows, which exact numbers to say out loud, and what not to claim from it.

## 1. How to read any figure in four steps
1. **Title and setup** — say what was measured and on which rows (training or test, full or deduplicated).
2. **Axes** — say what is on X and Y, and the unit (F1, cancellation rate %, mean |SHAP| in log-odds).
3. **Point at one thing** — one number or one gap. Do not narrate every bar.
4. **Caveat** — say what the figure does *not* prove (association, not causation; rounded labels; duplicates).

A 20-second version: *"This is [title]. X is [...], Y is [...]. The key number is [...]. It supports [claim], but it does not show [caveat]."*

**Rounding warning:** `01_target_balance.png` labels the classes **63.0% / 37.0%**. The exact values in the notebook are **62.96% / 37.04%**. In the viva, quote the exact numbers; the chart is rounded to one decimal.

## 2. The six figures worth putting in a short presentation
| Figure | Claim it supports |
|---|---|
| `01_target_balance.png` | 37% cancelled — mild imbalance, so no SMOTE. |
| `03_lead_time_vs_cancel.png` | Lead time is the strongest, monotone signal. |
| `03_deposit_type_vs_cancel.png` | Non Refund is a dataset artefact, not a rule. |
| `05_cv_scheme_comparison.png` | Grouping duplicates exposes the inflated scores. |
| `06_confusion_matrices.png` | Full test vs deduplicated test, same model. |
| `07_global_bar.png` | What the model uses — with the Non Refund caveat. |

Use at most one or two figures per slide. Put the file name in speaker notes so you can find it if asked.

## 3. Full inventory by phase

### Phase 01 — one figure
| File | What it shows | Say this | Do not say |
|---|---|---|---|
| `01_target_balance.png` | Two bars: Not canceled 75,166 and Canceled 44,224, with counts and rounded percentages. Y = number of bookings. | "37.04% cancelled — a mild imbalance." | "The classes are 63/37 exactly" (that is the rounded label). |

### Phase 03 — 13 figures
| File | What it shows | Exact numbers / claim |
|---|---|---|
| `03_numeric_distributions.png` | Histograms of numeric features; skew and zero-inflation. | Motivated defensive imputation and the decision to test log/capping later. |
| `03_numeric_boxplots.png` | Boxplots of numeric spread and extremes. | Visual evidence for the ADR outlier investigation. |
| `03_categorical_counts.png` | Category sizes, especially `deposit_type`. | No Deposit 104,460; Non Refund 14,586; Refundable 162. |
| `03_lead_time_vs_cancel.png` | Two panels. Left: cancellation rate by lead-time band with a dashed overall-rate line. Right: lead-time distributions by outcome, clipped at p99. | 0–7d **9.60%**, 8–30 **27.89%**, 31–90 **37.73%**, 91–180 **44.74%**, 181–365 **55.46%**, 366+ **67.65%**. The right panel is a distribution, not a rate. |
| `03_deposit_type_vs_cancel.png` | Cancellation rate by `deposit_type`, dashed overall rate ~37%, with n labels. | No Deposit **28.40%** (n=104,460), Non Refund **99.36%** (n=14,586), Refundable **22.22%** (n=162). Say *artefact*, never *causes cancellation*. |
| `03_hotel_market_channel_vs_cancel.png` | Hotel, market segment and channel vs cancellation. | These signals overlap; `distribution_channel` became redundant in Phase 04. |
| `03_guest_history_vs_cancel.png` | Repeated-guest and previous-cancellation bars. | Repeated **14.65%** (n=3,754) vs 37.81%; 1 previous cancellation **94.44%** vs 0 at 33.94%. |
| `03_requests_parking_adr_vs_cancel.png` | Special requests, parking and ADR vs cancellation. | 0 requests **47.77%** vs 5 requests **5.00%**; 0 parking spaces 39.53%. |
| `03_agent_company_vs_cancel.png` | Presence of agent / company vs cancellation. | Agent **41.31%** vs 10.32%; company 9.04% vs 38.76%. Supports the presence flags from Phase 02. |
| `03_time_shift_year_month.png` | Cancellation by year and year-month. | 2015 **37.06%**, 2016 **35.89%**, 2017 **38.74%**. Justifies keeping date fields and the time check. |
| `03_country_investigation.png` | Country distribution and cancellation by country. | 177 levels, PRT 40,684 rows; still excluded (Decision #27). |
| `03_correlation_heatmap.png` | Correlation between numeric features and with target. | Structural redundancy found; VIF max ≈1.68 (`has_company`). |
| `03_scatter_lead_time_adr.png` | Lead time vs ADR, coloured by outcome. | Association only; ADR has no clean monotone effect. |

### Phase 04 — three figures
| File | What it shows | Exact numbers / claim |
|---|---|---|
| `04_engineered_features_vs_target.png` | Engineered features vs cancellation. | `has_previous_cancellation` 91.68% vs 33.94%; `arrival_weekday` spans 32.31%–41.22%; `has_children` 34.92% vs 37.26% — rejected. |
| `04_feature_variants_cv.png` | Nine feature variants × two models. Blue = LogisticRegression, green = RandomForest. Y = CV F1, error bars = fold std. | LR flat ~0.70; RF around 0.80. V3 0.8025 vs V7 0.8021 — inside 0.22 pp fold noise, so V7 chosen on ROC-AUC/PR-AUC. Point at the error bars. |
| `04_rare_category_share.png` | Share of rare category levels. | Justifies `min_frequency=0.001`: only three junk levels below 0.1%. |

### Phase 05 — two figures
| File | What it shows | Exact numbers / claim |
|---|---|---|
| `05_default_vs_tuned.png` | Four models, default vs tuned F1 with fold error bars. | Dummy 0; LR 0.6990→0.7138; RF 0.8021→0.8077; XGBoost 0.7683→0.7920. Tuning helped XGBoost most. |
| `05_cv_scheme_comparison.png` | Blue = StratifiedKFold, orange = GroupKFold (duplicates grouped). Y = CV F1. | LR 0.7138/0.7122; RF 0.8077/**0.7536**; XGBoost 0.7920/**0.7522**; dummy 0/0. **The orange bars are the honest ones.** |

### Phase 06 — four figures
| File | What it shows | Exact numbers / claim |
|---|---|---|
| `06_threshold_tradeoff.png` | Precision, recall and F1 vs threshold from GroupKFold OOF scores. | F1 peak at **0.499975**, logged as 0.5; OOF F1 0.752563 vs 0.752528 at 0.5. The threshold was chosen, not guessed. |
| `06_confusion_matrices.png` | 3×2 grid of confusion matrices: full / dedup_V7 / dedup_P4, each at 0.5 and chosen. Rows = true label, columns = predicted label. | Full **13128 / 1874 / 1680 / 7160** (same at both thresholds); dedup_V7 **9509 / 1634 / 1472 / 2700**; dedup_P4 **9523 / 1636 / 1474 / 2704**. Point at the false-negative row. |
| `06_error_by_deposit.png` | FP rate among not-canceled and FN rate among canceled, by deposit type. | No Deposit FP 12.52%, FN 28.26%; Non Refund FP 6.25%, FN 0.10% (only 16 not-canceled rows there — small denominator). |
| `06_calibration_curve.png` | Dashed perfect calibration; blue XGBoost risk score. X = mean risk score, Y = observed cancellation rate. | Blue sits below the dashed line in the middle (gaps up to −9.7 pp); Brier **0.1063**. Say *risk score*, not *probability*. |

### Phase 07 — seven figures
| File | What it shows | Exact numbers / claim |
|---|---|---|
| `07_global_bar.png` | Mean |SHAP| per booking feature; X in log-odds, 2,000 full-test rows. | `deposit_type` **1.29113**, `lead_time` 0.61613, `total_of_special_requests` 0.61040, parking 0.48353, `adr` 0.45195. Caveat: rank 1 is the Non Refund artefact. |
| `07_global_beeswarm.png` | Spread and direction of SHAP contributions. | Categorical values are shown as arbitrary integer codes — do not read them as an order. |
| `07_nonrefund_effect.png` | Global ranking with and without Non Refund rows. | `deposit_type` falls from rank **1 to 5**; `total_of_special_requests` becomes first. |
| `07_local_1_typical.png` | Waterfall for high-risk No Deposit booking, row 75689. | Score 1.0000. Raising: previous cancellations, prior-cancellation indicator, long lead time. Contributions are log-odds. |
| `07_local_2_short_lead.png` | Waterfall for the missed short-lead cancellation, row 467. | Score **0.1782** despite true label 1 — the mechanism behind the 63.5% FN rate. |
| `07_local_3_Non.png` | Waterfall for Non Refund booking, row 75144. | Score 1.0000; label it a quirk, not a rule. |
| `07_local_4_typical.png` | Waterfall for low-risk true negative, row 43736. | Score 0.0844 — the app's "low risk" case. |

The four local examples were chosen by fixed rules (highest-score true positive among No Deposit, first short-lead false negative, first Non Refund row, true negative closest to the median score). Nothing was hand-picked to flatter the model.

## 4. Putting figures into slides
- Export at the saved resolution (150 dpi); do not stretch a small image across a slide.
- Crop whitespace, increase axis-label font size, and add one short annotation with the exact number.
- Keep the original file name in speaker notes; if challenged, open the PNG from `reports/figures/`.
- Say which split it came from: training CV figures (`04_`, `05_`) are not test results; `06_` confusion matrices are test results.
- Never mix units on one slide: F1 is 0–1, cancellation rate is %, SHAP is log-odds.
- For SHAP, always add "association, not causation" in the same breath.

## 5. Quick self-test
1. Which figure proves the threshold was chosen rather than assumed?
2. Which figure shows the deduplicated confusion matrix, and what is its FN count?
3. In `05_cv_scheme_comparison.png`, which colour is the honest estimate? Why?
4. Which two figures together show that Non Refund distorts the story?
5. Why can't you read the beeswarm colour as an ordered value?
6. What unit is on the X axis of `07_global_bar.png`?

## Answers
1. `06_threshold_tradeoff.png` — the F1 peak at 0.499975.
2. `06_confusion_matrices.png`, dedup_V7: FN = 1,472.
3. Orange (GroupKFold), because identical rows stay in one fold; duplicates no longer inflate the score.
4. `03_deposit_type_vs_cancel.png` (99.36%) and `07_nonrefund_effect.png` (rank 1 -> 5 without it).
5. Categorical values are encoded as arbitrary integer codes; the code has no ordinal meaning.
6. Mean |SHAP| in log-odds of the risk score.

## 6. Where to read more
Phase-by-phase explanations are in `docs/phases/phase_01.md` … `phase_07.md`; the written numbers are in `docs/05_final_report.md` §4–§9. This file describes only what is already saved in `reports/figures/`.
