# Phase 7 — Explainable AI (XAI)

**Notebook:** `notebooks/07_explainability.ipynb` (executed top to bottom, 25 cells)
**Code:** `src/explain.py` (reused by the Phase 8 app)
**Figures:** `reports/figures/07_global_bar.png`, `07_global_beeswarm.png`, `07_nonrefund_effect.png`,
`07_local_1_typical.png`, `07_local_2_short_lead.png`, `07_local_3_Non.png`, `07_local_4_typical.png`
**Status:** complete 2026-12-10

---

## 1. What this phase is for

Phase 6 evaluated the model; Phase 7 makes it understandable. We use SHAP `TreeExplainer` on the locked
XGBoost model, turn the 65 encoded columns back into the **24 booking-time features** a reservations
employee recognises, and check that what the model learned agrees with Phase 3 and domain knowledge.
The same helper will produce the app's explanation in Phase 8.

**Units are essential.** SHAP values are in the model's raw margin — **log-odds of the risk score** —
deliberately shifted by `scale_pos_weight=1.7`. They are **not** percentage points and **not** probabilities.

---

## 2. Exactness and reconstruction checks (Decision #44)

Before explaining anything we refitted the locked pipeline twice on the 95,366 training rows:

- the two fits gave **identical** predictions on all 23,842 test rows;
- the refit confusion matrix is **TN 13,128 / FP 1,874 / FN 1,680 / TP 7,160**, exactly Phase 6's counts;
- base value = **0.041713** (shifted log-odds);
- max |base + sum(SHAP) − margin| = **1.104e-05** over 200 rows, **1.177e-05** over the 2,000-row global
  sample and **3.925e-06** on the four local rows — floating-point noise.

Phase 6 did not persist the score array, so reproducing its published confusion matrix is the exactness
check. The explanations therefore describe the very model that was evaluated.

---

## 3. Global ranking (2,000 fixed-seed full-test rows)

| Rank | Feature | Mean \|SHAP\| (log-odds) | Rank | Feature | Mean \|SHAP\| |
|---|---|---|---|---|---|
| 1 | deposit_type | 1.29113 | 6 | customer_type | 0.38949 |
| 2 | lead_time | 0.61613 | 7 | market_segment | 0.35845 |
| 3 | total_of_special_requests | 0.61040 | 8 | previous_cancellations | 0.28096 |
| 4 | required_car_parking_spaces | 0.48353 | 9 | arrival_date_week_number | 0.20039 |
| 5 | adr | 0.45195 | 10 | hotel | 0.17730 |

`deposit_type` dominates because Non Refund is 99.45% canceled in this data — a **dataset quirk, not a
business rule**. The app must warn staff about it.

---

## 4. Robustness of the ranking and the Non Refund artefact

- On a fixed-seed 2,000-row sample of the **V7-deduplicated** test subset, Spearman rank correlation with
  the full-test ranking is **0.9591**. Same five features, different order: full = deposit_type, lead_time,
  special_requests, parking, adr; dedup = **parking, lead_time, special_requests, deposit_type, adr**.
- `deposit_type` moves 1 → 4, `previous_cancellations` 8 → 13, parking 4 → 1.
- Removing the 242 Non Refund rows from the sample pushes `deposit_type` from **rank 1 to 5** and makes
  `total_of_special_requests` rank 1.

The story is stable overall, but the headline dominance of `deposit_type` is an artefact of one near-
deterministic category. Correlated features also share credit, so a lower rank never proves unimportance.

---

## 5. Comparison with Phase 3 and domain knowledge

Lead time (9.60% → 67.65% cancellation), special requests (47.77% at zero vs 5.00% at five), parking,
ADR, customer type and market segment all agree with the EDA and with booking-time intuition.
`previous_cancellations` ranks only 8th despite a 91.68% raw cancellation rate, most likely because
correlated features share credit; on the deduplicated sample it falls to 13th, a caveat about attribution
rather than evidence that history is unimportant. `deposit_type` ranks first only because of the Non Refund
quirk. **SHAP describes what the model uses — association in these data, not causes of cancellation.** The
ranking is not a causal ordering of business drivers and does not transfer automatically.

---

## 6. Four deterministic local explanations

| Case | Row | Actual | Risk score | Lead time | Deposit |
|---|---|---|---|---|---|
| Typical high-risk, No Deposit | 75689 | 1 | 1.0000 | 312 | No Deposit |
| Short-lead missed cancellation | 467 | 1 | 0.1782 | 6 | No Deposit |
| Non Refund (data quirk) | 75144 | 1 | 1.0000 | 292 | Non Refund |
| Typical low-risk, correct | 43736 | 0 | 0.0844 | 42 | No Deposit |

Selected by fixed rules (highest-score true positive **among No Deposit bookings**; first short-lead false
negative; first Non Refund row; true negative closest to the median score) so nothing is cherry-picked.
Row 74013 was dropped as a duplicate Non Refund demonstration; row 75144 remains the clearly labelled quirk
case. The missed short-lead cancellation scoring 0.1782 despite being canceled is the concrete mechanism
behind the 63.5% FN rate in that segment.

Plain-language attributions — top three factors **raising** and **lowering the risk score**, associations
only, with no percentages and no causal claims:

- **High-risk (row 75689):** raises — previous cancellations; a prior-cancellation indicator; a long lead
  time. Lowers — customer type; the No Deposit deposit type; arrival date year.
- **Short-lead miss (row 467):** raises — market segment; customer type; no parking request. Lowers — a
  short lead time; the No Deposit deposit type; special requests.
- **Non Refund quirk (row 75144):** raises — the Non Refund deposit type; previous cancellations; a
  prior-cancellation indicator. Lowers — customer type; a low daily rate; arrival date year.
- **Low-risk (row 43736):** raises — a short stay; no parking request; meal. Lowers — customer type; the
  No Deposit deposit type; special requests.

---

## 7. Decisions in this phase

| # | Decision |
|---|---|
| 44 | TreeExplainer + aggregation to 24 features in `src/explain.py`; log-odds units; exactness and margin checks |
| 45 | Ranking consistent with Phase 3 but deposit_type #1 is the Non Refund artefact; show dedup and Non Refund-removed rankings; four deterministic local cases; app must warn |
| 46 | High-risk local example restricted to No Deposit (row 75689), row 74013 dropped; plain-language "raises/lowers the risk score" attributions; association not causation; bias/limitations subsection |

---

## 8. Limitations and bias carried forward

- SHAP values are log-odds of a **shifted risk score**, not probabilities, and they measure **association,
  not causation** — explanations must not be read as reasons a guest cancelled.
- `hotel` and `market_segment` can act as proxies for guest or channel characteristics and must not be used
  to discriminate; `country` is excluded (Decision #27), but fairness still needs review before use.
- The data cover only **two Portuguese hotels with arrivals from 2015 to 2017**; generalisation to other
  properties, countries or periods is unproven.
- Non Refund is a dataset artefact (99.45% canceled); the app must label it as such, not as a business rule.
- Correlated features split credit (`previous_cancellations` rank 8, 13 on deduplicated rows); the beeswarm
  displays categoricals as arbitrary integer codes.
- The deduplicated ranking reorders the top features (Spearman 0.9591), so importance is sample-dependent.

---

## 9. The 45-second version

> "Phase 7 explained the locked XGBoost with SHAP. I first proved the refit was the Phase 6 model: identical
> predictions, the same confusion matrix, and SHAP + base value reconstruct the margin to 1e-5. SHAP values
> are log-odds of a risk score shifted by `scale_pos_weight=1.7`, not probabilities. Aggregating the one-hot
> columns back to the 24 booking features gives a ranking led by deposit type, lead time, special requests
> and parking, which broadly matches the EDA — but deposit type is only first because Non Refund is 99.45%
> canceled in this dataset, a quirk the app must warn about. On deduplicated rows the ranking is stable
> (Spearman 0.96) but the top order changes; removing Non Refund drops deposit type from first to fifth.
> Four deterministic local cases cover a typical No Deposit high-risk booking, a missed short-lead
> cancellation, a labelled Non Refund quirk and a typical low-risk booking, each with plain-language
> "raises/lowers the risk score" factors. SHAP shows association, not causes."

---

## 10. If the professor asks...

**"Are SHAP values probabilities?"**
No. They are log-odds contributions to the model's raw margin, and that margin is shifted by
`scale_pos_weight=1.7`. Brier score from Phase 6 was 0.1063 with mid-range gaps up to 9.7 pp. We label
outputs risk scores.

**"Why is deposit type the most important feature?"**
Because Non Refund is 99.45% canceled in this dataset. Remove those rows and it drops from rank 1 to 5 while
special requests becomes first. It is a dataset artefact, not a transferable business rule — which is why
the app will warn staff.

**"How do you know the explanation belongs to the evaluated model?"**
Two independent refits produced identical predictions and exactly Phase 6's confusion matrix, and base + sum
of SHAP reconstructs the booster margin to ~1e-5 on every explained row.

**"Why aggregate one-hot columns?"**
A reservations employee thinks in terms of "deposit type" or "lead time", not `deposit_type_Non Refund`.
Summing a feature's one-hot contributions gives one number per booking-time feature, and the same helper
serves the app in Phase 8.

**"Does a low rank mean a feature does not matter?"**
No. Correlated features share credit. `previous_cancellations` has a 91.68% raw cancellation rate but ranks
8th because other signals overlap with it.

---

## 11. What to show in the presentation

1. `07_global_bar.png` with the deposit-type caveat stated out loud.
2. `07_nonrefund_effect.png` — the artefact in one image.
3. `07_local_2_short_lead.png` — the model's worst real-world segment.
4. `07_global_beeswarm.png` with the categorical-code caveat.
5. The reconstruction error 1.104e-05 as a one-line credibility check.
