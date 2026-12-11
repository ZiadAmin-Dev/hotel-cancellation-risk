# Phase 03 — Exploratory Data Analysis (EDA)

## 1. In one sentence (with an everyday analogy)
EDA answers "what should the model be given, and what traps are hiding in this data?" — like profiling production traffic before designing a new service; every chart supports a decision, not decoration.

## 2. Why this phase exists
Without EDA we would guess which features matter and would miss the two open questions from setup: the strange **Non Refund** category and whether **`country`** is safe to use. Guessing here becomes an unexplainable model later.

## 3. Concepts you must understand first
- **univariate / bivariate / multivariate**: one column, two columns, or many columns at once. See `02_glossary.md`.
- **VIF / multicollinearity**: redundant information between numeric columns.
- **association vs causation**: "X group cancels more" does not mean "X causes cancellation".
- **diagnostic use of a forbidden column**: allowed once, explicitly labelled, never as a feature (Decision #26).

## 4. What we actually did, step by step
Produced 13 figures `reports/figures/03_*.png`. Base cancellation rate is **37.08%**; a feature is interesting only if it moves the rate away from that.

1. **Lead time** is the cleanest signal: 0–7 days **9.60%**, 8–30 **27.89%**, 31–90 **37.73%**, 91–180 **44.74%**, 181–365 **55.46%**, 366+ **67.65%**.
2. **Non Refund anomaly:** `deposit_type` Non Refund **14,586 rows, 99.36% cancelled**; No Deposit 104,460, 28.40%; Refundable 162, 22.22%. A diagnostic look at the forbidden `reservation_status` showed 14,459 / 14,586 Non Refund rows recorded as Canceled. Those bookings also have longer lead times (mean 212.9 vs 88.8) and are concentrated in Groups / Offline TA-TO: within Groups, 99.32% cancel with Non Refund (n=9,172) vs 28.33% with No Deposit (n=10,488). Conclusion: keep as feature (known at booking), but it is a **dataset artefact**, never a causal rule.
3. **Guest history:** repeated guests cancel **14.65%** (n=3,754) vs 37.81% for others; 0 previous cancellations 33.94%, 1 previous cancellation **94.44%**, 2+ 52.90%. The raw count is not monotone (1 -> 94.44%, 2 -> 33.33%, 3+ -> 59.94% on small counts), which motivated a binary flag later.
4. **Engagement:** 0 special requests -> **47.77%** cancellation; 5 requests -> **5.00%**. Parking 0 spaces 39.53% vs ~0% for 1+ (small counts).
5. **Hotel / segment / channel** differ and overlap; that overlap made `distribution_channel` redundant in Phase 4.
6. **ADR** has no clean monotone relationship; kept raw and tested by ablation later.
7. **Time shift** is real: 2015 **37.06%**, 2016 **35.89%**, 2017 **38.74%**, with larger month-level differences.
8. **Agent / company presence:** with agent **41.31%** vs without 10.32%; with company 9.04% vs 38.76%.
9. **`country` investigated then excluded:** 177 levels, PRT 40,684 rows, rates vary, but uncertain recording moment and high cardinality; Decision #27 kept the default exclusion.
10. **Quality checks:** VIF max ≈ **1.68** (`has_company`), rare categories below 1% in several columns, and unusual combos kept as limitations: 645 zero-night bookings and 223 bookings with `adults == 0`.

Four insights drove Phase 4: lead time is primary; Non Refund is an artefact; history/engagement flags are strong; time shift means keep date fields.

## 5. Decisions made in this phase
- **#26** `reservation_status` may be inspected only as a labelled diagnostic, never as a feature. Rejected ignoring the anomaly and rejected using it as input.
- **#27** `country` stays excluded after investigation. Rejected adding it and rejected dropping it permanently without evidence.

## 6. Traps and examiner questions
**"Is Non Refund leakage?"** No. `deposit_type` is known at booking. Leakage is information unavailable at prediction time. The 99.36% is an artefact; we never say the deposit *causes* cancellation.
**"Why look at a forbidden column at all?"** To avoid guessing. Its single use is labelled in the notebook and logged; nothing passes it into a model.
**"VIF 1.68 — no multicollinearity?"** No severe *linear* correlation, but the real redundancy is structural: night components and guest components sum to totals. Phase 4 replaced them with `total_nights` / `total_guests`.
**"Why keep 645 zero-night and 223 zero-adult rows?"** Unusual is not invalid; the provably impossible rows were already removed in Phase 02.
**"Did EDA change features?"** Yes: it motivated `has_previous_cancellation` and `arrival_weekday`, rejected `is_weekend_arrival` (37.34% vs 36.35%), exposed `distribution_channel` redundancy, and produced the Non Refund explanation.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `notebooks/03_eda.ipynb` | Read section headers A–D first; then the lead-time, deposit, guest-history and country outputs | Plotting code | 10 min |
| `reports/figures/03_lead_time_vs_cancel.png` | 9.60% -> 67.65% gradient | — | 1 min |
| `reports/figures/03_deposit_type_vs_cancel.png` | 99.36% bar and the diagnostic note | — | 1 min |
| `reports/figures/03_country_investigation.png` | 177 levels, PRT dominance | — | 1 min |
| `docs/05_final_report.md` section 4 | All findings in text form | Figure reproduction code | 5 min |
| `docs/03_decisions_log.md` rows 26–27 | Exact reasons | — | 2 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** raw CSV downloaded; notebook 02 run so the cleaned CSV exists.
```powershell
.venv\Scripts\python.exe -c "import pandas as pd; c=pd.read_csv('data/processed/hotel_bookings_clean.csv'); g=c.groupby('deposit_type').is_canceled.agg(['size','mean']); g['rate_pct']=(g['mean']*100).round(2); print(g.drop(columns='mean'))"
```
Expected: No Deposit 104,460 / 28.40%, Non Refund 14,586 / 99.36%, Refundable 162 / 22.22%. Read-only.

## 9. Self-test
1. Give the lead-time cancellation rates for 0–7 and 366+ days.
2. Why is Non Refund not leakage, even though it predicts 99.36%?
3. Why was `country` excluded?
4. What did the diagnostic use of `reservation_status` show?
5. Why did the previous-cancellation *count* motivate a binary flag?
6. What time shift was found, and what did it justify?
7. Name two unusual combinations that were kept rather than deleted.

## Answers
1. 9.60% and 67.65%.
2. `deposit_type` is known at booking; the high rate is a dataset artefact, not post-outcome information.
3. 177 levels, PRT 40,684 rows, uncertain recording moment; no evidence to reverse the default.
4. 14,459 of 14,586 Non Refund rows had status Canceled.
5. The count is not monotone: 1 -> 94.44%, 2 -> 33.33%, 3+ -> 59.94% on small samples.
6. 2015 37.06%, 2016 35.89%, 2017 38.74%; keep date fields and add a time-based check in Phase 06.
7. 645 zero-night bookings and 223 bookings with `adults == 0`.

## 10. Explain it in 2 minutes
> "EDA had two jobs: find signals and find traps. Lead time is the strongest signal — cancellation rises from 9.6% within a week to 67.7% for bookings a year or more ahead. Guest history is strong too: repeated guests cancel 14.7%, and one previous cancellation gives 94.4%. Engagement goes the other way: 0 special requests means 47.8%, five means 5%. The trap is `deposit_type`: Non Refund cancels 99.36% of the time. I checked it with `reservation_status` as a labelled diagnostic only, found those rows are mostly group/offline bookings with long lead times, and concluded it is a dataset artefact — kept as a feature but never described as causal. I also investigated `country`, 177 levels dominated by Portugal, and kept it excluded. Finally, cancellation rates shift across 2015–2017, so the date fields stay and evaluation includes a time-based check."
