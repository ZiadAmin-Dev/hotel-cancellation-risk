# Phase 07 — Explainable AI with SHAP

## 1. In one sentence (with an everyday analogy)
Phase 07 explains why the model gave a booking its score — like adding request tracing and a readable log line to a service, not just returning a status code.

## 2. Why this phase exists
A score without a reason is hard to trust and hard to use. Explanations must also make business sense; if the top reason is a dataset quirk, staff must be told, not misled.

## 3. Concepts you must understand first
- **SHAP**: a method that splits one prediction into contributions from each input feature. **Global** = what matters on average; **local** = why one row got its score.
- **log-odds**: the raw margin before probability conversion; SHAP values are in this unit. They are not percentage points.
- **one-hot aggregation**: sum contributions of all one-hot columns back to the original feature.
- **association, not causation**: SHAP shows what the model uses, not why guests cancel.

## 4. What we actually did, step by step
1. Refit the locked pipeline twice; predictions were identical and the confusion matrix matched Phase 6 exactly `[13128, 1874, 1680, 7160]`.
2. `TreeExplainer` on the booster. Base value **0.041713** in shifted log-odds. Max |base + sum(SHAP) − margin| was **1.104e-05** over 200 rows — floating-point noise, so the explanation is faithful to the model.
3. Aggregated 65 encoded columns back to 24 booking features. Global ranking on 2,000 fixed-seed full-test rows: `deposit_type` **1.29113**, `lead_time` **0.61613**, `total_of_special_requests` **0.61040**, `required_car_parking_spaces` 0.48353, `adr` 0.45195, then `customer_type`, `market_segment`, `previous_cancellations`, `arrival_date_week_number`, `hotel`.
4. Robustness: on a 2,000-row V7-deduplicated sample, Spearman rank correlation with the full ranking was **0.9591**. Same top five features, different order: parking became first, `deposit_type` moved 1 -> 4, `previous_cancellations` 8 -> 13.
5. Non Refund removed from the sample (242 rows): `deposit_type` fell **1 -> 5**, `total_of_special_requests` became first. The category's dominance is an artefact.
6. Four deterministic local cases: typical high-risk **No Deposit** row 75689 score 1.0000; short-lead missed cancellation row 467 score 0.1782; **Non Refund quirk** row 75144 score 1.0000; typical low-risk row 43736 score 0.0844. Row 74013 was dropped as a duplicate Non Refund demonstration.
7. Plain-language attributions show the actual value of categorical factors (`market segment: Online TA`, `customer type: Transient`). The five date columns are summed into one staff-facing factor **arrival date / season**; all 24 raw per-feature values remain in a Technical details expander (Decision #48).

## 5. Decisions made in this phase
- **#44** Use `TreeExplainer`, aggregate to 24 features, put the helper in `src/explain.py`, check margin reconstruction, and report log-odds units.
- **#45** Ranking is broadly consistent with Phase 3, but `deposit_type` is the Non Refund artefact; show deduplicated and Non Refund-removed rankings; four deterministic local cases; app must warn.
- **#46** High-risk example restricted to No Deposit (row 75689); plain-language "raises / lowers the risk score" wording; association not causation; bias/limitations subsection.

## 6. Traps and examiner questions
**"Are SHAP values probabilities?"** No — log-odds contributions to a shifted margin. Brier is 0.1063 and calibration gaps reach 9.7 pp.
**"Why is deposit type most important?"** Because Non Refund is 99.45% cancelled here. Remove those rows and it drops from rank 1 to 5.
**"How do we know the explanation belongs to the evaluated model?"** Two refits matched predictions exactly and SHAP + base reconstructs the margin to ~1e-5.
**"Why aggregate one-hot columns?"** Staff think in "deposit type", not `deposit_type_Non Refund`; aggregation gives one readable number per feature.
**"Does low rank mean unimportant?"** No — correlated features share credit. `previous_cancellations` ranks 8 despite a 91.68% raw rate, and 13 on deduplicated rows.

## 7. Files to study, in reading order
| File | What it is / what to look for | Safe to skim | Time |
|---|---|---|---|
| `src/explain.py` | `explain_rows`, `one_hot_to_original_map`, `group_shap_values`, `plain_phrase`, `mean_abs_ranking` | Internal XGBoost depth helper | 6 min |
| `notebooks/07_explainability.ipynb` | Markdown B–G; global ranking, dedup comparison, Non Refund effect, four local cases | Plot code | 12 min |
| `reports/figures/07_global_bar.png` | Top features with the deposit caveat | — | 1 min |
| `reports/figures/07_nonrefund_effect.png` | Ranking with and without Non Refund | — | 1 min |
| `docs/05_final_report.md` section 9 | Ranking, examples, bias and limitations | — | 5 min |
| `docs/03_decisions_log.md` rows 44–46 | Exact decisions | — | 3 min |

## 8. Hands-on (verified, under 10 minutes)
**Prerequisites:** cleaned CSV, `split_indices.csv`, saved model artifact, and `src/explain.py` exist.
```powershell
.venv\Scripts\python.exe -c "import sys,joblib,pandas as pd; sys.path.insert(0,'.'); from src.features import FEATURE_SETS,FINAL_FEATURE_SET,add_engineered_features,get_xy; from src.explain import explain_rows,group_shap_values; d=add_engineered_features(pd.read_csv('data/processed/hotel_bookings_clean.csv')); s=pd.read_csv('data/processed/split_indices.csv'); te=s.loc[s.split=='test','row_index'].to_numpy(); n,c=FEATURE_SETS[FINAL_FEATURE_SET]; X,_=get_xy(d.loc[te],n,c); p=joblib.load('models/hotel_cancel_pipeline.joblib'); r=explain_rows(p,X.head(3),n+c); names,g=group_shap_values(r['shap_by_feature'][0],n+c); print('top grouped factors:',[names[i] for i in g[0].argsort()[::-1][:3]]); print('max reconstruction error:',r['max_reconstruction_error'])"
```
Expected: top grouped factors `['adr', 'customer_type', 'market_segment']` and an error around `1e-06`. Read-only.

## 9. Self-test
1. What are global and local SHAP?
2. In what unit are SHAP values, and why does that matter for wording?
3. What is the reconstruction check, and what was the observed error?
4. Which feature ranks first globally, and why is that dangerous to quote?
5. What happened to its rank when Non Refund rows were removed?
6. What is Spearman 0.9591 comparing?
7. Why group the five date columns into one staff-facing factor?

## Answers
1. Global = average importance; local = contributions for one booking.
2. Log-odds of the shifted risk score; not percentage points or probabilities.
3. base + sum(SHAP) should equal the model margin; max error 1.104e-05.
4. `deposit_type`, because it is dominated by the Non Refund artefact (99.45%).
5. From 1 to 5; `total_of_special_requests` became first.
6. Full-test global ranking vs V7-deduplicated ranking.
7. Staff think in "arrival date / season", not five separate date columns; the technical view remains in an expander.

## 10. Explain it in 2 minutes
> "Phase 07 explained the locked model with SHAP. First I proved the refit was the Phase 6 model: identical predictions, same confusion matrix, and SHAP plus base value reconstructs the margin to about 1e-5. SHAP values are log-odds of a risk score shifted by `scale_pos_weight=1.7`, not probabilities. Aggregated to the 24 booking features, the ranking is led by deposit type, then lead time and special requests — broadly matching the EDA. But deposit type is only first because Non Refund is 99.45% cancelled: remove those rows and it drops from first to fifth. On deduplicated rows the ranking is stable, Spearman 0.96, but the top order changes. We used four deterministic local cases and plain-language factors that include category values, with the five date columns grouped into one factor. SHAP shows association, not causes."
