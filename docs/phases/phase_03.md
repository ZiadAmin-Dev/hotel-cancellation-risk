# Phase 3 — Exploratory Data Analysis (EDA)

**Notebook:** `notebooks/03_eda.ipynb`
**Figures:** 13 files, `reports/figures/03_*.png`
**Input:** `data/processed/hotel_bookings_clean.csv` (119,208 rows)
**Status:** complete

---

## 1. What this phase is for

EDA answers a practical question: **what should the model be given, and what traps are hiding in this
data?**

It is not "let's draw some charts". Every figure in this phase exists to support a decision that will
be made in Phase 4 or a risk that must be reported in Phase 6. The department's checklist asks for
four sections — **A** univariate, **B** bivariate, **C** multivariate & quality, **D** at least three
evidence-based insights — plus the rule that each important figure must be explained.

Phase 3 is also where the two open questions from setup had to be settled with evidence, not opinion:
the strange **Non Refund** deposit category, and whether **`country`** should be used.

---

## 2. The 13 figures

| File | What it shows |
|---|---|
| `03_numeric_distributions.png` | Histograms of the numeric features — shape, skew, zero-inflation |
| `03_numeric_boxplots.png` | Boxplots — spread and extreme values |
| `03_categorical_counts.png` | How uneven the category sizes are |
| `03_lead_time_vs_cancel.png` | Cancellation rate by lead-time band — the strongest single signal |
| `03_deposit_type_vs_cancel.png` | The Non Refund anomaly |
| `03_hotel_market_channel_vs_cancel.png` | Hotel type, market segment, channel |
| `03_guest_history_vs_cancel.png` | Repeated guests, previous cancellations |
| `03_requests_parking_adr_vs_cancel.png` | Special requests, parking spaces, ADR |
| `03_agent_company_vs_cancel.png` | Presence of an agent or a company |
| `03_time_shift_year_month.png` | Cancellation rate by year and year-month |
| `03_country_investigation.png` | The Decision #16 investigation |
| `03_correlation_heatmap.png` | Correlation between numeric features and with the target |
| `03_scatter_lead_time_adr.png` | Lead time vs ADR, coloured by outcome |

---

## 3. What we found

### A. Univariate — the shapes matter

Several numeric features are heavily **skewed and zero-inflated**: `lead_time`, `adr`,
`days_in_waiting_list`, the previous-booking counts, and `babies`/`children` (most bookings have
none). The categorical features are very unevenly sized — the biggest gap is `deposit_type`: No
Deposit **104,460**, Non Refund **14,586**, Refundable **162** rows.

*Why this matters later:* it explains (a) why one-hot encoding needs a rare-category rule
(`min_frequency`), and (b) why log transforms / outlier capping were considered in Phase 4 — and
measured, and rejected.

### B. Bivariate — what actually moves the cancellation rate

The base rate is **37.08%**. Any feature is interesting only if it moves the rate away from that.

**1. Lead time is the primary signal and it is monotone.**

| Lead-time band | Cancellation rate |
|---|---|
| 0–7 days | **9.60%** |
| 8–30 days | 27.89% |
| 31–90 days | 37.73% |
| 91–180 days | 44.74% |
| 181–365 days | 55.46% |
| 366+ days | **67.65%** |

That is a clean, business-sensible gradient: the further away the stay, the more time there is for
plans to change. It also means the effect is captured by a simple threshold, which is exactly what a
tree model finds easily.

**2. The Non Refund anomaly — the most interesting finding in the project.**

| `deposit_type` | Rows | Cancellation rate |
|---|---|---|
| Non Refund | 14,586 | **99.36%** |
| No Deposit | 104,460 | 28.40% |
| Refundable | 162 | 22.22% |

A 99.36% cancellation rate is not a normal business pattern. We investigated instead of assuming:

- A **diagnostic-only** look at `reservation_status` (the forbidden outcome column, used here purely
  as a labelled check — Decision #26) showed **14,459 of 14,586** Non Refund rows carry status
  `Canceled`.
- Non Refund bookings have far longer lead times (mean **212.9** days, median **183**) than No
  Deposit bookings (mean **88.8**, median **57**).
- They are concentrated in Groups and Offline TA/TO. Within Groups: **99.32%** cancel with Non
  Refund (n = 9,172) versus **28.33%** with No Deposit (n = 10,488).

**Conclusion we can defend:** `deposit_type` is known at booking time, so it is *not* leakage and it
stays as a feature — but the 99.36% is a **dataset/process artifact**, not a causal law. No real hotel
has a deposit type that guarantees cancellation. It must be explained carefully and never presented as
"charging a non-refundable deposit causes cancellations".

**3. Guest history is strong.**

| Signal | Cancellation rate |
|---|---|
| Repeated guest | **14.65%** (n = 3,754) |
| Not a repeated guest | 37.81% (n = 115,454) |
| 0 previous cancellations | 33.94% |
| 1 previous cancellation | **94.44%** |
| 2+ previous cancellations | 52.90% |

Note the non-monotonicity: the *count* is not a straight line (1 → 94.44%, 2 → 33.33%, 3+ → 59.94%,
on only 114 and 317 rows). That is exactly why Phase 4 tested a **binary**
`has_previous_cancellation` flag instead of trusting the raw count.

**4. Engagement is strong and goes the "reassuring" way.**
0 special requests → **47.77%** cancellation; 5 requests → **5.00%**. Bookings requiring parking:
39.53% cancel with 0 spaces versus roughly 0% with 1 or more (small counts). A guest who has already
customised their stay is a guest who intends to arrive.

**5. Hotel, segment and channel differ — and overlap.**
City Hotel cancels more than Resort Hotel; market segments and channels separate the data but also
duplicate each other. That overlap is what made `distribution_channel` redundant in Phase 4.

**6. ADR has no simple relationship.**
By quantile bins the relationship is non-trivial, and it is confounded by segment, season and hotel.
Honest conclusion: price matters, but not as a clean monotone driver — so it is kept untransformed and
verified by ablation rather than by intuition.

**7. Time shift is real.**
Cancellation rate by arrival year: 2015 **37.06%**, 2016 **35.89%**, 2017 **38.74%** — and month-level
differences are larger still. This is why a time-based robustness check is kept for Phase 6, and why
the date fields earn their place in the feature set.

**8. Agent / company presence matters.**
Bookings with an agent cancel **41.31%** vs **10.32%** without; with a company **9.04%** vs **38.76%**.
This retroactively justifies the Phase 2 flags: the *presence* of an intermediary carries most of the
signal that the raw ID would have carried.

**9. `country` — investigated, then excluded again.**

`country` has **177** distinct values and is dominated by Portugal (**PRT, 40,684** rows). Cancellation
rates do vary by country. It stayed excluded (Decision #27): high cardinality, uncertain recording
moment, and no evidence strong enough to justify reversing the default.

### C. Multivariate & data quality

- **Correlation heatmap:** the expected structure. The stay-night components correlate with each
  other (they are literally parts of a total), the guest-history variables correlate, and the target
  associates with lead time, special requests, parking and the history flags.
- **VIF (variance inflation factor)** on the numeric candidates: overall moderate, **maximum ≈ 1.68**
  (`has_company`). No severe multicollinearity — but redundancy still needed a design decision, hence
  the totals swap in Phase 4.
- **Rare categories (<1%)** exist in `market_segment`, `distribution_channel`, `meal`, `deposit_type`,
  `customer_type` and the room types → the `min_frequency = 0.001` choice in Phase 4.
- **Unusual combinations kept as documented limitations:** 645 zero-night bookings and 223 bookings
  with `adults == 0`. They are odd but not provably invalid, so they stay; they are reported instead of
  silently deleted.

### D. The four insights that drove Phase 4

1. **Lead time is the primary risk signal** — monotone, cheap, explainable.
2. **The Non Refund category is a dataset artifact** — keep it as a feature, refuse causal language.
3. **Engagement and history flags are strong and actionable** — they suggest the engineered features.
4. **Time shift exists** — keep the date fields and plan a time-based evaluation check.

---

## 4. Decisions taken in this phase (#26, #27)

| # | Decision | Reason |
|---|---|---|
| 26 | `reservation_status` may be inspected **only** as a labelled diagnostic, never as a feature | It was needed to understand the Non Refund anomaly without breaking the leakage rule |
| 27 | `country` stays excluded after investigation | 177 levels, dominated by PRT, uncertain recording moment; no evidence justified the risk |

---

## 5. What we deliberately did **not** do

- Did not build the preprocessing pipeline (Phase 4).
- Did not train a model or compute feature importance from a model (that is Phase 5 — this phase is
  purely descriptive).
- Did not use `reservation_status` as a feature at any point; its single use is labelled in the
  notebook and logged as Decision #26.
- Did not remove outliers or rare categories — Phase 3 *identifies*; Phase 4 *decides* with measured
  evidence.
- Did not claim causality anywhere. "Non Refund bookings cancel 99% of the time" is a description.

---

## 6. The 45-second version

> "EDA had two jobs: find the real signals and find the traps. The strongest signal is lead time —
> cancellation rises from 9.6% for bookings made within a week to 67.7% for bookings made a year or
> more ahead. Guest history matters just as much: repeated guests cancel 14.7% against 37.8% for
> others, and having one previous cancellation puts the rate at 94.4%. Engagement goes the other way —
> 0 special requests means 47.8% cancellation, five requests means 5%. The interesting anomaly is
> `deposit_type`: Non Refund bookings cancel 99.36% of the time. I checked it with `reservation_status`
> as a labelled diagnostic only, and found those rows are almost all recorded as canceled, have much
> longer lead times and are concentrated in group bookings — so it is a dataset artifact, kept as a
> feature but never described as causal. I also investigated `country`, which has 177 values dominated
> by Portugal, and kept it excluded. Finally there is a real time shift across 2015–2017, so the date
> fields stay and evaluation gets a time-based check."

---

## 7. If the professor asks…

**"Non Refund cancels 99% of the time. Isn't that leakage?"**
No, and this is the most likely trap question, so answer it precisely. Leakage means using information
that is unavailable at prediction time or that encodes the outcome. `deposit_type` is a condition of
the booking itself, chosen when the booking is made — it is available at booking confirmation. What
*is* true is that the category is a **dataset artifact**: those bookings are mostly group/offline
bookings with very long lead times that end up cancelled. So it is a legitimate feature whose
*magnitude* must not be given a causal interpretation. `reservation_status` — the actual outcome — was
never used as a feature; it appears once, explicitly labelled as a diagnostic, and that use is
Decision #26.

**"Why did you look at `reservation_status` at all, if it is forbidden?"**
Because otherwise we would have had to either guess why a category shows a 99% rate or silently
ignore it. Using it as a *check* — not as an input — is the honest option, and the distinction is
written down rather than left implicit. Nothing in the notebook passes that column into a model.

**"You found `country` matters. Why exclude it?"**
Because "it matters" and "it is safe and usable" are different tests. It has 177 levels (one-hot
explosion), 40,684 rows are just Portugal, and its recording moment is uncertain — it may be captured
at check-in, which would make it post-booking. The default exclusion was reaffirmed on evidence
(Decision #27) rather than reversed on a hunch.

**"VIF of 1.68 — so multicollinearity was not a problem?"**
No severe multicollinearity, correct. But VIF only measures *linear* redundancy between numeric
columns, and the real redundancy here is structural: `stays_in_weekend_nights` +
`stays_in_week_nights` literally sum to the total, and `adults + children + babies` is the guest total.
That is why Phase 4 replaced the components with `total_nights` and `total_guests` — a design fix, not
a VIF fix.

**"Why keep 645 zero-night and 223 zero-adult bookings?"**
Because "unusual" is not "invalid". We already removed the provably impossible rows in Phase 2 (no
guests at all, negative price). These are strange but plausible records, and silently deleting them
would bias the model against the messy reality it will meet in production. They are reported as
limitations instead.

**"Why does the time shift matter?"**
Because if cancellation behaviour changes over time, a model trained on 2015–2017 may not hold up
later. It justifies two things: keeping the date fields (they carry real signal — Phase 4 measured
that dropping them costs 0.5–0.8 pp of Random Forest F1) and running a time-based robustness check in
Phase 6 rather than only a random split.

**"Did the EDA change any feature decision?"**
Yes, four: it motivated the engineered features (`has_previous_cancellation`, `arrival_weekday`), it
rejected `is_weekend_arrival` before implementation (37.34% vs 36.35% — no real difference), it
revealed the `distribution_channel` / `market_segment` redundancy, and it produced the Non Refund
explanation that keeps the report honest.

**"How do you know these numbers are right?"**
They are printed in the notebook and reproducible with `RANDOM_STATE = 42` where randomness is
involved (EDA itself is deterministic). Each figure listed in §2 is a saved file, so any number quoted
here can be traced to a plot.

---

## 8. What to show in the presentation

1. `03_lead_time_vs_cancel.png` — the gradient from 9.60% to 67.65% is the clearest slide in the deck.
2. `03_deposit_type_vs_cancel.png` plus the diagnostic numbers — this is where you demonstrate you can
   resist a too-good-to-be-true feature.
3. `03_country_investigation.png` — shows the "investigate, then still say no" discipline.
4. `03_guest_history_vs_cancel.png` — the 94.44% bar is memorable.
