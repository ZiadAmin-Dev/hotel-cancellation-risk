# Phase 2 — Data Cleaning

**Notebook:** `notebooks/02_data_cleaning.ipynb`
**Output:** `data/processed/hotel_bookings_clean.csv` (119,208 × 32)
**Status:** complete

---

## 1. What this phase is for

Phase 1 found the defects. Phase 2 fixes them — but only the ones that are unambiguously *broken*,
and only in ways that can be defended with evidence.

The department's checklist asks for: missing values found and justified, duplicates detected and only
genuine ones dropped, invalid values corrected, outliers detected (IQR / z-scores / plots) and
justified, and **before/after evidence**.

The hard constraint is that cleaning happens **before** the train/test split, so nothing here may
depend on a statistic computed from the data. A rule like "cap ADR at the 99th percentile" would be a
number learned from the data — that belongs inside the pipeline, fitted on training rows only
(Phase 4). Cleaning is limited to rules that are fixed and defensible on their own: "no guests",
"negative price", "this is obviously a typo".

---

## 2. What we actually did

### 2.1 Missing values

| Column | Missing | Decision | Why |
|---|---|---|---|
| `company` | 112,593 (94.31%) | No imputation — raw column dropped, replaced by `has_company` | 94% missing: imputing an ID would be inventing information |
| `agent` | 16,340 (13.69%) | No imputation — raw column dropped, replaced by `has_agent` | High-cardinality ID (333 values); presence is the usable signal |
| `country` | 488 (0.41%) | Left as is | The column is excluded from features by decision (#16), so imputing it would be wasted work |
| `children` | 4 (0.00%) | Filled with **0**, cast to integer | 4 rows; a missing child count most plausibly means "no children"; also fixes the column's type |

The two big ones were solved by *removing the identifier and keeping its existence as a flag* —
Decision #17, executed here as Decision #25.

### 2.2 Invalid and misleading values

| Problem | Evidence | Action |
|---|---|---|
| Bookings with no guests | **180** rows where `adults + children + babies == 0` | **Dropped** (Decision #20) |
| Negative price | 1 row, `adr = −6.38` (row index 14969) | **Dropped** (Decision #21) |
| Extreme price | 1 row, `adr = 5400` (row index 48515) | **Dropped** (Decision #22) |
| Duplicate label | `meal` has `Undefined` (1,169) *and* `SC` (10,650), both meaning "no meal package" | **Standardized** `Undefined → SC` (Decision #24) |

**The ADR decision is the one worth explaining properly.** We did not cap ADR. We looked at the ten
highest values:

```
5400, 510, 508, 451.5, 450, 437, 426.25, 402, 397.38, 392
```

There is a jump of **4,890** between the first and second value, then a smooth continuation. That is
not a heavy tail — it is a single isolated typo. So one row was removed and **all other high ADR
values were kept**. Capping the rest at a percentile would be a data-driven statistic, which is both
a leakage risk before the split and an unjustified change to legitimate luxury prices.

### 2.3 Duplicates

**Kept.** 31,994 duplicate rows in the raw file, **31,997 in the cleaned file** (26.84% — the count
rises because removing rows makes other rows duplicate).

Reason (Decision #18): there is **no booking ID**. A row that looks duplicated may genuinely be a
group booking made as several records for the same dates and profile. Deleting them would silently
delete real demand, and would change the class balance with no evidence that they are errors. Instead
of deleting, we test the sensitivity later — grouped cross-validation in Phase 5 and a deduplicated
test subset in Phase 6.

### 2.4 Outliers beyond ADR

Outliers were reviewed with distribution summaries (min/max, quantiles, the highest and lowest
values) rather than removed by a blanket rule. The conclusion was to keep them: `lead_time`,
`days_in_waiting_list` and the previous-booking counts are legitimately long-tailed — a booking made
700 days ahead is unusual, not impossible. Tree models handle that natively; the linear model's
scaling is handled inside the pipeline (Phase 4). Only the two genuinely impossible values were
touched.

---

## 3. Before / after evidence

| Measure | Before (raw) | After (cleaned) |
|---|---|---|
| Rows × columns | 119,390 × 32 | **119,208 × 32** |
| Rows removed | — | **182** = 180 zero-guest + 1 negative ADR + 1 ADR = 5400 |
| Not cancelled / cancelled | 75,166 (62.96%) / 44,224 (37.04%) | **75,010 (62.92%) / 44,198 (37.08%)** |
| Missing `children` | 4 | **0** |
| Missing `agent` / `company` | 16,340 / 112,593 | **column removed** (flags created) |
| Missing `country` | 488 (0.41%) | 488 (0.41%) — excluded anyway |
| `meal == Undefined` | 1,169 | **0** (merged into `SC`, which now has 11,718) |
| Zero-guest rows | 180 | **0** |
| Negative ADR | 1 | **0** |
| Maximum ADR | 5,400 | **510** |
| Exact duplicate rows | 31,994 | 31,997 (kept, by decision) |

Two things to notice in that table, because they are the point of it:

1. **The column count did not change.** `agent` and `company` were dropped, `has_agent` and
   `has_company` were added — a like-for-like swap, so the cleaned file still has 32 columns.
2. **The class balance barely moved**: 37.04% → 37.08%. Removing 182 rows out of 119,390 changed
   nothing structurally, which is the evidence that the cleaning was targeted rather than destructive.

---

## 4. Decisions taken in this phase (#20–#25)

| # | Decision | Reason in one line | Alternative rejected |
|---|---|---|---|
| 20 | Drop 180 zero-guest rows | No guests = not a real booking; 0.15% of data | Keep, or add an `is_zero_guest` flag |
| 21 | Drop the negative ADR row | A price cannot be negative | Impute it, or keep it |
| 22 | Drop ADR = 5400, keep all others | Isolated typo (gap 4,890); no capping | Cap at a percentile here |
| 23 | Fill missing `children` with 0, cast to int | 4 rows; absence most likely means none | Drop the 4 rows, or impute in the pipeline |
| 24 | `meal`: `Undefined → SC` | Two labels for one meaning | Merge both into a new "No meal" level |
| 25 | Create `has_agent` / `has_company`, drop raw IDs | IDs are sparse and high-cardinality; presence is the signal | Keep IDs as categoricals, or drop with no flag |

---

## 5. What we deliberately did **not** do

- Did not touch `data/raw/hotel_bookings.csv`. The cleaned file is a separate artifact.
- Did not drop duplicates (no booking ID; sensitivity testing instead).
- Did not cap or transform skewed columns (a data-driven threshold before the split would be a
  leakage risk; tested properly in Phase 4 and rejected there).
- Did not impute `country` (excluded from features).
- Did not do EDA beyond what the cleaning decisions needed.
- Did not look at the target to decide how to clean — that would be a subtle form of leakage.

---

## 6. The 45-second version

> "Cleaning removed 182 of 119,390 rows: 180 bookings with no guests at all, one negative price, and
> one price of 5400 that sits 4,890 above the next highest value — an obvious typo, so I removed that
> row instead of capping ADR. I filled the four missing `children` values with zero and cast the
> column to integer, and I merged `meal`'s `Undefined` into `SC` because they mean the same thing.
> The two big missing columns were identifiers: `company` is 94% missing and `agent` 13.7%, so I
> replaced them with presence flags `has_company` and `has_agent` and dropped the raw IDs. I did
> **not** drop duplicates: there is no booking ID, 26.8% of rows repeat, and those could be genuine
> group bookings — so duplicates are tested for sensitivity later instead of deleted. The result is
> 119,208 rows with the class balance essentially unchanged at 37.08% cancelled."

---

## 7. If the professor asks…

**"You removed rows. Isn't that dangerous?"**
It is, which is why the removals are (a) individually justified with the offending values, (b) tiny —
182 rows, 0.15% — and (c) shown before/after, where the cancellation rate moves from 37.04% to 37.08%.
A destructive cleaning would show up as a shift in the balance; this one does not.

**"Why not simply cap ADR at the 99th percentile?"**
Two reasons. First, the percentile is computed *from the data*, and before the split that includes
rows that will later be test rows — a form of leakage. Second, it would change legitimate prices.
The only defensible rule at this stage is a fixed one ("price cannot be negative", "this value is an
obvious typo"). A train-only percentile cap was later implemented as a pipeline step and **tested**:
it moved Logistic Regression F1 from 0.6990 to 0.6994 with ROC-AUC unchanged, so it was rejected
(Decision #32). That is the honest version of the answer — not "we never considered it".

**"Why keep 26.8% duplicates?"**
Because there is no booking ID, and identical rows can be real: several rooms booked by one group, or
the same guest rebooking. Deleting them would remove real demand and shift the class balance without
evidence. The compromise is to keep them and *measure* their effect: Phase 5 repeats the
cross-validation with all identical rows forced into the same fold (`GroupKFold`), and Phase 6
reports test metrics on the full test set and on the subset of test rows that have no copy in train.
If duplicates were inflating the numbers, those two checks expose it.

**"Why fill `children` with 0 instead of the median?"**
Four values. The median would be 0 anyway, and "missing" here most plausibly means "no children
recorded". The important part is that the column ends up as a clean integer instead of a float with
`NaN`.

**"Why is merging `Undefined` into `SC` not just hiding data?"**
Because they encode the same real-world state — no meal package purchased. Keeping both would create
two categories that the encoder treats as different when they are not, splitting the signal. The merge
is documented and reversible.

**"Why turn agent/company into flags instead of keeping the IDs?"**
`company` is 94.31% missing and `agent` 13.69%; both are high-cardinality identifiers (352 and 333
distinct values). One-hot encoding them would create hundreds of sparse columns and would risk the
model memorising specific agencies. Whether an agent or company was involved at all is the portable
signal — and Phase 3 confirmed it matters: bookings with an agent cancel 41.31% vs 10.32% without.

**"Did you check that the cleaned file is correct?"**
Yes — the before/after table in §3 is produced by the notebook: shapes, missingness per column,
category counts (`meal` has no `Undefined`, `SC` = 11,718), the ADR maximum, zero-guest count, and the
class balance. It is also asserted in later phases: Phase 4 re-checks the row count and refuses to run
if the split does not cover the dataset exactly.

**"Is the cleaned file in git?"**
No. It is generated by the notebook from the raw file and is git-ignored, so the repository always
reproduces it rather than trusting a stale copy.

---

## 8. What to show in the presentation

1. The before/after table (§3) — it is the whole phase in one slide.
2. The ADR top-10 list, with the 4,890 gap circled. This is the moment that shows evidence-based
   reasoning rather than a library call.
3. The decision numbers #20–#25 from `docs/03_decisions_log.md`.
