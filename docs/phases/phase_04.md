# Phase 4 — Preprocessing & Feature Engineering

**Notebook:** `notebooks/04_preprocessing_and_features.ipynb` (executed top to bottom, 30 cells)
**Code:** `src/features.py`, `src/pipeline.py`
**Figures:** `reports/figures/04_engineered_features_vs_target.png`, `04_feature_variants_cv.png`, `04_rare_category_share.png`
**Artifact:** `data/processed/split_indices.csv`
**Status:** complete

---

## 1. What this phase is for

Phase 3 told us what matters. Phase 4 turns the cleaned rows into something a model can consume —
**without leaking anything** — and locks the feature list that every later phase must reuse.

Three things are decided here and then frozen:

1. **What is X and what is y.**
2. **How the data is split** into train and test, and how that split is remembered.
3. **How raw columns become model columns** (imputation, encoding, scaling) — learned on training rows
   only, inside a pipeline.

The department's checklist for this phase: define X/y; create a stratified (time-aware) split; fit
learned transforms on training data only; create justified new features; record what was created,
modified and removed; compare validation results with and without the new features; address class
imbalance only if needed.

---

## 2. X and y, and the leakage guard

- **y** = `is_canceled`.
- **X** = booking-time columns only. The starting point was **26 features: 18 numeric + 8 categorical**.
- The five forbidden columns still sitting in the cleaned file — `reservation_status`,
  `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country` — are excluded **and
  the exclusion is enforced in code** by `assert_no_forbidden()`. If anyone later adds one of them to
  the feature list, the notebook stops instead of silently training a leaky model.

That detail is worth mentioning in the defence: the rule is not a comment in a document, it is an
assertion that runs.

---

## 3. The split (Decision #30)

**Stratified 80/20 random split, `RANDOM_STATE = 42`.**

| | Rows | Cancellation rate |
|---|---|---|
| Train | **95,366** | **37.08%** |
| Test | **23,842** | **37.08%** |
| Total | 119,208 | 37.08% |

- **Stratified** so both parts keep the same class ratio — the two rates are identical to two decimals,
  which is the evidence that it worked.
- **Saved to disk** as `data/processed/split_indices.csv`, so Phases 5–8 reuse *the same rows*. Without
  that file, every notebook could quietly redraw a different split and all comparisons would be
  meaningless.
- Checked to be **disjoint and exhaustive**: the two parts share no row and together cover all 119,208.
- All fitting in this phase happens inside **5-fold `StratifiedKFold` on the training rows**. The test
  rows are never scored in Phase 4, nor in Phase 5.

*(Why not a time-based split as the primary split? Because Decision #3 fixes the stratified random
split for modeling and keeps a time-based check as a robustness test in Phase 6. Mentioning both parts
of that decision is the complete answer.)*

---

## 4. The preprocessing pipeline (Decision #31)

Everything lives in a scikit-learn `ColumnTransformer` inside a `Pipeline`:

```
numeric columns    →  median imputation  →  StandardScaler   (Logistic Regression pipeline only)
categorical columns →  most-frequent imputation  →  OneHotEncoder(handle_unknown="ignore",
                                                                  min_frequency=0.001)
```

**Why each piece exists**

| Piece | Reason |
|---|---|
| Median / most-frequent imputation | Defensive: the cleaned features have no missing values, but the app (Phase 8) may receive some. The pipeline must never crash on a missing field. |
| `StandardScaler` **only** for Logistic Regression | A linear model's coefficients depend on feature scale; trees split on thresholds and are invariant to monotone scaling (Decision #6). Scaling trees would be noise. |
| `OneHotEncoder` | Nominal categories have no order, so 0/1 columns per level. |
| `handle_unknown="ignore"` | An unseen category at prediction time must not raise an error. Verified: it produces all-zero dummies instead. |
| `min_frequency=0.001` | Merge levels below 0.1% into an "infrequent" bucket. |

**Why 0.1% and not 1%.** Only three levels fall below 0.1%: `market_segment=Undefined` (2 rows),
`distribution_channel=Undefined` (5) and `reserved_room_type=L` (6). So the threshold removes junk and
nothing else. A 1% threshold would have merged **9 informative levels** — including
`deposit_type=Refundable` (162 rows), which Phase 3 showed is a real, distinct group. That is the
trade-off in one sentence.

**Shape change:** the 24 final features expand to **65 model columns** (16 numeric + 49 one-hot
columns), because some categoricals are wide: `arrival_date_month` 12 levels, `reserved_room_type` 9,
`market_segment` 8, `arrival_weekday` 7.

---

## 5. Engineered features (Decision #29)

Five were created, all deterministic functions of booking-time columns, each verified row by row
against its definition:

| Feature | Definition | Motivating evidence (Phase 3) |
|---|---|---|
| `has_previous_cancellation` | `previous_cancellations > 0` | 91.68% cancel with a prior cancellation vs 33.94% without; the raw count is **not** monotone (1 → 94.44%, 2 → 33.33%, 3+ → 59.94% on 114 / 317 rows) |
| `arrival_weekday` | weekday parsed from the arrival date | rate rises from 32.31% (Sunday) to 41.22% (Thursday) |
| `total_nights` | weekend + week nights | removes an exact linear dependency; simpler and measurable |
| `total_guests` | adults + children + babies | same reason |
| `has_children` | `children > 0` | weak by design: 34.92% with children vs 37.26% without |

One candidate was **rejected before implementation**: `is_weekend_arrival` — 37.34% vs 36.35% is no
evidence.

---

## 6. The ablation — the heart of the phase

We did not guess which features to keep. We built **nine variants** of the feature set and ran
**5-fold cross-validation on the training rows only**, with two models, identical folds.

| Variant | Features | LR F1 | RF F1 | RF ROC-AUC | RF PR-AUC |
|---|---|---|---|---|---|
| V0 base only | 26 | 0.6978 | 0.8013 | 0.9254 | 0.9047 |
| V1 + `has_previous_cancellation`, `arrival_weekday` | 28 | 0.6998 | 0.8013 | 0.9256 | 0.9052 |
| V2 V1 + `has_children` | 29 | 0.6994 | 0.8008 | 0.9252 | 0.9049 |
| V3 V1 with totals swapped for components | 25 | 0.6994 | **0.8025** | 0.9259 | 0.9057 |
| V4 V1 − `distribution_channel` | 27 | 0.6993 | 0.8022 | 0.9258 | 0.9055 |
| V5 V1 − date fields | 25 | **0.7003** | 0.7936 | 0.9213 | 0.8996 |
| V6 V3 − date fields | 22 | 0.6997 | 0.7962 | 0.9223 | 0.9006 |
| **V7 V3 − `distribution_channel`** | **24** | 0.6990 | 0.8021 | **0.9264** | **0.9063** |
| V8 V6 − `distribution_channel` | 21 | 0.6993 | 0.7951 | 0.9218 | 0.9000 |

**Fold-to-fold standard deviation: 0.0022–0.0036 in every cell.** Keep that number in mind — it is the
ruler that tells us which differences are real.

**What the table says:**

1. **Logistic Regression is flat across all nine variants** (0.6978–0.7003). The engineered features
   are neutral for a linear model. That is a finding, not a failure: it means the gain, if any, lives
   in interactions the linear model cannot express.
2. **Random Forest improves slightly when the components are replaced by totals** (+0.12 pp) and
   **loses 0.5–0.8 pp whenever the arrival date fields are removed** — so those date fields carry real
   signal, despite looking like boring calendar columns.
3. **`has_children` is rejected** (0.8008, below the base 0.8013).
4. **`distribution_channel` is redundant** with `market_segment`: dropping it costs nothing
   measurable (V4 0.8022 vs V7 0.8021).
5. **Random Forest beats Logistic Regression by ~10 percentage points** with identical features — the
   expectation that Phase 5 then has to test properly.

### The selection rule and the chosen variant (Decision #34)

**Rule:** highest CV F1 for the cancelled class; ROC-AUC and PR-AUC as support; ties resolved towards
the simpler model.

**Result: V7, 24 features.**

V3 scored marginally higher on F1 (0.8025 vs 0.8021) — a gap of **0.04 pp**, which is roughly **one
fifth** of the fold-to-fold noise (0.22 pp). V7 leads on **ROC-AUC (0.9264)** and **PR-AUC (0.9063)**,
uses one feature fewer, and drops a column that duplicates another. Choosing V7 over V3 is therefore
not a loss; it is refusing to chase noise.

### The final 24 features

**16 numeric:** `lead_time`, `arrival_date_year`, `arrival_date_week_number`,
`arrival_date_day_of_month`, `is_repeated_guest`, `previous_cancellations`,
`previous_bookings_not_canceled`, `days_in_waiting_list`, `adr`, `required_car_parking_spaces`,
`total_of_special_requests`, `has_agent`, `has_company`, `has_previous_cancellation`, `total_nights`,
`total_guests`

**8 categorical:** `hotel`, `arrival_date_month`, `meal`, `market_segment`, `reserved_room_type`,
`deposit_type`, `customer_type`, `arrival_weekday`

**How 26 became 24 (the accounting, if asked):**
26 base → **+2** engineered (`has_previous_cancellation`, `arrival_weekday`) = 28 →
**−5** components (`stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`)
**+2** totals (`total_nights`, `total_guests`) = 25 → **−1** `distribution_channel` = **24**.

---

## 7. Three side experiments that were measured and rejected

These matter in the defence, because they show the alternatives were tested rather than dismissed.

| Experiment | Result | Outcome |
|---|---|---|
| Cap ADR at the **training-set 99th percentile** (252.0), inside the pipeline | LR CV F1 0.6990 → **0.6994**; ROC-AUC and PR-AUC unchanged | **Rejected** (Decision #32) — a 0.0004 gain does not justify an extra step. The `QuantileClipper` code is kept in `src/pipeline.py` for reuse. |
| `class_weight="balanced"` for Logistic Regression | F1 0.6990 → **0.7139**, ROC-AUC **unchanged at 0.8513**, PR-AUC 0.8287 → 0.8283 | **Not locked in** (Decision #33) — it moves the decision threshold, not the ranking. Carried into Phase 5 as a *tunable* setting; the threshold was fixed in Phase 6 (Decision #42), not Phase 7. |
| Resampling (SMOTE / undersampling) | Not applied | **Not used** — 37% is a mild imbalance; changing the training distribution is a modelling choice to be compared, not frozen into the feature set. |

That middle row is one of the most valuable findings of the whole project: **weighting changes where
you cut, not how well you rank.** It is why the Phase 5 search treats `class_weight` as a
hyperparameter instead of a fixed assumption.

---

## 8. The duplicate measurement (Decision #35)

Phase 3 knew 26.8% of rows are exact duplicates. Here it was measured **across the split**:

> **8,505 of 23,842 test rows (35.67%) have an exact duplicate in the training set** (matching on all
> model features *plus* the target).

The split was **not** changed. This is a property of the dataset, not of the split, and deduplicating
would change an already-approved split and the class balance without evidence that those rows are
errors. Instead the project reacts in two places:

- **Phase 5 (Decision #36):** a duplicate-robust cross-validation with `GroupKFold`, where every set
  of identical rows stays inside a single fold. Group key = the **24 feature columns only** (target
  excluded), which is stricter — it prevents a row from validating on something the model cannot
  distinguish from its training data.
- **Phase 6 (Decision #37):** report test metrics **twice** — full test set (23,842 rows) *and* the
  deduplicated subset (23,842 − 8,505 = **15,337** rows) — with row counts and class balance shown for
  both.

---

## 9. Decisions taken in this phase (#28–#35)

| # | Decision |
|---|---|
| 28 | Model features = the 26 booking-time columns; forbidden list enforced by `assert_no_forbidden` |
| 29 | Five engineered features created and verified; `is_weekend_arrival` rejected |
| 30 | Stratified 80/20 split, seed 42; indices persisted to `split_indices.csv` |
| 31 | Median / most-frequent imputation, `OneHotEncoder(min_frequency=0.001, handle_unknown="ignore")`, `StandardScaler` only for LR — all inside the pipeline |
| 32 | Skewed numerics kept raw; ADR not capped (p99 test moved F1 by +0.0004) |
| 33 | No resampling; no class weights locked in — they are tuning/ threshold questions |
| 34 | **Final feature set V7 = 24 features** (16 numeric + 8 categorical) |
| 35 | Duplicate overlap measured: 8,505 / 23,842 (35.67%); split kept; sensitivity checks scheduled |

---

## 10. What we deliberately did **not** do

- Did not score the test set. Not once.
- Did not fit any imputer, encoder or scaler on the full dataset — everything is inside the pipeline,
  so it learns per fold.
- Did not choose features by intuition; every inclusion and exclusion is a measured row in §6.
- Did not delete duplicates, cap ADR, log-transform counts, or resample — each was either measured and
  rejected, or deferred with a reason.
- Did not hand-build interaction terms for the linear model (that would have been a different
  experiment, and the pipeline comparison in Phase 5 handles model capability instead).

---

## 11. The 45-second version

> "Phase 4 freezes the modeling input. X is 24 booking-time features, y is `is_canceled`, and the
> forbidden columns are excluded by an assertion in the code, not just by discipline. The split is
> stratified 80/20 with seed 42 — 95,366 training rows and 23,842 test rows, both 37.08% cancelled —
> and the row indices are saved to disk so every later phase reuses exactly the same split.
> Preprocessing is a pipeline: median imputation for numbers, most-frequent for categories, one-hot
> encoding with a 0.1% merge threshold and unknown-category tolerance, and scaling only for the
> logistic regression. I then tested nine feature-set variants with cross-validation on the training
> rows. Logistic regression was flat at ~0.70 across all of them, while random forest moved by about a
> percentage point: it gains from replacing the night and guest components with totals, and loses
> 0.5–0.8 pp if the arrival date fields are removed. The chosen set is V7 with 24 features — it ties
> the best F1 within fold noise and leads on ROC-AUC and PR-AUC. I also measured that 35.67% of the
> test rows have an exact copy in train, which is why Phase 5 adds a grouped cross-validation and
> Phase 6 reports the test set twice."

---

## 12. If the professor asks…

**"Why 24 features and not all available columns?"**
Because each column has a cost: more dimensions, more overfitting risk, more to explain in the app, and
more chances to include something that is not truly known at booking time. The 24 were chosen by
measured ablation, not preference. Also, more features are not automatically better — V1 with 28
features scored the same as V0 with 26, and V6 with 22 scored *worse* than V7 with 24, because those
two lost real signal.

**"Why replace the stay-night and guest components with totals?"**
`total_nights = weekend + week nights` and `total_guests = adults + children + babies` are **exact
linear combinations** of their parts. Keeping both the parts and the total gives the model redundant
directions and makes linear coefficients unstable. Keeping the total alone keeps the information and
removes the dependency — and it measured slightly better for Random Forest (+0.12 pp).

**"V3 scored higher on F1. Why did you not choose it?"**
Because 0.04 pp is not a signal, it is noise — the fold-to-fold standard deviation is 0.22 pp, five
times larger. V7 is also better on both secondary metrics and uses one fewer feature. The selection
rule agreed in advance was F1 first, ties to the simpler model, and this is exactly a tie.

**"Why 0.1% for `min_frequency`?"**
Because it is the threshold that touches only junk. Below 0.1% there are exactly three levels — two
`Undefined` values with 2 and 5 rows, and `reserved_room_type=L` with 6. At 1% we would have merged
nine informative levels, including the 162-row `Refundable` deposit category that Phase 3 showed is a
genuine group. It is a small number chosen from the data's own category sizes, not a default.

**"Isn't `min_frequency` itself a leakage risk?"**
Good instinct. It is a learned parameter of the encoder, and because the encoder lives **inside** the
pipeline, it is re-fitted on each training fold — the validation rows never influence it. Nothing in
Phase 4 computes a statistic on the full dataset.

**"Why does only the logistic regression get scaling?"**
Distance- and gradient-based models need comparable feature scales; `lead_time` in hundreds versus
`is_repeated_guest` in 0/1 would distort the optimisation. Trees only compare a feature to a threshold
within that feature, so monotone rescaling changes nothing. Scaling them would add cost and risk for
zero benefit (Decision #6).

**"Why no SMOTE? Only 37% are cancelled."**
Because 37% is not a rare class. SMOTE synthesises minority rows, which is justified when the minority
is a few percent and the model cannot learn it — not here. And more importantly, the imbalance
question is not primarily about the training distribution: Phase 4 measured that
`class_weight='balanced'` raised F1 from 0.6990 to 0.7139 **while ROC-AUC stayed exactly 0.8513**,
i.e. the ranking did not improve, only the cut-off moved. So the honest treatment is to tune the
weight in Phase 5 and fix the threshold in Phase 6 from training-only OOF scores (Decision #42),
not to synthesise rows now.

**"What is `arrival_date_year` doing in the model if the app can't ask for it?"**
It is kept because removing the date fields cost 0.5–0.8 pp of F1, so the model genuinely uses them.
But it is a known limitation, already recorded: the model was trained on 2015–2017 arrivals, and in
the app the year will be supplied as a recent value while the report states the training window. The
honest framing is "the model has learned this period's seasonality", not "year causes cancellations".

**"How do you know the test set was not touched?"**
Because the split indices are on disk and every phase loads `split == "train"` rows; the test rows are
only ever *counted* (for the duplicate measurement and for reporting row counts), never fitted or
scored. Phase 6 will do the single evaluation. The same is true in Phase 5.

**"What took the most time in this phase?"**
The ablation: nine variants × two models × five folds, all on 95,366 rows. It is also the part that
makes the feature choices defensible, so it was worth the runtime.

---

## 13. What to show in the presentation

1. The ablation table (§6) — nine rows, one decision. Point at the 0.22 pp noise column when someone
   asks why V7 and not V3.
2. The split numbers: 95,366 / 23,842, both 37.08% — one line that proves stratification.
3. `04_feature_variants_cv.png` — the visual version of the ablation.
4. The `class_weight` side experiment (§7) — the clearest example in the project of a measured
   alternative being rejected for a stated reason.
