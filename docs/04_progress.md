# Progress — Hotel Cancellation Risk Manager

## Current Phase
**Phase 1 complete (initial pass). Next: Phase 2 — Data Cleaning (plan first, then implement).**

## Done
- Created project folder structure (`docs/`, `data/raw/`, `data/processed/`, `notebooks/`, `src/`, `models/`, `reports/figures/`, `app/`).
- Added `.gitkeep` files for empty tracked folders (`data/raw/`, `data/processed/`, `models/`, `reports/figures/`).
- Wrote setup documentation: `AGENTS.md`, `README.md`, `requirements.txt`, `.gitignore`, and all `docs/` starter files.
- Wrote `src/config.py` with paths, constants, target, forbidden columns, and DECIDE columns.
- Created placeholder module files in `src/` and `app/streamlit_app.py` (docstring + TODO only).
- Confirmed dataset is present at `data/raw/hotel_bookings.csv` (raw file not modified).
- Recorded confirmed license in `data/README.md` (CC BY 4.0, Kaggle page + Antonio et al. 2019 citation).
- Created and executed `notebooks/01_problem_and_data_understanding.ipynb` (Phase 1 only).
- Saved target-balance figure to `reports/figures/01_target_balance.png`.
- Verified setup decisions #10–#19 against Phase 1 evidence; no contradictions found (timing assumptions documented where the CSV snapshot cannot fully prove them).

## Next Steps (Phase 2)
1. Propose a short Phase 2 plan (before any code): missing-value handling, duplicate policy, invalid values (`meal` standardization, zero-guest rows, negative ADR), outlier strategy, and what evidence to show before/after.
2. Get human approval for any cleaning choice with alternatives (especially zero-guest rows, ADR treatment, and how to treat `children` missingness/type).
3. Create `notebooks/02_data_cleaning.ipynb` (after plan approval) and keep cleaning reproducible.
4. Implement reusable cleaning helpers in `src/cleaning.py` only where it improves readability/reuse.
5. Save cleaned output to `data/processed/` (never modify `data/raw/`).
6. Log every cleaning decision in `docs/03_decisions_log.md` and update report/progress/requirements at session end.

## Open Questions
- **Decided (Decision #14), Phase 1 evidence consistent:** `booking_changes` is FORBIDDEN (post-booking). No contradiction observed; keep excluded.
- **Decided (Decision #15), Phase 1 evidence consistent:** `days_in_waiting_list` kept as FEATURE (known at confirmation). Distribution plausible (mostly 0, non-zero tail). Reconfirm only if Phase 2 reveals anomalies.
- **Decided (Decision #16), verify with evidence in Phase 3:** `country` remains FORBIDDEN by default. Phase 1 confirmed high cardinality (177) and 0.41% missingness; investigate cancellation rate by country in Phase 3 EDA before any reconsideration.
- **Decided (Decision #17), Phase 1 evidence consistent:** `agent`/`company` raw IDs excluded; replace with `has_agent`/`has_company` in Phase 2/4. Phase 1 confirmed sparsity/high cardinality (`agent` 13.69% missing, 333 IDs; `company` 94.31% missing, 352 IDs).
- **Decided (Decision #18), verify with evidence in Phase 2:** Keep exact duplicates (conservative). Phase 1 found 31,994 exact duplicate rows (26.80%); Phase 2 must report this clearly and Phase 6 must run a deduplicated-test sanity check.
- **Phase 2 decision needed:** How to handle 180 zero-guest rows (`adults+children+babies == 0`) — drop, keep, or flag? (needs options + human approval)
- **Phase 2 decision needed:** How to handle `adr` outliers/invalid values (1 negative, extreme high values) — cap/remove/transform? (needs options + human approval)
- **Phase 2 decision needed:** How to handle `children` missingness (4 rows) and dtype (float due to missing) — impute/fill rule? (needs options + human approval)

## Session History
- 2026-03-11: Setup session completed (project structure + documentation + placeholders created; no analysis started).
- 2026-03-11: Applied team setup decisions (prediction moment = booking confirmation; resolved DECIDE columns; updated config/docs/log; no analysis started).
- 2026-04-09: Phase 1 completed (data understanding only). Recorded CC BY 4.0 license in `data/README.md`; created/executed `notebooks/01_problem_and_data_understanding.ipynb`; saved `reports/figures/01_target_balance.png`; documented evidence (119,390x32, 37.04% canceled, missingness/duplicates/ADR/zero-guest risks, leakage/ID flags). No data cleaning or modeling performed.
