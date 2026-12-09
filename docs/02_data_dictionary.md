# Data Dictionary — Hotel Booking Demand

Source: Kaggle "Hotel Booking Demand" dataset (see `data/README.md`). Descriptions below are based on dataset documentation plus Phase 1–3 evidence. Statuses reflect current team decisions (see `docs/03_decisions_log.md`).

## Column reference (all 32 columns)

| Column | Description | Type | Known at booking? | Status | Notes |
|---|---|---|---|---|---|
| `hotel` | Hotel type/name category (City Hotel or Resort Hotel). | categorical | Yes | FEATURE | Confirmed in Phase 1: 2 categories (`City Hotel`, `Resort Hotel`). |
| `is_canceled` | Whether the booking was cancelled (1) or not (0). | integer/binary | No (outcome) | TARGET | Prediction target. |
| `lead_time` | Number of days between booking entry date and arrival date. | integer | Yes | FEATURE | Strong candidate predictor; check distribution/outliers. |
| `arrival_date_year` | Arrival year. | integer | Yes | FEATURE | Useful for seasonality/time checks; consider time-based evaluation. |
| `arrival_date_month` | Arrival month name. | categorical | Yes | FEATURE | Seasonality signal; encode consistently. |
| `arrival_date_week_number` | Week number of arrival date (1-53). | integer | Yes | FEATURE | Seasonality proxy; confirmed present in Phase 1. |
| `arrival_date_day_of_month` | Day of month of arrival. | integer | Yes | FEATURE | May have weak signal; keep if justified. |
| `stays_in_weekend_nights` | Number of weekend nights (Sat/Sun) in the booking. | integer | Yes | FEATURE | Can derive total nights. |
| `stays_in_week_nights` | Number of week nights (Mon-Fri) in the booking. | integer | Yes | FEATURE | Can derive total nights. |
| `adults` | Number of adults. | integer | Yes | FEATURE | Check for zero-guest rows. |
| `children` | Number of children. | integer (after cleaning) | Yes | FEATURE | Raw had 4 missing values and float dtype; Phase 2 filled missing with 0 and cast to int (Decision #23). |
| `babies` | Number of babies. | integer | Yes | FEATURE | Check rare/nonzero distribution. |
| `meal` | Meal package booked (e.g., BB, HB, FB, SC). | categorical | Yes | FEATURE | `Undefined` and `SC` both meant no meal package; Phase 2 standardized `Undefined -> SC` (Decision #24). |
| `country` | Guest country of origin (ISO-like code). | categorical | Uncertain (possible check-in recording) | FORBIDDEN (default) | Excluded by default (Decision #16). Phase 3 investigated: 177 countries, 488 missing (0.41%), PRT dominates (40,684). Kept excluded after evidence (Decision #27); do not add without a new approved decision. |
| `market_segment` | Market segment designation (e.g., Online TA, Corporate, Groups). | categorical | Yes | FEATURE | Confirmed in Phase 1/3. Related to `distribution_channel` (overlap/redundancy noted in Phase 3); handle carefully in Phase 4. |
| `distribution_channel` | Distribution channel (e.g., TA/TO, Direct, Corporate). | categorical | Yes | FEATURE | Confirmed in Phase 1/3. Related to `market_segment`; redundancy checked in Phase 3 (keep both as candidates for Phase 4, decide with evidence). |
| `is_repeated_guest` | Whether guest is a repeated guest (1) or not (0). | integer/binary | Yes | FEATURE | Check class frequency. |
| `previous_cancellations` | Number of previous bookings cancelled by the customer before current booking. | integer | Yes | FEATURE | Historical signal; check leakage-like semantics carefully (must be known at booking). |
| `previous_bookings_not_canceled` | Number of previous bookings not cancelled by the customer before current booking. | integer | Yes | FEATURE | Historical signal; check distribution. |
| `reserved_room_type` | Reserved room type code (anonymized). | categorical | Yes | FEATURE | Anonymized category; do not interpret as size/quality without evidence. |
| `assigned_room_type` | Assigned room type code (anonymized). | categorical | No (assigned at check-in) | FORBIDDEN | Post-booking/at-check-in info; cancelled bookings may not have a real assignment. |
| `booking_changes` | Number of changes/amendments made to the booking. | integer | No (can change after confirmation) | FORBIDDEN | Post-booking information: accumulates between booking and arrival/cancellation. Excluded by team decision (Setup). |
| `deposit_type` | Deposit type (No Deposit, Non Refund, Refundable etc.). | categorical | Yes | FEATURE | Strong business signal; verify category names. |
| `agent` | Travel agency ID. | categorical ID (often numeric-coded) | Usually at booking (verify) | FORBIDDEN (raw ID) | Raw ID was high-cardinality/missing (Phase 1: 13.69% missing, 333 IDs). Phase 2 created `has_agent` and dropped raw `agent` from cleaned data (Decisions #17/#25). |
| `company` | Company ID. | categorical ID (often numeric-coded) | Usually at booking (verify) | FORBIDDEN (raw ID) | Raw ID was mostly missing/high-cardinality (Phase 1: 94.31% missing, 352 IDs). Phase 2 created `has_company` and dropped raw `company` from cleaned data (Decisions #17/#25). |
| `days_in_waiting_list` | Number of days the booking was in the waiting list before confirmation. | integer | Yes (known at confirmation) | FEATURE | Counts days before confirmation; treated as known at the prediction moment (booking confirmation). |
| `customer_type` | Customer type (e.g., Transient, Contract, Group). | categorical | Yes | FEATURE | Verify category meanings. |
| `adr` | Average Daily Rate (average price per night). | float | Yes (expected at booking) | FEATURE | Phase 2 removed 1 negative row (-6.38) and 1 isolated extreme row (5400; gap 4890 to next highest 510) as fixed evidence-based invalid values (Decisions #21/#22). No capping applied to remaining high values. |
| `required_car_parking_spaces` | Number of car parking spaces requested. | integer | Yes | FEATURE | Check distribution; mostly small integers. |
| `total_of_special_requests` | Number of special requests made by the customer. | integer | Yes (booking-time/booking-related signal) | FEATURE | Treated as booking-time signal; Phase 3 showed strong negative association with cancellation (evidence). |
| `reservation_status` | Final reservation status (Canceled, Check-Out, No-Show). | categorical | No (outcome) | FORBIDDEN | Direct leakage / outcome label. Used only as a labeled diagnostic in Phase 3 EDA (Decision #26), never as a feature. |
| `reservation_status_date` | Date when last reservation status was set. | date | No (post-outcome) | FORBIDDEN | Post-outcome leakage. |

## Known data-quality issues (Phase 1 evidence; Phase 2 handling)
- Missing values (raw): `children` 4, `country` 488, `agent` 16,340, `company` 112,593.
- Zero-guest rows (`adults + children + babies = 0`): 180 rows (raw) — **dropped in Phase 2** (Decision #20).
- `adr`: 1 negative value (-6.38) and 1 extreme isolated outlier (5400) — **both dropped in Phase 2** (Decisions #21/#22); other high ADR values kept (no capping).
- `meal`: `Undefined` and `SC` mean no meal package — **standardized `Undefined -> SC` in Phase 2** (Decision #24).
- Exact duplicate rows: 31,994 in raw; 31,997 remain in cleaned data — **kept** (Decision #18, no booking ID). Duplicate-robust `GroupKFold` check in Phase 5 (Decision #36); Phase 6 reports the full test set and the deduplicated subset (15,337 rows) side by side (Decision #37).
- Class balance (cleaned): 62.92% not canceled / 37.08% canceled.
- Time shift: cancellation behavior differs across years/months (Phase 3 evidence) — keep time-based split check in Phase 6.

## Notes
- This dictionary started in Phase 1 and has been updated with Phase 1–3 evidence/decisions. Update descriptions/types/statuses only with evidence and log any change in `docs/03_decisions_log.md`.
- "Known at booking?" / prediction moment means available at booking confirmation (before the final outcome and before post-confirmation changes). Anything that can change after confirmation is treated as forbidden.
- Team decisions applied: `booking_changes` is FORBIDDEN; `days_in_waiting_list` is a FEATURE; `country` remains FORBIDDEN by default after Phase 3 investigation (Decision #27); raw `agent`/`company` were replaced by `has_agent`/`has_company` in Phase 2 (Decision #25) and raw IDs were dropped from the cleaned dataset.
- `reservation_status` was used only as a labeled leakage/data-quality diagnostic during Phase 3 EDA (Decision #26), never as a feature.
