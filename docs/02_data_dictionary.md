# Data Dictionary — Hotel Booking Demand

Source: Kaggle "Hotel Booking Demand" dataset (see `data/README.md`). Descriptions below are based on the dataset documentation and common field meanings; uncertain items are marked **(verify in Phase 1)**.

## Column reference (all 32 columns)

| Column | Description | Type | Known at booking? | Status | Notes |
|---|---|---|---|---|---|
| `hotel` | Hotel type/name category (City Hotel or Resort Hotel). | categorical | Yes | FEATURE | Two categories (verify in Phase 1). |
| `is_canceled` | Whether the booking was cancelled (1) or not (0). | integer/binary | No (outcome) | TARGET | Prediction target. |
| `lead_time` | Number of days between booking entry date and arrival date. | integer | Yes | FEATURE | Strong candidate predictor; check distribution/outliers. |
| `arrival_date_year` | Arrival year. | integer | Yes | FEATURE | Useful for seasonality/time checks; consider time-based evaluation. |
| `arrival_date_month` | Arrival month name. | categorical | Yes | FEATURE | Seasonality signal; encode consistently. |
| `arrival_date_week_number` | Week number of arrival date (1-53). | integer | Yes | FEATURE | Seasonality proxy (verify range in Phase 1). |
| `arrival_date_day_of_month` | Day of month of arrival. | integer | Yes | FEATURE | May have weak signal; keep if justified. |
| `stays_in_weekend_nights` | Number of weekend nights (Sat/Sun) in the booking. | integer | Yes | FEATURE | Can derive total nights. |
| `stays_in_week_nights` | Number of week nights (Mon-Fri) in the booking. | integer | Yes | FEATURE | Can derive total nights. |
| `adults` | Number of adults. | integer | Yes | FEATURE | Check for zero-guest rows. |
| `children` | Number of children. | float/integer (may contain missing) | Yes | FEATURE | Known missing values; treat type carefully. |
| `babies` | Number of babies. | integer | Yes | FEATURE | Check rare/nonzero distribution. |
| `meal` | Meal package booked (e.g., BB, HB, FB, SC/Undefined). | categorical | Yes | FEATURE | `Undefined` and `SC` both mean no meal package (verify/standardize in Phase 2). |
| `country` | Guest country of origin (ISO-like code). | categorical | Uncertain (possible check-in recording) | FORBIDDEN (default) | Excluded by default due to possible check-in recording leakage and high cardinality. Investigate in Phase 3 EDA (cancellation rate by country and missingness); may revisit with evidence. |
| `market_segment` | Market segment designation (e.g., Online TA, Corporate). | categorical | Yes | FEATURE | Booking channel grouping (verify categories). |
| `distribution_channel` | Distribution channel (e.g., TA/TO, Direct). | categorical | Yes | FEATURE | Related to market segment; check redundancy. |
| `is_repeated_guest` | Whether guest is a repeated guest (1) or not (0). | integer/binary | Yes | FEATURE | Check class frequency. |
| `previous_cancellations` | Number of previous bookings cancelled by the customer before current booking. | integer | Yes | FEATURE | Historical signal; check leakage-like semantics carefully (must be known at booking). |
| `previous_bookings_not_canceled` | Number of previous bookings not cancelled by the customer before current booking. | integer | Yes | FEATURE | Historical signal; check distribution. |
| `reserved_room_type` | Reserved room type code (anonymized). | categorical | Yes | FEATURE | Anonymized category; do not interpret as size/quality without evidence. |
| `assigned_room_type` | Assigned room type code (anonymized). | categorical | No (assigned at check-in) | FORBIDDEN | Post-booking/at-check-in info; cancelled bookings may not have a real assignment. |
| `booking_changes` | Number of changes/amendments made to the booking. | integer | No (can change after confirmation) | FORBIDDEN | Post-booking information: accumulates between booking and arrival/cancellation. Excluded by team decision (Setup). |
| `deposit_type` | Deposit type (No Deposit, Non Refund, Refundable etc.). | categorical | Yes | FEATURE | Strong business signal; verify category names. |
| `agent` | Travel agency ID. | categorical ID (often numeric-coded) | Usually at booking (verify) | FORBIDDEN (raw ID) | Raw ID is high-cardinality/missing. Replace with binary `has_agent` flag in Phase 2/4, then drop raw `agent`. |
| `company` | Company ID. | categorical ID (often numeric-coded) | Usually at booking (verify) | FORBIDDEN (raw ID) | Raw ID is mostly missing/high-cardinality. Replace with binary `has_company` flag in Phase 2/4, then drop raw `company`. |
| `days_in_waiting_list` | Number of days the booking was in the waiting list before confirmation. | integer | Yes (known at confirmation) | FEATURE | Counts days before confirmation; treated as known at the prediction moment (booking confirmation). |
| `customer_type` | Customer type (e.g., Transient, Contract, Group). | categorical | Yes | FEATURE | Verify category meanings. |
| `adr` | Average Daily Rate (average price per night). | float | Yes (expected at booking) | FEATURE | Known data-quality issue: includes negative and extreme outlier values; clean/validate. |
| `required_car_parking_spaces` | Number of car parking spaces requested. | integer | Yes | FEATURE | Check distribution; mostly small integers. |
| `total_of_special_requests` | Number of special requests made by the customer. | integer | Yes (can be updated, verify) | FEATURE | Usually booking-related signal; confirm semantics in Phase 1. |
| `reservation_status` | Final reservation status (Canceled, Check-Out, No-Show). | categorical | No (outcome) | FORBIDDEN | Direct leakage / outcome label. |
| `reservation_status_date` | Date when last reservation status was set. | date | No (post-outcome) | FORBIDDEN | Post-outcome leakage. |

## Known data-quality issues (to check in Phase 2)
- Missing values: `children` (a few), `country` (some), `agent` (many), `company` (most rows).
- Rows with zero guests (`adults + children + babies = 0`): invalid bookings (verify count).
- `adr` (average daily rate): at least one negative value and at least one extreme outlier.
- `meal` has both `Undefined` and `SC`, which mean the same thing (no meal package).
- Many exact duplicate rows. There is **no booking ID**, so duplicates might be real separate bookings or data errors. Investigate, decide, and justify (do not drop silently).
- Class balance: roughly 37% cancelled (verify in Phase 1). Not severe imbalance, but confirm.
- Time shift: cancellation behavior may differ across years/months. Check in EDA and again in evaluation.

## Notes
- This dictionary is a starting point for Phase 1. Update descriptions/types/statuses only with evidence from the actual CSV and team decisions logged in `docs/03_decisions_log.md`.
- "Known at booking?" / prediction moment means available at booking confirmation (before the final outcome and before post-confirmation changes). Anything that can change after confirmation is treated as forbidden.
- Team setup decisions: `booking_changes` is FORBIDDEN; `days_in_waiting_list` is a FEATURE; `country` is excluded by default (FORBIDDEN for now, investigate in Phase 3); `agent`/`company` raw IDs are excluded and replaced by `has_agent`/`has_company` flags in Phase 2/4.
