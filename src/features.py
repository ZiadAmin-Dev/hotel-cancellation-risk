"""Feature engineering and feature-set definitions for the Hotel Cancellation Risk Manager.

All choices follow the Phase 4 plan and are logged in docs/03_decisions_log.md.
Transforms here are deterministic (no learned parameters) and safe to use before or
inside a scikit-learn Pipeline.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FORBIDDEN_COLUMNS, RANDOM_STATE, TARGET, TEST_SIZE

# --- Allowed base columns (booking-time, not forbidden, not target) ---
# Confirmed against data/processed/hotel_bookings_clean.csv (119,208 x 32).
CATEGORICAL_COLS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

NUMERIC_COLS = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "has_agent",
    "has_company",
]

# Feature-set variants used in the Phase 4 ablation (Section F).
V0_NUMERIC = list(NUMERIC_COLS)
V0_CATEGORICAL = list(CATEGORICAL_COLS)

V1_NUMERIC = V0_NUMERIC + ["has_previous_cancellation"]
V1_CATEGORICAL = V0_CATEGORICAL + ["arrival_weekday"]

V2_NUMERIC = V1_NUMERIC + ["has_children"]
V2_CATEGORICAL = list(V1_CATEGORICAL)

V3_NUMERIC = [
    c for c in V1_NUMERIC
    if c not in {
        "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies",
    }
] + ["total_nights", "total_guests"]
V3_CATEGORICAL = list(V1_CATEGORICAL)

V4_NUMERIC = list(V1_NUMERIC)
V4_CATEGORICAL = [c for c in V1_CATEGORICAL if c != "distribution_channel"]

V5_NUMERIC = [
    c for c in V1_NUMERIC
    if c not in {"arrival_date_year", "arrival_date_week_number", "arrival_date_day_of_month"}
]
V5_CATEGORICAL = list(V1_CATEGORICAL)

_DATE_FIELDS = {"arrival_date_year", "arrival_date_week_number", "arrival_date_day_of_month"}
_NIGHT_GUEST_COMPONENTS = {
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
}

# V6-V8 combine the two winning changes (totals swap, date/channel drops) to avoid
# choosing a final set that is knowingly worse than an untested combination.
V6_NUMERIC = [c for c in V1_NUMERIC if c not in _NIGHT_GUEST_COMPONENTS and c not in _DATE_FIELDS] + [
    "total_nights", "total_guests",
]
V6_CATEGORICAL = list(V1_CATEGORICAL)

V7_NUMERIC = [c for c in V1_NUMERIC if c not in _NIGHT_GUEST_COMPONENTS] + ["total_nights", "total_guests"]
V7_CATEGORICAL = [c for c in V1_CATEGORICAL if c != "distribution_channel"]

V8_NUMERIC = list(V6_NUMERIC)
V8_CATEGORICAL = [c for c in V1_CATEGORICAL if c != "distribution_channel"]

FEATURE_SETS = {
    "V0_base_26": (V0_NUMERIC, V0_CATEGORICAL),
    "V1_engineered_core": (V1_NUMERIC, V1_CATEGORICAL),
    "V2_add_has_children": (V2_NUMERIC, V2_CATEGORICAL),
    "V3_totals_swap": (V3_NUMERIC, V3_CATEGORICAL),
    "V4_drop_distribution_channel": (V4_NUMERIC, V4_CATEGORICAL),
    "V5_drop_arrival_granularity": (V5_NUMERIC, V5_CATEGORICAL),
    "V6_totals_no_date": (V6_NUMERIC, V6_CATEGORICAL),
    "V7_totals_no_channel": (V7_NUMERIC, V7_CATEGORICAL),
    "V8_totals_no_date_no_channel": (V8_NUMERIC, V8_CATEGORICAL),
}

# Approved final feature set (Decision #34): use these names in Phase 5 and the app.
FINAL_FEATURE_SET = "V7_totals_no_channel"
FINAL_NUMERIC, FINAL_CATEGORICAL = FEATURE_SETS[FINAL_FEATURE_SET]
FINAL_FEATURES = FINAL_NUMERIC + FINAL_CATEGORICAL


def assert_no_forbidden(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Raise if any forbidden column or the target appears in the feature list."""
    bad = [c for c in feature_cols if c in set(FORBIDDEN_COLUMNS) | {TARGET}]
    if bad:
        raise ValueError(f"Forbidden/target columns found in features: {bad}")
    missing = [c for c in feature_cols if c not in df.columns and c not in {
        "has_previous_cancellation", "arrival_weekday", "has_children",
        "total_nights", "total_guests",
    }]
    if missing:
        raise ValueError(f"Feature columns not present in df (and not engineered): {missing}")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic, booking-time engineered features.

    New columns (all derivable at booking confirmation):
    - has_previous_cancellation: 1 if previous_cancellations > 0 else 0
    - arrival_weekday: day name parsed from arrival year/month/day (English)
    - has_children: 1 if (children + babies) > 0 else 0
    - total_nights: stays_in_weekend_nights + stays_in_week_nights
    - total_guests: adults + children + babies

    The function copies the input and never modifies it in place.
    """
    out = df.copy()
    out["has_previous_cancellation"] = (out["previous_cancellations"] > 0).astype(int)

    arrival_date = pd.to_datetime(
        out["arrival_date_day_of_month"].astype(str)
        + " "
        + out["arrival_date_month"].astype(str)
        + " "
        + out["arrival_date_year"].astype(str),
        format="%d %B %Y",
        errors="raise",
    )
    out["arrival_weekday"] = arrival_date.dt.day_name()
    out["has_children"] = ((out["children"] + out["babies"]) > 0).astype(int)
    out["total_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["total_guests"] = out["adults"] + out["children"] + out["babies"]
    return out


def arrival_date_parts(value) -> dict:
    """Derive the raw arrival date columns from a date chosen in the app.

    Verified on all 119,208 cleaned rows: `arrival_weekday` matches `strftime('%A')`
    100%, and `arrival_date_week_number` matches `strftime('%U') + 1` for 2015-2016
    but plain `strftime('%U')` for 2017. The dataset is inconsistent across years;
    we replicate that convention, using the 2017 rule for any later year supplied by
    the app. See Decision #47.
    """
    import datetime as _dt

    if isinstance(value, str):
        value = pd.to_datetime(value).date()
    elif hasattr(value, "date") and not isinstance(value, _dt.date):
        value = value.date()
    year = int(value.year)
    return {
        "arrival_date_year": year,
        "arrival_date_month": value.strftime("%B"),
        "arrival_date_week_number": int(value.strftime("%U")) + (1 if year < 2017 else 0),
        "arrival_date_day_of_month": int(value.day),
    }


def get_xy(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]):
    """Return (X, y) for a given feature set, after asserting safety."""
    feature_cols = list(numeric_cols) + list(categorical_cols)
    assert_no_forbidden(df, feature_cols)
    X = df[feature_cols].copy()
    y = df[TARGET].copy()
    return X, y


def make_stratified_split(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Stratified train/test split on the target. Returns X_train, X_test, y_train, y_test, idx_train, idx_test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    idx = df.index
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, idx_train, idx_test
