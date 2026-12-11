"""Streamlit decision-support prototype for hotel cancellation risk.

The app loads only the saved pipeline and metadata; it never reads the dataset.
Booking staff enter raw booking fields; engineered features are derived with the
same `add_engineered_features` code used in training (src/features.py).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR
from src.explain import explain_rows, group_shap_values, phrase_for_group
from src.features import add_engineered_features, arrival_date_parts

st.set_page_config(page_title="Cancellation risk - decision support", layout="wide")


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODELS_DIR / "hotel_cancel_pipeline.joblib")
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    return pipeline, metadata


pipeline, meta = load_artifacts()
FEATURES = meta["features"]["numeric"] + meta["features"]["categorical"]
THRESHOLD = float(meta["threshold"])
MEDIANS = {key: value["median"] for key, value in meta["numeric_ranges"].items()}

st.title("Hotel cancellation risk - decision-support prototype")
st.info(
    "This is a decision-support prototype only. It does not cancel, reject or penalise any booking "
    "automatically - reservations staff make the final decision. No personal data is entered or stored."
)

with st.sidebar:
    st.header("About the model")
    st.write("**Three performance numbers (F1 for the canceled class):**")
    st.write("1. Deduplicated test: **0.6348**")
    st.write("2. Grouped CV: **0.7522**")
    st.write("3. Random-split test: **0.8012** - optimistic, inflated by duplicate bookings")
    st.write("Realistic performance on new bookings lies between the first two (0.6348 and 0.7522).")
    st.caption("Outputs are risk scores, not probabilities.")
    st.caption("Trained on 2015-2017 arrivals from two Portuguese hotels.")

errors: list[str] = []
warnings: list[str] = []

st.header("Booking details")

# Defaults come from the training data (stored in metadata.json) so the first
# screen shows a typical booking rather than a rare one.
DEFAULT_DATES = meta["default_dates"]


def median_of(column: str) -> int:
    return int(round(meta["numeric_ranges"][column]["median"]))


booking_date = st.date_input(
    "Booking date", dt.date.fromisoformat(DEFAULT_DATES["booking"]), key="booking_date"
)
arrival_date = st.date_input(
    "Arrival date", dt.date.fromisoformat(DEFAULT_DATES["arrival"]), key="arrival_date"
)
# A shareable demo link can preview a future-year booking, e.g. ?arrival_year=2026.
year_override = st.query_params.get("arrival_year")
if year_override and str(year_override).isdigit():
    try:
        arrival_date = arrival_date.replace(year=int(year_override))
    except ValueError:
        pass  # e.g. 29 February into a non-leap year

lead_time = st.number_input(
    "Lead time (days)", 0, 2000, int(DEFAULT_DATES["lead_time"]), key="lead_time"
)
weekend_nights = st.number_input(
    "Weekend nights", 0, 30, median_of("stays_in_weekend_nights"), key="weekend_nights"
)
week_nights = st.number_input(
    "Week nights", 0, 30, median_of("stays_in_week_nights"), key="week_nights"
)
adults = st.number_input("Adults", 0, 20, median_of("adults"), key="adults")
children = st.number_input("Children", 0, 20, median_of("children"), key="children")
babies = st.number_input("Babies", 0, 20, median_of("babies"), key="babies")
adr = st.number_input(
    "Average daily rate (adr)", -100.0, 100000.0,
    float(meta["numeric_ranges"]["adr"]["median"]), 1.0, key="adr",
)
previous_cancellations = st.number_input(
    "Previous cancellations", 0, 100, median_of("previous_cancellations"),
    key="previous_cancellations",
)
previous_bookings_not_canceled = st.number_input(
    "Previous bookings not canceled", 0, 100,
    median_of("previous_bookings_not_canceled"), key="previous_bookings_not_canceled",
)
days_in_waiting_list = st.number_input(
    "Days in waiting list", 0, 1000, median_of("days_in_waiting_list"),
    key="days_in_waiting_list",
)
parking = st.number_input(
    "Required car parking spaces", 0, 10,
    median_of("required_car_parking_spaces"), key="parking",
)
requests = st.number_input(
    "Total special requests", 0, 10,
    median_of("total_of_special_requests"), key="requests",
)
repeated = st.selectbox(
    "Repeated guest", [0, 1], index=median_of("is_repeated_guest"), key="repeated"
)
has_agent = st.selectbox(
    "Booked through a travel agent", [0, 1], index=median_of("has_agent"), key="has_agent"
)
has_company = st.selectbox(
    "Company booking", [0, 1], index=median_of("has_company"), key="has_company"
)


def categorical(label: str, column: str):
    known = list(meta["categories"][column])
    typical = meta["most_common"][column]
    choice = st.selectbox(
        label, known + ["Other..."], index=known.index(typical), key=f"sel_{column}"
    )
    if choice == "Other...":
        custom = st.text_input(f"Enter value for {label}", key=f"custom_{column}")
        value = custom.strip()
        if not value:
            errors.append(f"{label} is required when 'Other...' is selected.")
        elif value not in known:
            warnings.append(
                f"Unknown category '{value}' for {label}: the model ignores unseen categories "
                "(they become all-zero indicators), so treat this score with caution."
            )
        return value
    return choice


hotel = categorical("Hotel", "hotel")
meal = categorical("Meal", "meal")
market_segment = categorical("Market segment", "market_segment")
reserved_room_type = categorical("Reserved room type", "reserved_room_type")
deposit_type = categorical("Deposit type", "deposit_type")
customer_type = categorical("Customer type", "customer_type")

# --- business-logic validation ---
total_guests = int(adults + children + babies)
total_nights = int(weekend_nights + week_nights)
if total_guests <= 0:
    errors.append("Total guests must be at least 1 (adults + children + babies).")
if adr < 0:
    errors.append("Average daily rate cannot be negative.")
if total_nights == 0:
    warnings.append("Zero total nights: this is unusual and may be a data-entry error; please check.")

NUMERIC_INPUTS = {
    "lead_time": lead_time, "adr": adr, "stays_in_weekend_nights": weekend_nights,
    "stays_in_week_nights": week_nights, "adults": adults, "children": children,
    "babies": babies, "previous_cancellations": previous_cancellations,
    "previous_bookings_not_canceled": previous_bookings_not_canceled,
    "days_in_waiting_list": days_in_waiting_list,
    "required_car_parking_spaces": parking, "total_of_special_requests": requests,
    "arrival_date_year": arrival_date_parts(arrival_date)["arrival_date_year"],
    "arrival_date_week_number": arrival_date_parts(arrival_date)["arrival_date_week_number"],
}
for column, value in NUMERIC_INPUTS.items():
    bounds = meta["numeric_ranges"].get(column)
    if bounds and not (bounds["min"] <= float(value) <= bounds["max"]):
        warnings.append(
            f"{column} = {value} is outside the training range "
            f"({bounds['min']} to {bounds['max']}); treat the score with caution."
        )

implied_lead = (arrival_date - booking_date).days
if implied_lead < 0:
    errors.append("Arrival date must be on or after the booking date.")
elif abs(int(lead_time) - implied_lead) > 7:
    warnings.append(
        f"Lead time ({lead_time} days) differs from the {implied_lead} days implied by the "
        "booking and arrival dates; please check for consistency."
    )

if deposit_type == "Non Refund":
    warnings.append(
        "Non Refund is a dataset quirk: 99.45% of such bookings were canceled in the training data. "
        "It is not a business rule - please confirm with a human colleague."
    )
if int(lead_time) <= 7:
    warnings.append(
        "Short-lead booking (0-7 days): this is the model's weakest segment; "
        "63.5% of cancellations there were missed in evaluation."
    )
if arrival_date.year not in {2015, 2016, 2017}:
    warnings.append(
        f"Arrival year {arrival_date.year} is outside the training window 2015-2017. "
        "This prediction is an extrapolation: the model treats an unseen year like the "
        "latest year it saw (2017). Treat the score with extra caution."
    )

for message in warnings:
    st.warning(message)
for message in errors:
    st.error(message)
if errors:
    st.stop()

# --- build the model input from raw fields ---
raw = {
    "hotel": hotel, "meal": meal, "market_segment": market_segment,
    "reserved_room_type": reserved_room_type, "deposit_type": deposit_type,
    "customer_type": customer_type,
    "lead_time": lead_time, "stays_in_weekend_nights": weekend_nights,
    "stays_in_week_nights": week_nights, "adults": adults, "children": children,
    "babies": babies, "is_repeated_guest": repeated,
    "previous_cancellations": previous_cancellations,
    "previous_bookings_not_canceled": previous_bookings_not_canceled,
    "days_in_waiting_list": days_in_waiting_list, "adr": adr,
    "required_car_parking_spaces": parking, "total_of_special_requests": requests,
    "has_agent": has_agent, "has_company": has_company,
}
raw.update(arrival_date_parts(arrival_date))
processed = add_engineered_features(pd.DataFrame([raw]))
X = processed[FEATURES]

score = float(pipeline.predict_proba(X)[0, 1])
st.subheader("Result")
st.metric("Cancellation risk score", f"{score:.3f}")
st.caption(
    f"At the fixed threshold {THRESHOLD:.1f}, this is a "
    f"{'higher' if score >= THRESHOLD else 'lower'} risk booking. "
    "This is a risk score, not a probability."
)

# --- SHAP explanation using the Phase 7 helper ---
try:
    result = explain_rows(pipeline, X, FEATURES)
    group_names, grouped = group_shap_values(result["shap_by_feature"][0], FEATURES)
    order = np.argsort(grouped[0])
    row = processed.iloc[0]
    raising = [phrase_for_group(group_names[j], row, MEDIANS) for j in order[-3:][::-1]]
    lowering = [phrase_for_group(group_names[j], row, MEDIANS) for j in order[:3]]
    st.subheader("Main factors for this booking")
    st.write("**Raises the risk score:** " + "; ".join(raising))
    st.write("**Lowers the risk score:** " + "; ".join(lowering))
    st.caption(
        "These are associations the model uses, not causes of cancellation. "
        "SHAP values are log-odds of the risk score. The five arrival-date columns "
        "are shown together as 'arrival date / season' above."
    )
    with st.expander("Technical details (all 24 per-feature SHAP values, log-odds)"):
        detail = pd.DataFrame({
            "feature": FEATURES,
            "shap_value": result["shap_by_feature"][0],
        })
        detail = detail.iloc[
            detail["shap_value"].abs().sort_values(ascending=False).index
        ]
        st.dataframe(detail, width="stretch")
except Exception as exc:  # never crash the app on an explanation failure
    st.warning(f"Explanation unavailable for this input: {type(exc).__name__}")
