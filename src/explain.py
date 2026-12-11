"""Phase 7 SHAP helpers shared by the notebook and the Phase 8 Streamlit app.

Keep this small: it only (1) runs a TreeExplainer on the fitted XGBoost booster,
(2) maps the 65 one-hot encoded columns back to the 24 booking-time features, and
(3) checks that SHAP values + base value reconstruct the model margin.

Units: SHAP values are in the model's raw margin (log-odds) space. Because the
locked model uses `scale_pos_weight=1.7`, that margin is deliberately shifted, so
these values explain a *risk score*, not a probability (Decision #43).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from shap import TreeExplainer

# The five date columns are one business concept ("arrival date / season") for
# staff-facing explanations; their individual SHAP values remain available.
DATE_FEATURES = [
    "arrival_date_year", "arrival_date_month", "arrival_date_week_number",
    "arrival_date_day_of_month", "arrival_weekday",
]
CATEGORICAL_LABELS = {
    "hotel": "hotel", "arrival_date_month": "arrival month", "meal": "meal",
    "market_segment": "market segment", "reserved_room_type": "reserved room type",
    "deposit_type": "deposit type", "customer_type": "customer type",
    "arrival_weekday": "arrival weekday",
}


def one_hot_to_original_map(preprocessor, original_cols: list[str]) -> list[str]:
    """One entry per encoded column: the original booking feature it came from.

    One-hot columns are named like ``deposit_type_Non Refund``; numeric columns
    keep their own name. Prefixes emitted by ColumnTransformer are stripped.
    """
    mapping = []
    for name in preprocessor.get_feature_names_out():
        clean = name
        for prefix in ("num__", "cat__"):
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
        hit = next((c for c in original_cols if clean == c), None)
        if hit is None:
            hit = next((c for c in original_cols if clean.startswith(c + "_")), None)
        if hit is None:
            raise ValueError(f"cannot map encoded column {name!r} to a source feature")
        mapping.append(hit)
    return mapping


def _positive_class_shap(values):
    """XGBoost may return (rows, features, classes); keep the positive class."""
    if getattr(values, "ndim", 2) == 3:
        return values[:, :, -1]
    return values


def explain_rows(pipeline, X: pd.DataFrame, original_feature_cols: list[str]) -> dict:
    """Explain rows of a fitted pipeline and aggregate SHAP to the original features.

    Returns a dict with ``shap_by_feature`` (rows x 24, log-odds), ``base_value``,
    ``X_encoded``, ``mapping``, ``margin`` and ``max_reconstruction_error``.
    """
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    X_encoded = preprocess.transform(X)

    explainer = TreeExplainer(model)
    raw_shap = explainer.shap_values(X_encoded)
    encoded_shap = np.asarray(_positive_class_shap(raw_shap))

    base = explainer.expected_value
    if isinstance(base, (np.ndarray, list)):
        base = base[-1]
    base = float(base)

    mapping = one_hot_to_original_map(preprocess, original_feature_cols)
    position = {col: i for i, col in enumerate(original_feature_cols)}
    aggregated = np.zeros((encoded_shap.shape[0], len(original_feature_cols)))
    for encoded_col, source in enumerate(mapping):
        aggregated[:, position[source]] += encoded_shap[:, encoded_col]

    margin = model.get_booster().predict(
        xgb.DMatrix(X_encoded), output_margin=True,
    )
    error = float(np.max(np.abs((base + aggregated.sum(axis=1)) - margin)))

    return {
        "shap_by_feature": aggregated,
        "base_value": base,
        "encoded_shap": encoded_shap,
        "X_encoded": X_encoded,
        "mapping": mapping,
        "margin": margin,
        "max_reconstruction_error": error,
        "explainer": explainer,
    }


def group_shap_values(values, feature_cols: list[str]) -> tuple[list[str], np.ndarray]:
    """Sum the five date features into one staff-facing factor.

    Returns (group_names, grouped_values); the original per-feature values are
    never discarded, so the app can show them in a technical expander.
    """
    position = {col: i for i, col in enumerate(feature_cols)}
    matrix = np.atleast_2d(np.asarray(values))
    groups = [("arrival date / season", DATE_FEATURES)]
    groups += [(col, [col]) for col in feature_cols if col not in DATE_FEATURES]
    grouped = np.column_stack([
        matrix[:, [position[col] for col in members]].sum(axis=1)
        for _, members in groups
    ])
    return [name for name, _ in groups], grouped


def phrase_for_group(name: str, row: pd.Series, train_medians: dict | None = None) -> str:
    """Plain-language phrase for a grouped factor, including its actual value."""
    if name == "arrival date / season":
        return "arrival date / season: %s %d, %d" % (
            row["arrival_date_month"], row["arrival_date_day_of_month"], row["arrival_date_year"],
        )
    return plain_phrase(name, row[name], train_medians)


def plain_phrase(feature: str, value, train_medians: dict | None = None) -> str:
    """Short, non-causal wording for a feature value, shared by notebook and app."""
    if feature in CATEGORICAL_LABELS:
        return "%s: %s" % (CATEGORICAL_LABELS[feature], value)
    if feature == "lead_time":
        return "a long lead time" if value > train_medians["lead_time"] else "a short lead time"
    if feature == "adr":
        return "a high daily rate" if value > train_medians["adr"] else "a low daily rate"
    if feature == "total_of_special_requests":
        return "special requests" if value > 0 else "no special requests"
    if feature == "required_car_parking_spaces":
        return "a parking request" if value > 0 else "no parking request"
    if feature == "previous_cancellations":
        return "previous cancellations" if value > 0 else "no previous cancellations"
    if feature == "has_previous_cancellation":
        return "a prior-cancellation indicator" if value == 1 else "no prior-cancellation indicator"
    if feature == "is_repeated_guest":
        return "a repeated guest" if value == 1 else "not a repeated guest"
    if feature == "total_nights":
        return "a long stay" if value > train_medians["total_nights"] else "a short stay"
    if feature == "total_guests":
        return "more guests" if value > train_medians["total_guests"] else "fewer guests"
    if feature == "days_in_waiting_list":
        return "time on the waiting list" if value > 0 else "no waiting-list time"
    if feature == "has_agent":
        return "a travel agent" if value == 1 else "no travel agent"
    if feature == "has_company":
        return "a company booking" if value == 1 else "no company"
    return feature.replace("_", " ")


def mean_abs_ranking(result: dict, original_feature_cols: list[str]) -> pd.DataFrame:
    """Global importance table, sorted by mean absolute SHAP value (log-odds)."""
    values = np.abs(result["shap_by_feature"])
    return (
        pd.DataFrame({
            "feature": original_feature_cols,
            "mean_abs_shap": values.mean(axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
