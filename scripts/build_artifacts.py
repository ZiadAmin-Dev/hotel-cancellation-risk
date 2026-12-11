"""Build and verify the Phase 8 model artifact. Run from the project root.

The app itself never touches the dataset: this script is a one-off local build step.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE
from src.features import (
    FEATURE_SETS,
    FINAL_FEATURE_SET,
    FINAL_CATEGORICAL,
    FINAL_NUMERIC,
    add_engineered_features,
    get_xy,
)
from src.modeling import SPLIT_PATH, build_pipeline

COMPARE_CSV = ROOT / "reports" / "05_model_comparison.csv"
MODEL_PATH = MODELS_DIR / "hotel_cancel_pipeline.joblib"
META_PATH = MODELS_DIR / "metadata.json"
THRESHOLD = 0.5  # Decision #42 (computed 0.499975 on training-only OOF)

RAW_NUMERIC_INPUTS = [
    "lead_time", "arrival_date_year", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
    "required_car_parking_spaces", "total_of_special_requests", "has_agent", "has_company",
]
RAW_CATEGORICAL_INPUTS = [
    "hotel", "arrival_date_month", "meal", "market_segment", "reserved_room_type",
    "deposit_type", "customer_type",
]


def _json_number(value):
    v = float(value)
    return int(v) if v.is_integer() else round(v, 4)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    results = pd.read_csv(COMPARE_CSV)
    locked = results[(results["model"] == "XGBoost") & (results["stage"] == "tuned")].iloc[0]
    locked_params = ast.literal_eval(locked["search_best_params"])

    df = add_engineered_features(pd.read_csv(DATA_PROCESSED))
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]
    split = pd.read_csv(SPLIT_PATH)
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    dtrain = df.loc[train_idx].copy()
    dtest = df.loc[test_idx].copy()
    X_train, y_train = get_xy(dtrain, numeric, categorical)
    X_test, y_test = get_xy(dtest, numeric, categorical)

    print("fitting locked pipeline on", len(X_train), "training rows ...")
    pipeline = build_pipeline("XGBoost", locked_params).fit(X_train, y_train)
    joblib.dump(pipeline, MODEL_PATH)

    ranges = {
        col: {
            "min": _json_number(dtrain[col].min()),
            "max": _json_number(dtrain[col].max()),
            "median": _json_number(dtrain[col].median()),
        }
        for col in RAW_NUMERIC_INPUTS
    }
    categories = {
        col: [str(v) for v in sorted(dtrain[col].dropna().unique())]
        for col in RAW_CATEGORICAL_INPUTS
    }
    most_common = {
        col: str(dtrain[col].mode().iloc[0]) for col in RAW_CATEGORICAL_INPUTS
    }
    month_number = {
        name: i for i, name in enumerate([
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ], start=1)
    }
    year, month, day = (
        dtrain.groupby(["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"])
        .size().sort_values(ascending=False).index[0]
    )
    typical_arrival = dt.date(int(year), month_number[month], int(day))
    typical_lead = int(round(dtrain["lead_time"].median()))
    default_dates = {
        "arrival": typical_arrival.isoformat(),
        "booking": (typical_arrival - dt.timedelta(days=typical_lead)).isoformat(),
        "lead_time": typical_lead,
    }
    metadata = {
        "model": "XGBClassifier (tree_method=hist)",
        "phase": "Phase 8 artifact, built 2026-12-11",
        "random_state": RANDOM_STATE,
        "threshold": THRESHOLD,
        "threshold_note": "Chosen from training-only GroupKFold OOF scores as 0.499975, logged as 0.5 (Decision #42).",
        "features": {
            "numeric": list(FINAL_NUMERIC),
            "categorical": list(FINAL_CATEGORICAL),
            "n_total": len(FINAL_NUMERIC) + len(FINAL_CATEGORICAL),
            "n_encoded": int(len(pipeline.named_steps["preprocess"].get_feature_names_out())),
        },
        "categories": categories,
        "most_common": most_common,
        "default_dates": default_dates,
        "numeric_ranges": ranges,
        "model_params": locked_params,
        "metrics": {
            "deduplicated_test_f1": 0.6348,
            "grouped_cv_f1": 0.7522,
            "random_split_test_f1": 0.8012,
            "random_split_test_note": "optimistic, inflated by duplicate bookings",
            "realistic_statement": "Realistic performance on new bookings lies between the deduplicated test (0.6348) and grouped CV (0.7522).",
            "support": {
                "full_test_precision": 0.7926, "full_test_recall": 0.8100,
                "full_test_roc_auc": 0.9237, "full_test_pr_auc": 0.8999,
                "deduplicated_test_roc_auc": 0.8432, "deduplicated_test_pr_auc": 0.6888,
                "brier_score": 0.1063,
            },
            "output_label": "risk score (log-odds shifted by scale_pos_weight=1.7), not a probability",
        },
        "data_scope": {
            "hotels": ["City Hotel", "Resort Hotel"],
            "arrival_years": [2015, 2016, 2017],
            "note": "arrival_date_year is a model input; the app supplies a date, which may be outside the training window.",
        },
        "warnings": {
            "non_refund": "99.45% canceled in this dataset: a data artefact, not a business rule.",
            "short_lead": "0-7 day bookings: 63.5% of cancellations were missed in evaluation.",
        },
        "artifact": MODEL_PATH.relative_to(ROOT).as_posix(),
    }
    META_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- verify the reloaded artifact reproduces Phase 6 exactly ---
    reloaded = joblib.load(MODEL_PATH)
    scores = reloaded.predict_proba(X_test)[:, 1]
    pred = (scores >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).ravel().tolist()
    expected = [13128, 1874, 1680, 7160]
    print("reloaded confusion matrix:", cm, "| Phase 6:", expected)
    assert cm == expected, "reloaded artifact does not reproduce Phase 6"
    print("reloaded F1 %.4f | precision %.4f | recall %.4f | ROC-AUC %.4f | PR-AUC %.4f" % (
        f1_score(y_test, pred), precision_score(y_test, pred), recall_score(y_test, pred),
        roc_auc_score(y_test, scores), average_precision_score(y_test, scores),
    ))
    example_rows = [75689, 467, 75144, 43736]
    print("example risk scores from reloaded artifact:")
    for idx in example_rows:
        print("  row %d: %.6f" % (idx, float(reloaded.predict_proba(X_test.loc[[idx]])[0, 1])))

    print("metadata keys:", sorted(metadata.keys()))
    print("artifact size: %.2f MB" % (MODEL_PATH.stat().st_size / 1_000_000))
    print("metadata size: %.1f KB" % (META_PATH.stat().st_size / 1000))
    print("build + verify finished in %.1f s" % (time.time() - started))


if __name__ == "__main__":
    main()
