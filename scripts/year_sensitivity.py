"""Sensitivity of risk scores to the arrival-year feature only (Phase 8 refinement).

Five fixed test bookings are scored with the locked model while only
`arrival_date_year` changes; month, day, week and weekday stay as recorded.
This does NOT refit or change the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, MODELS_DIR
from src.features import FEATURE_SETS, FINAL_FEATURE_SET, add_engineered_features, get_xy
from src.modeling import SPLIT_PATH

EXAMPLE_ROWS = [75689, 467, 75144, 43736]  # fifth is the first test row, added in main()
YEARS = [2015, 2016, 2017, 2026]


def main() -> None:
    pipeline = joblib.load(MODELS_DIR / "hotel_cancel_pipeline.joblib")
    df = add_engineered_features(pd.read_csv(DATA_PROCESSED))
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]
    split = pd.read_csv(SPLIT_PATH)
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    X_test, _ = get_xy(df.loc[test_idx], numeric, categorical)
    example_rows = EXAMPLE_ROWS + [int(test_idx[0])]

    records = []
    for row in example_rows:
        base = X_test.loc[[row]].copy()
        scores = {}
        for year in YEARS:
            variant = base.copy()
            variant["arrival_date_year"] = year
            scores[year] = float(pipeline.predict_proba(variant)[0, 1])
        training_range = max(scores[y] for y in [2015, 2016, 2017]) - min(
            scores[y] for y in [2015, 2016, 2017]
        )
        records.append({
            "row": row,
            "original_year": int(base.iloc[0]["arrival_date_year"]),
            "score_2015": round(scores[2015], 4),
            "score_2016": round(scores[2016], 4),
            "score_2017": round(scores[2017], 4),
            "training_year_range": round(training_range, 4),
            "score_2026_extrapolation": round(scores[2026], 4),
        })

    table = pd.DataFrame(records)
    output = ROOT / "reports" / "year_sensitivity.csv"
    table.to_csv(output, index=False)
    print(table.to_string(index=False))
    print("\nmean range over 2015-2017: %.4f" % table["training_year_range"].mean())
    print("max range over 2015-2017:  %.4f" % table["training_year_range"].max())
    print("2026 minus 2017: min %.4f, max %.4f" % (
        (table["score_2026_extrapolation"] - table["score_2017"]).min(),
        (table["score_2026_extrapolation"] - table["score_2017"]).max(),
    ))
    print("saved:", output.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
