"""Central configuration: paths, target, column rules, constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "hotel_bookings.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "hotel_bookings_clean.csv"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "is_canceled"

# Never use as features (leakage / post-booking / excluded by team decision)
# Prediction moment: booking confirmation. Any information that can change after confirmation is forbidden.
FORBIDDEN_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",   # post-booking: accumulates between booking and arrival/cancellation
    "country",           # excluded by default (possible check-in leakage + high cardinality); Phase 3 investigated, still excluded
    "agent",             # raw ID (high cardinality/missing); replaced by has_agent in Phase 2 and dropped from cleaned data
    "company",           # raw ID (mostly missing/high cardinality); replaced by has_company in Phase 2 and dropped from cleaned data
]

# DECIDE columns resolved in Setup (see docs/03_decisions_log.md)
DECIDE_COLUMNS = []
