# Project Brief — Hotel Cancellation Risk Manager

## Problem
Hotels lose revenue when bookings are cancelled, especially late cancellations that leave rooms empty. If a hotel knows which bookings are at high risk of cancellation *at the time of booking*, it can act early: ask for a deposit, send a reminder, offer a flexible rebooking, or carefully overbook.

## Users
Hotel reservations and revenue-management staff.

## Why ML is useful
Cancellation risk depends on many interacting factors (lead time, deposit type, guest history, channel, seasonality, and more). A machine learning model can learn patterns from historical bookings and produce a consistent risk score for new bookings, helping staff prioritize follow-up actions. Rule-based heuristics alone are harder to maintain and may miss non-obvious combinations of signals.

## Objectives
- Build a supervised binary classification model that predicts whether a booking will be cancelled (`is_canceled = 1`) using only information known at booking time.
- Provide a clear risk score (0–1) and an explanation of the main factors driving each prediction.
- Deliver a simple, usable Streamlit prototype for reservations staff.
- Keep the workflow transparent and reproducible so every team member can explain each decision.

## Expected output
- A trained scikit-learn pipeline (preprocessing + model) saved as a reusable artifact.
- Per-booking output: cancellation risk score (0–1), risk label, and SHAP-based explanation.
- Evaluation evidence (metrics, confusion matrix, error analysis, calibration check) and documented findings.

## Success criteria (initial; may be refined in Phase 1 and logged)
- The best model clearly beats a trivial baseline (`DummyClassifier`) and a simple `LogisticRegression`.
- Primary metric: **F1 score for the cancelled class**. Also report **ROC-AUC** and **PR-AUC**. Recall matters because missed cancellations cost revenue.
- Explanations (SHAP) make business sense (for example, longer lead time often increases risk).
- A working Streamlit app validates inputs and shows score + explanation without crashing.

## Scope & limitations
- **Decision-support only.** The app does not automatically cancel, reject, or penalize any guest. Staff make the final decision.
- **Data scope:** Hotel Booking Demand dataset (two Portuguese hotels: City Hotel and Resort Hotel), arrivals from July 2015 to August 2017.
- **Generalization limits:** Patterns may not transfer to other hotels, countries, time periods, or market conditions.
- **Data limitations:** No booking ID; potential duplicates, missing values, and data-quality issues must be investigated. Some columns may reflect post-booking information and must not be used as features.
- **Ethics/fairness:** The model should be used to support operational decisions, not to discriminate against guests. Features and explanations must be reviewed for bias and fairness risks.
- **No leakage:** Only booking-time information may be used for prediction.
