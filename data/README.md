# Data README — Hotel Booking Demand

## Dataset
- **Name:** Hotel Booking Demand
- **Kaggle source:** https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Original paper:** Antonio, Nuno; Almeida, Ana; Nunes, Luis (2019). *Hotel booking demand datasets*. Data in Brief.
- **Raw file:** `hotel_bookings.csv` (confirmed in Phase 1: 119,390 rows x 32 columns)
- **Cleaned file (Phase 2 output):** `data/processed/hotel_bookings_clean.csv` (119,208 rows x 32 columns; raw file unchanged). This file is generated locally and ignored by git; rerun `notebooks/02_data_cleaning.ipynb` to recreate it.
- **Project use:** Predict `is_canceled` using booking-time features only (see `docs/02_data_dictionary.md`).

## Manual download steps (required)
This project does not download data automatically.

1. Go to the Kaggle dataset page: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
2. Download the dataset archive (Kaggle account/login may be required).
3. Unzip the downloaded archive.
4. Place `hotel_bookings.csv` in `data/raw/`.
5. Do **not** rename or modify the raw file.

## License / terms
- **Kaggle license (confirmed 2026-03-11):** CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/ (confirmed on the Kaggle dataset page).
- **Original source/paper:** Antonio, Nuno; Almeida, Ana; Nunes, Luis (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
- Cite both the Kaggle dataset and the original paper in the report.

## Data handling rules
- `data/raw/` is **never modified**.
- All cleaned/derived datasets must be written to `data/processed/`.
- Do not commit raw data unless the team explicitly decides it is allowed.
- Any data-quality findings and cleaning decisions must be logged in `docs/03_decisions_log.md` and reflected in notebooks/docs.
