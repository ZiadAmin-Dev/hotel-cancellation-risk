# Data README — Hotel Booking Demand

## Dataset
- **Name:** Hotel Booking Demand
- **Kaggle source:** https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- **Original paper:** Antonio, Nuno; Almeida, Ana; Nunes, Luis (2019). *Hotel booking demand datasets*. Data in Brief.
- **Expected file:** `hotel_bookings.csv` (tabular CSV, ~119,390 rows x 32 columns; verify in Phase 1)
- **Project use:** Predict `is_canceled` using booking-time features only (see `docs/02_data_dictionary.md`).

## Manual download steps (required)
This project does not download data automatically.

1. Go to the Kaggle dataset page: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
2. Download the dataset archive (Kaggle account/login may be required).
3. Unzip the downloaded archive.
4. Place `hotel_bookings.csv` in `data/raw/`.
5. Do **not** rename or modify the raw file.

## License / terms
- **License note:** Check the license and usage terms on the Kaggle page and record the exact license here in Phase 1.
- Also cite the original paper in the report when using the dataset.

## Data handling rules
- `data/raw/` is **never modified**.
- All cleaned/derived datasets must be written to `data/processed/`.
- Do not commit raw data unless the team explicitly decides it is allowed.
- Any data-quality findings and cleaning decisions must be logged in `docs/03_decisions_log.md` and reflected in notebooks/docs.
