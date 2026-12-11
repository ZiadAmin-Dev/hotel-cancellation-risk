# Deployment guide — Streamlit Community Cloud (not executed)

**Status:** this project has **not** been deployed. The supported path is the local launch in `README.md`.
Everything below is a guide for the team; the repository automation holds no credentials and will not deploy.

The app needs **only** the tracked artifacts (`models/hotel_cancel_pipeline.joblib`, `models/metadata.json`)
and the pinned packages — **no dataset is read at runtime**. Data CSVs are git-ignored and must not be
uploaded.

## Prerequisites
1. A GitHub account with access to this repository and the latest commit pushed to `main`.
2. A Streamlit Community Cloud account (sign in at https://share.streamlit.io with GitHub).
3. Decide repository visibility. Community Cloud can deploy a **private** repository if the Streamlit
   GitHub App has been granted access to it; if that is unavailable in your account, either make the repo
   public or use another host. Do not publish anything containing personal data — there is none in this app.

## Deploy steps (to be done by the team)
1. Sign in to https://share.streamlit.io and authorize the Streamlit GitHub App for this repository.
2. Click **New app** and choose: repository = `hotel-cancellation-risk`, branch = `main`,
   main file path = **`app/streamlit_app.py`**.
3. In **Advanced settings**, choose a Python version compatible with the pins (3.12 or 3.13 is safest;
   the local environment used 3.14). Community Cloud installs `requirements.txt` from the repo root.
4. If you want the lighter dependency set, create a deploy branch where `requirements.txt` is copied from
   `requirements-app.txt` (no Jupyter, no statsmodels), and select that branch in step 2. This is optional.
5. Click **Deploy** and watch the build logs. There are no required secrets or environment variables.
6. Once healthy, open the generated URL and try `?arrival_year=2026` to confirm the extrapolation warning.
7. Share the URL in the README "Results / demo" section and in the presentation if approved.

## What the automation did **not** do
- Did not create or configure any cloud account, app, secret or domain.
- Did not push a deploy branch or modify repository visibility.
- Did not upload the dataset or any personal data.

## If a cloud deploy is not possible
The local launch remains fully reproducible:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

See `README.md` and report §13. Eight built-in checks can be run with
`.venv\Scripts\python.exe tests\test_app.py`.
