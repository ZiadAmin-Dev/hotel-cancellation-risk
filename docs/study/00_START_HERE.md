# Start Here — Study Guide for Hotel Cancellation Risk Manager

## What this guide is
This guide is for one team member who must learn the whole project from zero and then present and defend it in the viva. He is a backend engineer: comfortable with APIs, services, git and basic Python, but new to machine learning. Every ML term is explained the first time it appears, and backend analogies are used where they genuinely help (artifacts, build steps, contracts, tests).

Everything here is written in **simple English**. File names, paths, code, metric names and technical terms stay exactly as they are spoken in the viva: leakage, pipeline, cross-validation, F1, SHAP, threshold, and so on.

> Note: `docs/study/` is human study material. Agents do not need to read it at session start and must not edit it unless explicitly asked.

## Reading order and time
| File | Topic | Time |
|---|---|---|
| `00_START_HERE.md` | How to use the guide, order, checklist | 10 min |
| `01_project_overview.md` | The whole project on a few pages | 15 min |
| `01b_data_files.md` | Understand the raw, cleaned and split CSVs before anything else | 12 min |
| `02_glossary.md` | Every term in plain English, plus how to read our code | 25 min |
| `03_reading_figures.md` | How to read and present all 30 saved figures | 15 min |
| `phase_01_problem_and_data.md` | Problem and data | 10–12 min |
| `phase_02_cleaning.md` | Cleaning | 10–12 min |
| `phase_03_eda.md` | Exploratory data analysis | 10–12 min |
| `phase_04_preprocessing.md` | Preprocessing and features | 12–15 min |
| `phase_05_modeling.md` | Building models | 12–15 min |
| `phase_06_evaluation.md` | Honest evaluation | 12–15 min |
| `phase_07_explainability.md` | SHAP and explanations | 12–15 min |
| `phase_08_app.md` | App and artifact | 12–15 min |
| `99_exam_prep.md` | Final revision pack | 15 min |

Total reading time is about **3–3½ hours**, plus about 10 minutes per hands-on exercise if you do all of them.

## Progress checklist
- [ ] Read `00_START_HERE.md` and understood the rules.
- [ ] Read `01_project_overview.md` and can explain the problem in one sentence.
- [ ] Read `01b_data_files.md` and can describe each CSV, one row, and the forbidden columns.
- [ ] Read `02_glossary.md` and can tell leakage from overfitting, and risk score from probability.
- [ ] Read `03_reading_figures.md` and can present the six core figures with their exact numbers.
- [ ] `phase_01_problem_and_data.md`
- [ ] `phase_02_cleaning.md`
- [ ] `phase_03_eda.md`
- [ ] `phase_04_preprocessing.md`
- [ ] `phase_05_modeling.md`
- [ ] `phase_06_evaluation.md`
- [ ] `phase_07_explainability.md`
- [ ] `phase_08_app.md`
- [ ] `99_exam_prep.md`, practised the pitch and the questions.

## How to open and read a notebook
1. Open VS Code on the project folder, then open a file from `notebooks/` (for example `notebooks/05_modeling.ipynb`).
2. Choose the kernel: click the kernel selector at the top right and pick the Python from `.venv` — path `.venv\Scripts\python.exe`. If it is not listed, use **Python: Select Interpreter**, point it at that path, and restart VS Code.
3. **Read the markdown cells first.** They say what we do and why. Code comes after. Do not try to understand every pandas line — you only need the *what* and the *why*.
4. Run the notebook **top to bottom** (`Run All`) if you need the outputs. No notebook is modified by this guide.
5. If the kernel is missing or errors, do not edit the file: reselect the interpreter, check the environment, and ask the agent if needed.
6. Important numbers are usually in the code-cell outputs, in `reports/`, or in `docs/05_final_report.md`, not hidden in the code.

## Rule for the hands-on exercises
Every exercise in the phase files was actually run from a scratch folder, read-only, with no tracked file changed. Read its **prerequisites** first — most need `data/raw/hotel_bookings.csv` and require notebook 02 to have been run so the git-ignored `data/processed/hotel_bookings_clean.csv` exists.

If a number in this guide disagrees with its source, the **source** wins (docs, notebooks, reports, models). Tell the team rather than guessing.
