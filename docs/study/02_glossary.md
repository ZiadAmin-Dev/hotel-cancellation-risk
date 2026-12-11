# Glossary — Every Term in Plain English, With One Example From Our Project

| Term | Plain meaning | Our example |
|---|---|---|
| supervised learning | Learn from examples whose answer is already known, then predict the answer for a new row. Like training data for a service. | 119,208 bookings with known `is_canceled`. |
| classification | The answer is a category, not a continuous number. | Cancelled (1) or not cancelled (0). |
| feature | An input column. Like a request field. | `lead_time`, `deposit_type`. |
| target | The answer we try to predict. | `is_canceled`. |
| train/test split | Split data: learn on train, score the untouched test once. Like dev vs production. | 95,366 train / 23,842 test in `data/processed/split_indices.csv`. |
| stratified split | The split keeps the class ratio in both parts. | Both parts are 37.08% cancelled. |
| prediction moment | The moment the model must decide: booking confirmation. | Anything that can change after that is forbidden. |
| leakage | The model sees information not available at decision time, so it looks brilliant in testing and fails in reality. Like test reading the answer file. | `reservation_status` is forbidden because it *is* the outcome. |
| forbidden columns | Columns banned by decision and blocked in code by an assertion. | `reservation_status`, `assigned_room_type`, `booking_changes`, `country`. |
| overfitting | The model memorises training rows instead of learning the rule. | Forest dropped 0.8077 -> 0.7536 when identical rows were grouped. |
| generalization | Performance on bookings the model has never seen. | Deduplicated test F1 = 0.6348. |
| imputation | Filling a missing value with a computed value, such as the median. | Median for numeric, most-frequent for categorical, inside the pipeline. |
| one-hot encoding | Turning a text category into 0/1 columns the model can use. | `deposit_type` became three columns. |
| min_frequency | Merging very rare categories into one bucket. | 0.001 = below 0.1%; only three levels affected. |
| handle_unknown | If a new category appears at runtime, do not crash; produce all-zero dummies. | The app warns "Unknown category" but continues. |
| scaling | Putting numeric values on a comparable scale. | `StandardScaler` only for LogisticRegression, not trees (Decision #6). |
| pipeline | Preprocessing + model wrapped as one object, like build steps in CI. | `Pipeline([("preprocess", ...), ("model", ...)])` in `src/pipeline.py`. |
| ColumnTransformer | Says what happens to numeric columns and what happens to categorical columns. | 16 numeric + 8 categorical -> 65 columns. |
| cross-validation | Repeat train/test on several folds instead of one split. | 5 folds. |
| StratifiedKFold | Each fold keeps the class balance. | 5 folds, seed 42, in `make_cv()`. |
| GroupKFold | Identical rows are forced into the same fold. | Zero groups crossed; forest F1 fell to 0.7536. |
| OOF (out-of-fold) | A prediction for each row from a model that did not train on that row. | Used to choose the threshold. |
| hyperparameter | A setting chosen before training, not learned by the model. | `max_depth=7`, `n_estimators=400`. |
| RandomizedSearchCV | Try a fixed number of random settings and keep the best by a metric. | 15 iterations for XGBoost, 20 for LR. |
| baseline | A simple reference the real model must beat. | DummyClassifier F1 = 0.0000. |
| DummyClassifier | Always predicts the majority class. | ROC-AUC = 0.5, F1 = 0. |
| Logistic Regression | A simple linear model with readable coefficients. | F1 0.6990 -> 0.7138 with `class_weight`. |
| Random Forest | Many deep trees averaged; reduces variance. | 100 trees baseline, 200 tuned. |
| XGBoost | Shallow trees added one after another, each correcting the previous errors (boosting). Forest is bagging: independent trees averaged. | 400 rounds, depth 7, 25,545 leaves. |
| bagging vs boosting | Bagging = independent trees averaged; boosting = sequential trees fixing errors. | Forest vs XGBoost. |
| class imbalance | The classes are not equal in size. | 37.08% cancelled — mild, so no SMOTE. |
| class_weight / scale_pos_weight | Giving the smaller class more weight during training. | `balanced` for LR, `1.7` for XGBoost. |
| threshold | The cut-off above which we say "high risk". | 0.499975 computed from OOF, logged as 0.5 (Decision #42). |
| accuracy | Share of correct predictions overall. | 0.8509 on full test — not enough alone. |
| precision | Of bookings we flagged as cancelled, how many really were? | 0.7926 on full test. |
| recall | Of truly cancelled bookings, how many did we catch? | 0.8100 on full test. |
| F1 | Balanced average of precision and recall. | Primary metric: 0.8012 / 0.7522 / 0.6348. |
| ROC-AUC | How well the model ranks risky above safe, independent of threshold. | 0.9237 full / 0.8432 dedup. |
| PR-AUC | Same idea, better when the positive class is less common. | 0.8999 full / 0.6888 dedup. |
| confusion matrix | 2×2 table: TN / FP / FN / TP. | `[13128, 1874, 1680, 7160]`. |
| calibration | Whether the numeric score equals the true probability. | No: gaps up to 9.7 pp. |
| Brier score | Distance of predictions from truth; lower is better. | 0.1063. |
| risk score vs probability | A risk score is a ranking signal, not a verified probability. | Every app output is labelled risk score. |
| log-odds | The raw margin before probability conversion; not a percentage. | SHAP values are in log-odds. |
| SHAP global | Overall importance: which features matter on average. | `deposit_type` 1.29113, `lead_time` 0.61613. |
| SHAP local | Why one specific booking got its score. | Four cases: high risk, missed cancellation, Non Refund, low risk. |
| ablation | Try variants with features added or removed and compare. | 9 variants; V7 chose 24 features. |
| outlier / IQR | A value far from the rest; IQR is a statistical rule to find them. | ADR = 5400, 4890 above the next value. |
| VIF / multicollinearity | Redundant information between columns; VIF measures linear correlation. | Max VIF 1.68 — not severe, but totals removed structural duplication. |
| EDA | Explore shape and relationships before modelling. | 13 figures in `reports/figures/03_*.png`. |
| joblib artifact | A saved pipeline object loaded by the app. | `models/hotel_cancel_pipeline.joblib` (2 MB). |
| Streamlit | A library that builds a web UI from a Python script. | `app/streamlit_app.py`. |
| RANDOM_STATE | Fixed seed so results repeat. | 42 everywhere randomness is used. |
| split_indices | File recording which rows are train and test. | `data/processed/split_indices.csv`. |
| dedup subset | Test rows with no exact copy in train. | 15,315 rows with V7 key. |
| group key | Rule deciding two rows are "the same booking". | 24 V7 features, target excluded. |

## How to read our code — 12 idioms you will see everywhere
1. `ROOT = Path(__file__).resolve().parents[1]` + `sys.path.insert(0, str(ROOT))` — lets a script import `src` from any working directory. Seen in `scripts/build_artifacts.py` and `app/streamlit_app.py`.
2. `pd.read_csv(DATA_PROCESSED)` — load the cleaned CSV. Seen in all notebooks and `src/modeling.py`.
3. `df.loc[train_idx]` — select rows by saved index instead of redrawing the split. Seen in `load_model_data()` and notebooks 06/07.
4. `add_engineered_features(df)` — pure function adding derived columns without mutating the input. `src/features.py`.
5. `get_xy(df, numeric, categorical)` — returns X and y and asserts no forbidden columns. `src/features.py`.
6. `assert_no_forbidden(...)` — an assertion that stops execution if a banned column appears. Inside `get_xy`.
7. `Pipeline(steps=[("preprocess", ...), ("model", ...)])` — preprocessing and model wrapped together. `src/pipeline.py`.
8. `ColumnTransformer([...])` — separate handling for numeric and categorical columns. `src/pipeline.py`.
9. `OneHotEncoder(handle_unknown="ignore", min_frequency=0.001)` — safe category encoding. `src/pipeline.py`.
10. `StratifiedKFold(...)` / `GroupKFold(...)` — balanced folds vs duplicate-safe folds. `src/modeling.py` and notebooks 05/06.
11. `cross_val_predict(..., method="predict_proba")` — OOF scores for every row. `notebooks/06_evaluation.ipynb`.
12. `joblib.dump(pipeline, ...)` / `joblib.load(...)` — save and reload the artifact. `scripts/build_artifacts.py` and `app/streamlit_app.py`.
