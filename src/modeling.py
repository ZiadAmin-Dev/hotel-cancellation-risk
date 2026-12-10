"""Phase 5 modelling helpers: CV evaluation, search spaces, complexity, duplicate groups.

Everything here works on training rows only. The test split is loaded by
`load_model_data` for its row count, but no function in this module fits or
scores on test rows - that is reserved for Phase 6 (Decision #37).

Decisions referenced: #3 (split), #7 (model set), #34 (V7 features),
#36 (GroupKFold duplicate-robust check), #37 (dual test reporting).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from xgboost import XGBClassifier

from src.config import DATA_PROCESSED, RANDOM_STATE
from src.features import FEATURE_SETS, FINAL_FEATURE_SET, add_engineered_features, get_xy
from src.pipeline import build_model_pipeline

SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
SPLIT_PATH = DATA_PROCESSED.parent / "split_indices.csv"

# Search budget approved on 2026-12-09: 20 iterations for Logistic Regression,
# 15 for the two tree ensembles (runtime reasons).
N_ITER = {"LogisticRegression": 20, "RandomForest": 15, "XGBoost": 15}


def load_model_data() -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Load the cleaned data, apply the V7 feature set, and keep the saved split.

    Returns (X_train, y_train, groups, meta) where `groups` is a dense group id per
    training row: two rows share an id when they are identical on the 24 V7 feature
    columns (target excluded), per Decision #36.
    """
    df = pd.read_csv(DATA_PROCESSED)
    df = add_engineered_features(df)
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]

    split = pd.read_csv(SPLIT_PATH)
    train_idx = split.loc[split["split"] == "train", "row_index"].to_numpy()
    test_idx = split.loc[split["split"] == "test", "row_index"].to_numpy()
    if len(train_idx) + len(test_idx) != len(df):
        raise ValueError("saved split does not cover the cleaned dataset")

    X_train, y_train = get_xy(df.loc[train_idx], numeric, categorical)
    raw_groups = pd.util.hash_pandas_object(X_train, index=False)
    groups = pd.Series(raw_groups, index=X_train.index).rank(method="dense").astype(int)

    meta = {
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_features": len(numeric) + len(categorical),
        "n_duplicate_groups": int(groups.nunique()),
        "n_rows_in_duplicate_groups": int((groups.value_counts() > 1).sum()),
    }
    return X_train, y_train, groups, meta


def make_cv(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def make_estimator(name: str, params: dict | None = None):
    """Return a fresh estimator for `name` (library defaults or Phase 5 tuned params)."""
    params = dict(params or {})
    if name == "DummyClassifier":
        return DummyClassifier(strategy=params.pop("strategy", "prior"), random_state=RANDOM_STATE)
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if name == "XGBoost":
        return XGBClassifier(
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name: str, params: dict | None = None):
    numeric, categorical = FEATURE_SETS[FINAL_FEATURE_SET]
    return build_model_pipeline(
        make_estimator(name, params),
        numeric,
        categorical,
        scale_numeric=(name == "LogisticRegression"),
    )


def describe_complexity(name: str, fitted_pipeline) -> dict:
    """Summarise model size in the terms that make sense for each family."""
    model = fitted_pipeline.named_steps["model"]
    if name == "LogisticRegression":
        coefs = model.coef_.ravel()
        return {
            "n_coefficients": int(coefs.size),
            "n_nonzero_coefficients": int((np.abs(coefs) > 1e-8).sum()),
        }
    if name == "RandomForest":
        depths = [tree.get_depth() for tree in model.estimators_]
        return {
            "n_trees": int(model.n_estimators),
            "max_depth_param": None if model.max_depth is None else int(model.max_depth),
            "mean_tree_depth": round(float(np.mean(depths)), 3),
            "total_leaves": int(sum(tree.get_n_leaves() for tree in model.estimators_)),
        }
    if name == "XGBoost":
        # xgboost 3.x leaves `n_estimators` as None at library defaults, so read the
        # number of rounds actually built from the fitted booster instead.
        booster = model.get_booster()
        frame = booster.trees_to_dataframe()
        return {
            "n_boosting_rounds": int(booster.num_boosted_rounds()),
            "max_depth_param": None if model.max_depth is None else int(model.max_depth),
            "observed_tree_depth": _max_xgb_tree_depth(frame),
            "total_nodes": int(len(frame)),
            "total_leaves": int((frame["Feature"] == "Leaf").sum()),
        }
    if name == "DummyClassifier":
        return {"strategy": model.strategy}
    return {}


def _max_xgb_tree_depth(frame: pd.DataFrame) -> int:
    """Longest root-to-leaf path over the boosted trees in a `trees_to_dataframe` frame."""
    deepest = 0
    for tree_id, tree in frame.groupby("Tree", sort=False):
        root = f"{tree_id}-0"  # xgboost labels nodes '<tree>-<node>'
        depth = {root: 0}
        stack = [root]
        while stack:
            node = stack.pop()
            children = tree.loc[tree["ID"] == node, ["Yes", "No"]].to_numpy().ravel()
            for child in children:
                if isinstance(child, str) and child not in depth:
                    depth[child] = depth[node] + 1
                    deepest = max(deepest, depth[child])
                    stack.append(child)
    return int(deepest)


def evaluate_cv(
    name: str,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv,
    *,
    groups: pd.Series | None = None,
    config: str = "default",
    stage: str = "baseline",
) -> dict:
    """Cross-validate one pipeline and return a flat result row.

    `groups=None` uses the plain stratified folds; passing `groups` runs the same
    pipeline under GroupKFold (Decision #36).
    """
    started = time.time()
    kwargs = dict(cv=cv, scoring=SCORING, n_jobs=1, return_estimator=True)
    if groups is not None:
        kwargs["groups"] = groups
    scores = cross_validate(pipeline, X, y, **kwargs)
    elapsed = time.time() - started
    return {
        "stage": stage,
        "model": name,
        "config": config,
        "cv_scheme": "GroupKFold" if groups is not None else "StratifiedKFold",
        "n_folds": int(len(scores["fit_time"])),
        "f1_mean": float(np.mean(scores["test_f1"])),
        "f1_std": float(np.std(scores["test_f1"])),
        "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
        "roc_auc_std": float(np.std(scores["test_roc_auc"])),
        "pr_auc_mean": float(np.mean(scores["test_pr_auc"])),
        "pr_auc_std": float(np.std(scores["test_pr_auc"])),
        "fit_time_mean_s": float(np.mean(scores["fit_time"])),
        "total_cv_s": float(elapsed),
        "search_seconds": np.nan,
        "search_best_params": "",
        "complexity": str(describe_complexity(name, scores["estimator"][-1])),
    }


def param_grid(name: str, neg_pos_ratio: float | None = None) -> dict:
    """Search space for one model. Keys use the pipeline prefix `model__`."""
    if name == "LogisticRegression":
        return {
            "model__C": np.logspace(-3, 2, 200),
            "model__class_weight": [None, "balanced"],
        }
    if name == "RandomForest":
        # Trimmed after the first Phase 5 attempt (Decision #38). The original space held the
        # most expensive corner of Random Forest: `max_depth=None` with `max_features=None`
        # makes every split scan all 65 encoded columns (~8x per tree), and 15 candidates x
        # 5 folds ran for hours without finishing. `max_features` is now fixed at "sqrt"
        # (33 of 65 columns per split is ~4x the cost of ~8 for no known gain here), and
        # depth is capped so trees stop early. The knobs kept are the ones that change the
        # model: number of trees, depth, leaf-size floor and class weighting.
        return {
            "model__n_estimators": [200, 400],
            "model__max_depth": [10, 20, 30],
            "model__min_samples_leaf": [1, 2, 5, 10],
            "model__max_features": ["sqrt"],
            "model__class_weight": [None, "balanced"],
        }
    if name == "XGBoost":
        if neg_pos_ratio is None:
            raise ValueError("XGBoost grid needs the training negative/positive ratio")
        return {
            "model__n_estimators": [200, 400, 800],
            "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "model__max_depth": [3, 5, 7],
            "model__min_child_weight": [1, 5, 10],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__scale_pos_weight": [1, round(neg_pos_ratio, 2), 3],
            "model__reg_lambda": [1, 5],
        }
    raise ValueError(f"no search space for {name}")


def randomized_search(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv,
    *,
    neg_pos_ratio: float | None = None,
) -> dict:
    """Run RandomizedSearchCV (F1 ranking, all three metrics recorded) and summarise it."""
    pipeline = build_pipeline(name)
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid(name, neg_pos_ratio),
        n_iter=N_ITER[name],
        scoring=SCORING,
        refit="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        return_train_score=False,
    )
    started = time.time()
    search.fit(X, y)
    elapsed = time.time() - started

    best_index = int(search.best_index_)
    results = search.cv_results_
    best_params = {
        key.replace("model__", ""): (value.item() if hasattr(value, "item") else value)
        for key, value in search.best_params_.items()
    }
    row = {
        "stage": "tuned",
        "model": name,
        "config": "tuned_best",
        "cv_scheme": "StratifiedKFold",
        "n_folds": cv.get_n_splits(),
        "f1_mean": float(results["mean_test_f1"][best_index]),
        "f1_std": float(results["std_test_f1"][best_index]),
        "roc_auc_mean": float(results["mean_test_roc_auc"][best_index]),
        "roc_auc_std": float(results["std_test_roc_auc"][best_index]),
        "pr_auc_mean": float(results["mean_test_pr_auc"][best_index]),
        "pr_auc_std": float(results["std_test_pr_auc"][best_index]),
        "fit_time_mean_s": float(np.mean(results["mean_fit_time"][best_index])),
        "total_cv_s": float(elapsed),
        "search_seconds": float(elapsed),
        "search_best_params": str(best_params),
        "complexity": str(describe_complexity(name, search.best_estimator_)),
    }
    details = {
        "best_params": best_params,
        "best_cv_f1_from_search": float(search.best_score_),
        "n_iter": N_ITER[name],
        "search_seconds": float(elapsed),
        "best_estimator": search.best_estimator_,
        "cv_results": results,
    }
    return {"row": row, "details": details}


def grouped_fold_report(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Per-fold sizes and class balance under GroupKFold, to check the fold construction."""
    cv = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups=groups)):
        rows.append(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "valid_cancel_rate": round(float(y.iloc[valid_idx].mean()), 4),
                "groups_shared_train_valid": int(
                    len(set(groups.iloc[train_idx]) & set(groups.iloc[valid_idx]))
                ),
            }
        )
    return pd.DataFrame(rows)
