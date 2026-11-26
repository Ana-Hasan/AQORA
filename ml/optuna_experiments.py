"""Optional train-only TPE searches used by the validation experiment runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, mean_squared_error

from .metrics import AQI_BUCKETS
from .run_experiments import _class_codes, _score_cls, _score_reg
from .train_classification import build_classifier_searches
from .train_regression import build_model_search_spaces


SEED = 2026


def _reg_params(trial, name: str) -> dict:
    if "XGBoost" in name:
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 60, 220, step=20),
            "model__max_depth": trial.suggest_int("max_depth", 2, 7),
            "model__learning_rate": trial.suggest_float("learning_rate", .015, .2, log=True),
            "model__subsample": trial.suggest_float("subsample", .65, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", .6, 1.0),
            "model__reg_lambda": trial.suggest_float("reg_lambda", .05, 20, log=True),
        }
    return {
        "model__n_estimators": trial.suggest_int("n_estimators", 30, 100, step=10),
        "model__max_depth": trial.suggest_categorical("max_depth", [8, 12, None]),
        "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "model__max_features": trial.suggest_categorical("max_features", ["sqrt", .5, 1.0]),
        "model__max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [64, 128, 256]),
    }


def _cls_params(trial, name: str) -> dict:
    if "XGBoost" in name:
        prefix = "model__estimator__"
        return {
            prefix + "n_estimators": trial.suggest_int("n_estimators", 40, 160, step=20),
            prefix + "max_depth": trial.suggest_int("max_depth", 2, 7),
            prefix + "learning_rate": trial.suggest_float("learning_rate", .02, .18, log=True),
            prefix + "subsample": trial.suggest_float("subsample", .65, 1.0),
            prefix + "colsample_bytree": trial.suggest_float("colsample_bytree", .6, 1.0),
            prefix + "reg_lambda": trial.suggest_float("reg_lambda", .05, 20, log=True),
        }
    if "Random Forest" in name:
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 25, 80, step=5),
            "model__max_depth": trial.suggest_categorical("max_depth", [8, 12, None]),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "model__max_features": trial.suggest_categorical("max_features", ["sqrt", .5, 1.0]),
            "model__max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [64, 128, 256]),
        }
    raise ValueError(f"No Optuna search space defined for {name}")


def run_optuna_experiments(train: pd.DataFrame, validation: pd.DataFrame, features: list[str],
                           reg_report: dict, cls_report: dict, folds: list[dict], trials: int = 8):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_train, X_validation = train[features], validation[features]
    reg_y = train["target_AQI_next_day"].to_numpy(dtype=float)
    cls_y = _class_codes(train["target_AQI_Bucket_next_day"])
    index_folds = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in folds]
    rows = []
    candidates = {"regression": [], "classification": []}
    summary = {"status": "completed", "sampler": "TPESampler", "fixed_trials_per_model": trials,
               "time_series_folds": len(index_folds), "models": {}}

    reg_models, _ = build_model_search_spaces()
    reg_top = sorted(reg_report["models"], key=lambda name: reg_report["models"][name]["validation_metrics"]["RMSE"])[:2]
    for name in reg_top:
        prototype, _ = reg_models[name]
        baseline_rmse = reg_report["models"][name]["validation_metrics"]["RMSE"]
        def objective(trial):
            params = _reg_params(trial, name)
            scores = []
            for tr, va in index_folds:
                estimator = clone(prototype).set_params(**params).fit(X_train.iloc[tr], reg_y[tr])
                prediction = estimator.predict(X_train.iloc[va])
                scores.append(float(np.sqrt(mean_squared_error(reg_y[va], prediction))))
            return float(np.mean(scores))
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
        estimator = clone(prototype).set_params(**study.best_params).fit(X_train, reg_y)
        prediction = estimator.predict(X_validation)
        metrics = _score_reg(validation["target_AQI_next_day"], prediction)
        rows.append({"task": "regression", "name": f"Optuna TPE {name}", "metric": "RMSE",
                     "before": baseline_rmse, "after": metrics["RMSE"],
                     "decision": "eligible if best" if metrics["RMSE"] < baseline_rmse else "rejected"})
        candidates["regression"].append({"name": f"Optuna TPE {name}", "model": estimator,
                                         "features": features, "metrics": metrics})
        summary["models"][name] = {"best_params": study.best_params, "best_cv_RMSE": study.best_value,
                                   "validation_metrics": metrics}

    cls_models, _ = build_classifier_searches()
    cls_top = sorted(cls_report["models"], key=lambda name: cls_report["models"][name]["validation_metrics"]["macro_F1"], reverse=True)[:2]
    for name in cls_top:
        prototype, _ = cls_models[name]
        baseline_f1 = cls_report["models"][name]["validation_metrics"]["macro_F1"]
        def objective(trial):
            params = _cls_params(trial, name)
            scores = []
            for tr, va in index_folds:
                estimator = clone(prototype).set_params(**params).fit(X_train.iloc[tr], cls_y[tr])
                prediction = estimator.predict(X_train.iloc[va])
                scores.append(float(f1_score(cls_y[va], prediction, labels=np.arange(len(AQI_BUCKETS)),
                                             average="macro", zero_division=0)))
            return float(np.mean(scores))
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
        estimator = clone(prototype).set_params(**study.best_params).fit(X_train, cls_y)
        prediction = estimator.predict(X_validation)
        metrics = _score_cls(validation["target_AQI_Bucket_next_day"], prediction)
        rows.append({"task": "classification", "name": f"Optuna TPE {name}", "metric": "macro_F1",
                     "before": baseline_f1, "after": metrics["macro_F1"],
                     "decision": "eligible if best" if metrics["macro_F1"] > baseline_f1 else "rejected"})
        candidates["classification"].append({"name": f"Optuna TPE {name}", "model": estimator,
                                            "features": features, "metrics": metrics})
        summary["models"][name] = {"best_params": study.best_params, "best_cv_macro_F1": study.best_value,
                                   "validation_metrics": metrics}
    return rows, candidates, summary
