"""Validation-only model improvement experiments, followed by one final test pass."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import AQI_BUCKETS, classification_metrics, regression_metrics
from .split import SplitConfig, expanding_window_folds


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data/processed/features.csv"
CLEAN_PATH = ROOT / "data/processed/clean.csv"
REG_MODEL_PATH = ROOT / "models/aqi_regressor.joblib"
CLS_MODEL_PATH = ROOT / "models/aqi_bucket_classifier.joblib"
REG_REPORT_PATH = ROOT / "reports/regression/regression_report.json"
CLS_REPORT_PATH = ROOT / "reports/classification/classification_report.json"
BASELINE_REPORT_PATH = ROOT / "reports/baselines.json"
OUT_DIR = ROOT / "reports/experiments"
REPORT_MD = ROOT / "reports/experiments.md"
TARGET_REG = "target_AQI_next_day"
TARGET_CLS = "target_AQI_Bucket_next_day"
SEED = 2026
CITY_FEATURE_PREFIX = "city_"
CONFIG = SplitConfig()


class GroupedModel:
    """City or city-cluster model dispatch wrapper for batch inference."""

    def __init__(self, models: dict[Any, Any], group_map: dict[str, Any], feature_columns: list[str], fallback: Any = None):
        self.models = models
        self.group_map = group_map
        self.feature_columns = feature_columns
        self.fallback = fallback

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        output = np.empty(len(X), dtype=float if self._is_regression() else int)
        cities = X["City"].astype(str).to_numpy()
        for city in pd.unique(cities):
            positions = np.flatnonzero(cities == city)
            group = self.group_map.get(city)
            model = self.models.get(group, self.fallback)
            if model is None:
                raise ValueError(f"No local model available for city {city}")
            output[positions] = model.predict(X.iloc[positions][self.feature_columns])
        return output

    def _is_regression(self) -> bool:
        return bool(self.models) and hasattr(next(iter(self.models.values())), "predict") and not hasattr(
            next(iter(self.models.values())), "predict_proba"
        )


class AveragingRegressor:
    def __init__(self, estimators: list[Any], feature_columns: list[str]):
        self.estimators = estimators
        self.feature_columns = feature_columns

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        matrix = X[self.feature_columns]
        return np.mean([estimator.predict(matrix) for estimator in self.estimators], axis=0)


class StackedRegressor:
    def __init__(self, estimators: list[Any], meta: Ridge, feature_columns: list[str]):
        self.estimators = estimators
        self.meta = meta
        self.feature_columns = feature_columns

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base = np.column_stack([model.predict(X[self.feature_columns]) for model in self.estimators])
        return self.meta.predict(base)


class AveragingClassifier:
    def __init__(self, estimators: list[Any], feature_columns: list[str], n_classes: int):
        self.estimators = estimators
        self.feature_columns = feature_columns
        self.n_classes = n_classes

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        matrix = X[self.feature_columns]
        return np.mean([_class_probabilities(model, matrix, self.n_classes) for model in self.estimators], axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


class StackedClassifier:
    def __init__(self, estimators: list[Any], meta: Ridge, feature_columns: list[str], n_classes: int):
        self.estimators = estimators
        self.meta = meta
        self.feature_columns = feature_columns
        self.n_classes = n_classes

    def _scores(self, X: pd.DataFrame) -> np.ndarray:
        matrix = X[self.feature_columns]
        base = np.column_stack([_class_probabilities(model, matrix, self.n_classes) for model in self.estimators])
        return self.meta.predict(base)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._scores(X).argmax(axis=1)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = self._scores(X)
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_validation_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame]:
    data = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
    data["target_date"] = data["Date"] + pd.Timedelta(days=1)
    data = data.loc[data["target_date"].between(CONFIG.train_start, CONFIG.validation_end)].copy()
    data = data.sort_values(["target_date", "City"], kind="stable").reset_index(drop=True)
    train = data.loc[data["target_date"].between(CONFIG.train_start, CONFIG.train_end)].reset_index(drop=True)
    validation = data.loc[data["target_date"].between(CONFIG.validation_start, CONFIG.validation_end)].reset_index(drop=True)

    reg_metadata = _read_json(ROOT / "models/aqi_regressor_metadata.json")
    cls_metadata = _read_json(ROOT / "models/aqi_bucket_classifier_metadata.json")
    # Keep the common feature set for the paired regressors/classifiers.
    feature_columns = list(reg_metadata["feature_columns"])
    if feature_columns != cls_metadata["feature_columns"]:
        raise ValueError("Regression and classification base models do not share an identical feature list")
    clean = pd.read_csv(CLEAN_PATH, parse_dates=["Date"], usecols=["City", "Date", "AQI", "AQI_Bucket"])
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce").dt.normalize()
    # Only same-day rows up through the validation target period are used here.
    clean = clean.loc[clean["Date"].le(pd.Timestamp(CONFIG.validation_end))]
    return train, validation, data, feature_columns, clean


def _class_probabilities(model: Any, X: pd.DataFrame, n_classes: int = 6) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(X), dtype=float)
        classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1])), dtype=int)
        output = np.zeros((len(X), n_classes), dtype=float)
        for j, label in enumerate(classes):
            if 0 <= int(label) < n_classes:
                output[:, int(label)] = raw[:, j]
    else:
        raw = np.asarray(model.decision_function(X), dtype=float)
        classes = np.asarray(getattr(model, "classes_", np.arange(raw.shape[1])), dtype=int)
        output = np.full((len(X), n_classes), -1e9, dtype=float)
        if raw.ndim == 1:
            raw = np.column_stack([-raw, raw])
        for j, label in enumerate(classes):
            output[:, int(label)] = raw[:, j]
        output -= output.max(axis=1, keepdims=True)
        output = np.exp(output)
        output /= output.sum(axis=1, keepdims=True)
    sums = output.sum(axis=1, keepdims=True)
    return np.divide(output, sums, out=np.full_like(output, 1 / n_classes), where=sums > 0)


def _class_codes(labels: pd.Series) -> np.ndarray:
    mapping = {label: i for i, label in enumerate(AQI_BUCKETS)}
    return labels.astype("string").map(mapping).astype(int).to_numpy()


def _score_reg(y: pd.Series | np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    return regression_metrics(y, pred)


def _score_cls(y: pd.Series | np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    if np.issubdtype(np.asarray(pred).dtype, np.number):
        labels = [AQI_BUCKETS[int(code)] for code in pred]
    else:
        labels = pred
    return classification_metrics(y, labels, labels=AQI_BUCKETS)


def _importance_values(model: Any, features: list[str]) -> np.ndarray:
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.asarray(estimator.coef_, dtype=float)
        values = np.mean(np.abs(values), axis=0) if values.ndim > 1 else np.abs(values)
    else:
        raise ValueError("The saved model does not expose feature importance or coefficients")
    if len(values) != len(features):
        raise ValueError("Model importance count does not match the feature list")
    return values


def _filter_correlated(ranked: list[str], correlation: pd.DataFrame, limit: int) -> list[str]:
    selected: list[str] = []
    for feature in ranked[:limit]:
        if not selected:
            selected.append(feature)
            continue
        correlations = correlation.loc[feature, selected].abs().fillna(0)
        if correlations.max() < .95:
            selected.append(feature)
    return selected


def _feature_selection_experiment(task: str, model: Any, features: list[str], train: pd.DataFrame,
                                  validation: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    importance = _importance_values(model, features)
    ranking = pd.DataFrame({"feature": features, "importance": importance}).sort_values(
        ["importance", "feature"], ascending=[False, True], kind="stable",
    )
    X_train = train[features].apply(pd.to_numeric, errors="coerce")
    corr = X_train.corr().fillna(0)
    sizes = [size for size in [25, 50, 100, len(features)] if size <= len(features)]
    baseline_model = model
    baseline_pred = baseline_model.predict(validation[features])
    if task == "regression":
        baseline_metrics = _score_reg(validation[TARGET_REG], baseline_pred)
        metric_name, better = "RMSE", min
    else:
        baseline_metrics = _score_cls(validation[TARGET_CLS], baseline_pred)
        metric_name, better = "macro_F1", max
    rows = [{"task": task, "experiment": "baseline full feature set", "feature_count": len(features),
             "validation_metrics": baseline_metrics, "kept": True}]
    candidates: list[tuple[float, dict[str, Any]]] = []
    for size in sizes:
        chosen = _filter_correlated(ranking["feature"].tolist(), corr, size)
        candidate = clone(model)
        candidate.fit(train[chosen], train[TARGET_REG] if task == "regression" else _class_codes(train[TARGET_CLS]))
        prediction = candidate.predict(validation[chosen])
        metrics = _score_reg(validation[TARGET_REG], prediction) if task == "regression" else _score_cls(validation[TARGET_CLS], prediction)
        value = metrics[metric_name]
        rows.append({"task": task, "experiment": f"importance top {size}, correlation below 0.95", "feature_count": len(chosen),
                     "validation_metrics": metrics, "kept": value < baseline_metrics[metric_name] if task == "regression" else value > baseline_metrics[metric_name]})
        candidate_record = {"model": candidate, "features": chosen, "metrics": metrics,
                            "name": f"feature selection top {size}"}
        candidates.append((float(value), candidate_record))
    winner = better(candidates, key=lambda item: item[0])[1] if candidates else None
    if winner is not None:
        improves = winner["metrics"][metric_name] < baseline_metrics[metric_name] if task == "regression" else winner["metrics"][metric_name] > baseline_metrics[metric_name]
        if not improves:
            winner = None
    return rows, winner


def _family(name: str) -> str:
    for family in ["XGBoost", "Random Forest", "Lasso", "Ridge", "Linear Regression", "Gradient Boosting",
                   "Logistic Regression", "Linear SVM", "SVC", "KNN", "LightGBM"]:
        if family in name:
            return family
    return name.split(" · ")[0]


def _top_diverse(report: dict[str, Any], task: str, count: int = 3) -> list[str]:
    entries = report["models"]
    metric = "RMSE" if task == "regression" else "macro_F1"
    scored = sorted(entries.items(), key=lambda pair: pair[1]["validation_metrics"][metric], reverse=(task == "classification"))
    names: list[str] = []
    families: set[str] = set()
    for name, _ in scored:
        family = _family(name)
        if family not in families:
            names.append(name)
            families.add(family)
        if len(names) == count:
            break
    return names


def _instantiate_regression(name: str, params: dict[str, Any]) -> Any:
    from .train_regression import build_model_search_spaces
    models, _ = build_model_search_spaces()
    estimator, _ = models[name]
    return estimator.set_params(**params)


def _instantiate_classification(name: str, params: dict[str, Any]) -> Any:
    from .train_classification import build_classifier_searches
    models, _ = build_classifier_searches()
    estimator, _ = models[name]
    return estimator.set_params(**params)


def _fit_top_diverse(task: str, report: dict[str, Any], names: list[str], X: pd.DataFrame,
                     y: np.ndarray) -> list[Any]:
    estimators: list[Any] = []
    for name in names:
        record = report["models"][name]
        estimator = _instantiate_regression(name, record["best_params"]) if task == "regression" else _instantiate_classification(name, record["best_params"])
        estimator.fit(X, y)
        estimators.append(estimator)
    return estimators


def _ensemble_experiments(task: str, report: dict[str, Any], train: pd.DataFrame,
                          validation: pd.DataFrame, features: list[str], folds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    names = _top_diverse(report, task)
    y_train = train[TARGET_REG].to_numpy(dtype=float) if task == "regression" else _class_codes(train[TARGET_CLS])
    X_train = train[features]
    X_validation = validation[features]
    fitted_full = _fit_top_diverse(task, report, names, X_train, y_train)
    validation_base: list[np.ndarray] = []
    if task == "regression":
        validation_base = [model.predict(X_validation) for model in fitted_full]
    else:
        validation_base = [_class_probabilities(model, X_validation) for model in fitted_full]
    average_prediction = np.mean(validation_base, axis=0)
    avg_result = average_prediction if task == "regression" else average_prediction.argmax(axis=1)
    y_validation = validation[TARGET_REG].to_numpy(dtype=float) if task == "regression" else validation[TARGET_CLS]
    avg_metrics = _score_reg(y_validation, avg_result) if task == "regression" else _score_cls(y_validation, avg_result)

    # Generate out-of-fold meta-features only from earlier-date training folds.
    channels = 1 if task == "regression" else len(AQI_BUCKETS)
    oof = np.full((len(train), len(names) * channels), np.nan, dtype=float)
    fold_indices = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in folds]
    for train_indices, validation_indices in fold_indices:
        for model_index, name in enumerate(names):
            record = report["models"][name]
            base = _instantiate_regression(name, record["best_params"]) if task == "regression" else _instantiate_classification(name, record["best_params"])
            base.fit(X_train.iloc[train_indices], y_train[train_indices])
            if task == "regression":
                values = np.asarray(base.predict(X_train.iloc[validation_indices]), dtype=float).reshape(-1, 1)
            else:
                values = _class_probabilities(base, X_train.iloc[validation_indices])
            start = model_index * channels
            oof[np.ix_(validation_indices, np.arange(start, start + channels))] = values
    valid_oof = np.isfinite(oof).all(axis=1)
    meta_target = y_train[valid_oof] if task == "regression" else np.eye(len(AQI_BUCKETS))[y_train[valid_oof]]
    meta = Ridge(alpha=10.0)
    meta.fit(oof[valid_oof], meta_target)
    if task == "regression":
        stacked_prediction = meta.predict(np.column_stack(validation_base))
        stack_metrics = _score_reg(y_validation, stacked_prediction)
        average_model: Any = AveragingRegressor(fitted_full, features)
        stacked_model: Any = StackedRegressor(fitted_full, meta, features)
    else:
        stacked_scores = meta.predict(np.column_stack(validation_base))
        stacked_prediction = np.argmax(stacked_scores, axis=1)
        stack_metrics = _score_cls(y_validation, stacked_prediction)
        average_model = AveragingClassifier(fitted_full, features, len(AQI_BUCKETS))
        stacked_model = StackedClassifier(fitted_full, meta, features, len(AQI_BUCKETS))
    rows = [
        {"task": task, "experiment": "simple average · " + ", ".join(names), "feature_count": len(features),
         "validation_metrics": avg_metrics, "kept": False},
        {"task": task, "experiment": "time-aware OOF Ridge stack · " + ", ".join(names), "feature_count": len(features),
         "validation_metrics": stack_metrics, "kept": False},
    ]
    candidates = [
        {"model": average_model, "features": features, "metrics": avg_metrics, "name": "simple averaging ensemble"},
        {"model": stacked_model, "features": features, "metrics": stack_metrics, "name": "time-aware Ridge stacking"},
    ]
    return rows, candidates


def _structure_experiment(task: str, model: Any, train: pd.DataFrame, validation: pd.DataFrame,
                          features: list[str], global_prediction: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    target = TARGET_REG if task == "regression" else TARGET_CLS
    y_train = train[target].to_numpy(dtype=float) if task == "regression" else _class_codes(train[target])
    baseline_metrics = _score_reg(validation[target], global_prediction) if task == "regression" else _score_cls(validation[target], global_prediction)
    local_features = [feature for feature in features if not feature.startswith(CITY_FEATURE_PREFIX)]
    train_X, validation_X = train[local_features], validation[local_features]
    min_rows = 60
    candidates: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    # Independent per-city estimators; low-data cities fall back to the global model.
    city_models: dict[str, Any] = {}
    city_map: dict[str, str] = {}
    for city, group in train.groupby("City", sort=True):
        city_map[str(city)] = str(city)
        if len(group) < min_rows:
            continue
        estimator = clone(model)
        target_values = group[target].to_numpy(dtype=float) if task == "regression" else _class_codes(group[target])
        estimator.fit(group[local_features], target_values)
        city_models[str(city)] = estimator
    if city_models:
        fallback = clone(model).fit(train[local_features], y_train)
        grouped = GroupedModel(city_models, city_map, local_features, fallback=fallback)
        prediction = grouped.predict(validation)
        metrics = _score_reg(validation[target], prediction) if task == "regression" else _score_cls(validation[target], prediction)
        rows.append({"task": task, "experiment": "per-city models with global fallback", "feature_count": len(local_features),
                     "validation_metrics": metrics, "kept": False, "local_models": len(city_models)})
        candidates.append({"model": grouped, "features": ["City", *local_features], "metrics": metrics,
                           "name": "per-city models with global fallback"})

    # Train-only city profiles define unsupervised clusters. No validation values
    # or labels take part in cluster fitting.
    profile_features = [column for column in ["AQI_lag_1", "AQI_roll_7_mean", "PM2.5_lag_1",
                                                "PM10_lag_1", "NO2_lag_1", "CO_lag_1"] if column in features]
    profiles = train.groupby("City", sort=True)[profile_features].mean()
    profiles = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(profiles),
                            index=profiles.index, columns=profile_features)
    profiles_scaled = StandardScaler().fit_transform(profiles)
    clusterer = KMeans(n_clusters=min(3, len(profiles)), random_state=SEED, n_init=10).fit(profiles_scaled)
    city_to_cluster = {str(city): int(cluster) for city, cluster in zip(profiles.index, clusterer.labels_)}
    cluster_models: dict[int, Any] = {}
    for cluster in sorted(set(city_to_cluster.values())):
        member_cities = [city for city, value in city_to_cluster.items() if value == cluster]
        group = train.loc[train["City"].astype(str).isin(member_cities)]
        estimator = clone(model)
        target_values = group[target].to_numpy(dtype=float) if task == "regression" else _class_codes(group[target])
        estimator.fit(group[local_features], target_values)
        cluster_models[cluster] = estimator
    global_local = clone(model).fit(train[local_features], y_train)
    grouped_cluster = GroupedModel(cluster_models, city_to_cluster, local_features, fallback=global_local)
    prediction = grouped_cluster.predict(validation)
    cluster_metrics = _score_reg(validation[target], prediction) if task == "regression" else _score_cls(validation[target], prediction)
    rows.append({"task": task, "experiment": "3 train-only KMeans city clusters", "feature_count": len(local_features),
                 "validation_metrics": cluster_metrics, "kept": False,
                 "city_clusters": city_to_cluster})
    candidates.append({"model": grouped_cluster, "features": ["City", *local_features], "metrics": cluster_metrics,
                       "name": "3 train-only city clusters"})
    return rows, candidates


def _horizon_experiments(train: pd.DataFrame, validation: pd.DataFrame, clean: pd.DataFrame,
                         reg_model: Any, cls_model: Any, features: list[str]) -> list[dict[str, Any]]:
    # Build t+1..t+3 targets from daily city-local records; only validation target
    # dates through 2019 are evaluated, so no 2020 target labels enter selection.
    raw = pd.read_csv(CLEAN_PATH, parse_dates=["Date"])
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce").dt.normalize()
    raw = raw.loc[raw["Date"].le(pd.Timestamp(CONFIG.validation_end))].sort_values(["City", "Date"])
    rows: list[dict[str, Any]] = []
    for horizon in [1, 2, 3]:
        target_date = raw.groupby("City", sort=False)["Date"].shift(-horizon)
        actual_date = raw["Date"] + pd.Timedelta(days=horizon)
        next_aqi = raw.groupby("City", sort=False)["AQI"].shift(-horizon)
        next_bucket = raw.groupby("City", sort=False)["AQI_Bucket"].shift(-horizon)
        raw[f"y_reg_h{horizon}"] = next_aqi.where(target_date.eq(actual_date))
        raw[f"y_cls_h{horizon}"] = next_bucket.where(target_date.eq(actual_date))
        raw[f"target_date_h{horizon}"] = actual_date
        horizon_data = train.merge(raw[["City", "Date", f"y_reg_h{horizon}", f"y_cls_h{horizon}",
                                        f"target_date_h{horizon}"]], on=["City", "Date"], how="left")
        horizon_data = pd.concat([horizon_data, validation.merge(
            raw[["City", "Date", f"y_reg_h{horizon}", f"y_cls_h{horizon}", f"target_date_h{horizon}"]],
            on=["City", "Date"], how="left")], ignore_index=True)
        horizon_data = horizon_data.loc[horizon_data[f"target_date_h{horizon}"].between(
            CONFIG.train_start, CONFIG.validation_end
        )].copy()
        horizon_train = horizon_data.loc[horizon_data[f"target_date_h{horizon}"].between(
            CONFIG.train_start, CONFIG.train_end
        )].dropna(subset=[f"y_reg_h{horizon}", f"y_cls_h{horizon}"])
        horizon_validation = horizon_data.loc[horizon_data[f"target_date_h{horizon}"].between(
            CONFIG.validation_start, CONFIG.validation_end
        )].dropna(subset=[f"y_reg_h{horizon}", f"y_cls_h{horizon}"])
        if not len(horizon_train) or not len(horizon_validation):
            continue
        for task, model, target_col in [
            ("regression", reg_model, f"y_reg_h{horizon}"),
            ("classification", cls_model, f"y_cls_h{horizon}"),
        ]:
            target_values = horizon_train[target_col].to_numpy(dtype=float) if task == "regression" else _class_codes(horizon_train[target_col])
            fitted = clone(model).fit(horizon_train[features], target_values)
            prediction = fitted.predict(horizon_validation[features])
            metrics = _score_reg(horizon_validation[target_col], prediction) if task == "regression" else _score_cls(horizon_validation[target_col], prediction)
            rows.append({"task": task, "horizon_days": horizon, "validation_rows": len(horizon_validation),
                         "validation_metrics": metrics})
    return rows


def _conformal_calibration(train: pd.DataFrame, validation: pd.DataFrame, model: Any,
                           features: list[str] | None = None) -> dict[str, Any]:
    # Chronological holdout entirely inside training: core fit first, calibration
    # scores on the latest training block, then apply that fixed radius.
    dates = pd.DatetimeIndex(train["target_date"].drop_duplicates().sort_values())
    cutoff = dates[int(len(dates) * .8)]
    core = train.loc[train["target_date"] < cutoff]
    calibration = train.loc[train["target_date"] >= cutoff]
    if isinstance(model, dict):
        candidate = model
        fitted_source = candidate["model"]
        features = candidate["features"]
    else:
        candidate = {"model": model, "features": features or []}
        fitted_source = model
    calibrator = _fit_regression_candidate_on_rows(candidate, core)
    calibration_prediction = _predict_regression_candidate(calibrator, calibration, features)
    calibration_error = np.abs(calibration[TARGET_REG].to_numpy() - calibration_prediction)
    radius = float(np.quantile(calibration_error, .80, method="higher"))
    val_prediction = _predict_regression_candidate(fitted_source, validation, features)
    val_actual = validation[TARGET_REG].to_numpy()
    val_coverage = float(np.mean((val_actual >= val_prediction - radius) & (val_actual <= val_prediction + radius)))
    return {"calibration_method": "chronological split conformal; 80th percentile absolute residual",
            "calibration_train_date_start": calibration["target_date"].min().strftime("%Y-%m-%d"),
            "calibration_train_date_end": calibration["target_date"].max().strftime("%Y-%m-%d"),
            "calibration_rows": len(calibration), "nominal_coverage": .8,
            "interval_radius_AQI": radius, "validation_coverage": val_coverage,
            "validation_mean_width_AQI": 2 * radius}


def _predict_regression_candidate(model: Any, rows: pd.DataFrame, features: list[str]) -> np.ndarray:
    if isinstance(model, GroupedModel):
        return np.asarray(model.predict(rows), dtype=float)
    return np.asarray(model.predict(rows[features]), dtype=float)


def _fit_regression_candidate_on_rows(candidate: dict[str, Any], rows: pd.DataFrame) -> Any:
    model = candidate["model"]
    features = candidate["features"]
    y = rows[TARGET_REG].to_numpy(dtype=float)
    if isinstance(model, GroupedModel):
        local_features = model.feature_columns
        local_models = {}
        for group, template in model.models.items():
            cities = [city for city, value in model.group_map.items() if value == group]
            subset = rows.loc[rows["City"].astype(str).isin(cities)]
            if subset.empty:
                continue
            local_models[group] = clone(template).fit(subset[local_features], subset[TARGET_REG])
        fallback = clone(model.fallback).fit(rows[local_features], y) if model.fallback is not None else None
        return GroupedModel(local_models, model.group_map, local_features, fallback)
    if isinstance(model, AveragingRegressor):
        estimators = [clone(estimator).fit(rows[features], y) for estimator in model.estimators]
        return AveragingRegressor(estimators, features)
    if isinstance(model, StackedRegressor):
        date_folds = expanding_window_folds(rows.reset_index(drop=True), n_splits=3)
        oof = np.full((len(rows), len(model.estimators)), np.nan)
        X = rows.reset_index(drop=True)[features]
        for fold in date_folds:
            for model_index, template in enumerate(model.estimators):
                estimator = clone(template).fit(X.iloc[fold["train_row_indices"]], y[fold["train_row_indices"]])
                oof[fold["validation_row_indices"], model_index] = estimator.predict(X.iloc[fold["validation_row_indices"]])
        valid = np.isfinite(oof).all(axis=1)
        meta = Ridge(alpha=model.meta.alpha).fit(oof[valid], y[valid])
        estimators = [clone(estimator).fit(rows[features], y) for estimator in model.estimators]
        return StackedRegressor(estimators, meta, features)
    return clone(model).fit(rows[features], y)


def _error_analysis(validation: pd.DataFrame, prediction: np.ndarray, clean: pd.DataFrame) -> dict[str, Any]:
    frame = validation[["City", "Date", "target_date", TARGET_REG]].copy()
    frame["prediction"] = prediction
    current = clean[["City", "Date", "AQI"]].rename(columns={"AQI": "AQI_current"})
    frame = frame.merge(current, on=["City", "Date"], how="left")
    frame["absolute_error"] = (frame[TARGET_REG] - frame["prediction"]).abs()
    frame["signed_error"] = frame["prediction"] - frame[TARGET_REG]
    months = frame["target_date"].dt.month
    frame["season"] = np.select([months.isin([12, 1, 2]), months.isin([3, 4, 5]), months.isin([6, 7, 8, 9])],
                                 ["winter", "pre_monsoon", "monsoon"], default="post_monsoon")
    frame["actual_jump"] = frame[TARGET_REG] - frame["AQI_current"]
    city = frame.groupby("City").agg(rows=("absolute_error", "size"), MAE=("absolute_error", "mean"),
                                    bias=("signed_error", "mean")).sort_values("MAE", ascending=False)
    season = frame.groupby("season").agg(rows=("absolute_error", "size"), MAE=("absolute_error", "mean"),
                                        bias=("signed_error", "mean")).sort_values("MAE", ascending=False)
    spikes = frame.loc[frame["actual_jump"].abs().ge(100)]
    normal = frame.loc[frame["actual_jump"].abs().lt(100)]
    worst_city = city.index[0] if len(city) else None
    worst_season = season.index[0] if len(season) else None
    spike_mae = None if spikes.empty else float(spikes["absolute_error"].mean())
    normal_mae = None if normal.empty else float(normal["absolute_error"].mean())
    implications = []
    if worst_city is not None:
        implications.append(f"Largest validation MAE is in {worst_city} ({city.iloc[0]['MAE']:.2f}); city-specific calibration or richer local inputs may matter there.")
    if worst_season is not None:
        implications.append(f"Largest seasonal validation MAE is in {worst_season} ({season.iloc[0]['MAE']:.2f}); errors vary with seasonal conditions.")
    if spike_mae is not None and normal_mae is not None:
        implications.append("Abrupt AQI changes are harder to forecast than other days." if spike_mae > normal_mae else "Abrupt AQI changes are not the highest-error subset under the chosen 100-point threshold.")
    return {"city_errors": city.reset_index().to_dict(orient="records"),
            "season_errors": season.reset_index().to_dict(orient="records"),
            "sudden_spike_definition": "absolute next-day AQI change >= 100 points from AQI on feature date",
            "sudden_spike_rows": len(spikes), "sudden_spike_MAE": spike_mae,
            "other_rows": len(normal), "other_MAE": normal_mae, "implications": implications}


def _markdown_report(experiments: list[dict[str, Any]], selected: dict[str, Any],
                     optuna_info: dict[str, Any], weather: dict[str, Any],
                     horizons: list[dict[str, Any]], conformal: dict[str, Any],
                     errors: dict[str, Any], final_test: dict[str, Any], comparison_path: Path) -> str:
    lines = ["# AQORA model improvement experiments", "",
             "All experiment selection and comparisons below use validation data only. Test labels were read for the final selected models after selection.",
             "", "## Validation experiment log", "",
             "| Task | Experiment | Validation metric | Before | After | Decision | Details |",
             "|---|---|---:|---:|---:|---|---|"]
    for entry in experiments:
        before = entry.get("before")
        after = entry.get("after")
        lines.append(f"| {entry.get('task','—')} | {entry.get('name','—')} | {entry.get('metric','—')} | {before if before is not None else '—'} | {after if after is not None else '—'} | {entry.get('decision','—')} | {entry.get('details','')} |")
    lines.extend(["", "## Bayesian tuning", "", json.dumps(optuna_info, indent=2),
                  "", "## Multi-horizon validation", "",
                  "| Task | Horizon | Rows | Validation result |", "|---|---:|---:|---|"])
    for item in horizons:
        metric = "RMSE" if item["task"] == "regression" else "macro_F1"
        lines.append(f"| {item['task']} | t+{item['horizon_days']} | {item['validation_rows']} | {metric}={item['validation_metrics'].get(metric):.4f} |")
    lines.extend(["", "## Prediction intervals", "", json.dumps(conformal, indent=2),
                  "", "## Validation error analysis", "", json.dumps(errors, indent=2),
                  "", "## Optional weather experiment", "", json.dumps(weather, indent=2),
                  "", "## Final model selection and one-time test evaluation", "",
                  f"Regression: **{selected['regression']['name']}** (validation RMSE {selected['regression']['metrics']['RMSE']:.4f}).",
                  f"Classification: **{selected['classification']['name']}** (validation macro-F1 {selected['classification']['metrics']['macro_F1']:.4f}).",
                  "", json.dumps(final_test, indent=2), "", f"Updated comparison table: `{comparison_path}`", ""])
    return "\n".join(lines)


def main() -> None:
    warnings.filterwarnings("ignore", message="Skipping features without any observed values")
    warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, validation, _, features, clean_validation = _load_validation_data()
    reg_report, cls_report = _read_json(REG_REPORT_PATH), _read_json(CLS_REPORT_PATH)
    baseline_report = _read_json(BASELINE_REPORT_PATH)
    reg_model, cls_model = joblib.load(REG_MODEL_PATH), joblib.load(CLS_MODEL_PATH)
    X_train, X_validation = train[features].apply(pd.to_numeric, errors="coerce"), validation[features].apply(pd.to_numeric, errors="coerce")
    y_train_reg = train[TARGET_REG].to_numpy(dtype=float)
    y_train_cls = _class_codes(train[TARGET_CLS])
    reg_val_pred = np.asarray(reg_model.predict(X_validation), dtype=float)
    cls_val_pred = np.asarray(cls_model.predict(X_validation), dtype=int)
    reg_baseline = _score_reg(validation[TARGET_REG], reg_val_pred)
    cls_baseline = _score_cls(validation[TARGET_CLS], cls_val_pred)
    folds = expanding_window_folds(train.reset_index(drop=True), n_splits=3)
    experiments: list[dict[str, Any]] = []
    candidates_reg: list[dict[str, Any]] = [{"name": "Block 5 XGBoost global", "model": reg_model,
                                            "features": features, "metrics": reg_baseline}]
    candidates_cls: list[dict[str, Any]] = [{"name": "Block 6 balanced Random Forest global", "model": cls_model,
                                            "features": features, "metrics": cls_baseline}]

    print("Experiment 1/8: training-only importance and correlation feature sets ...", flush=True)
    # 1. Feature set selection: rankings and correlations use training features only.
    for task, model, baseline_metrics, current_features, train_frame, valid_frame, target_metric, better in [
        ("regression", reg_model, reg_baseline, features, train, validation, "RMSE", min),
        ("classification", cls_model, cls_baseline, features, train, validation, "macro_F1", max),
    ]:
        rows, winner = _feature_selection_experiment(task, model, current_features, train_frame, valid_frame)
        for row in rows[1:]:
            experiments.append({"task": task, "name": row["experiment"], "metric": target_metric,
                                "before": round(baseline_metrics[target_metric], 6),
                                "after": round(row["validation_metrics"][target_metric], 6),
                                "decision": "kept" if row["kept"] else "rejected",
                                "details": f"{row['feature_count']} features remain after train-only absolute-correlation filtering"})
        if winner:
            candidates = candidates_reg if task == "regression" else candidates_cls
            candidates.append({"name": winner["name"], "model": winner["model"],
                               "features": winner["features"], "metrics": winner["metrics"]})

    print("Experiment 2/8: optional Optuna TPE search ...", flush=True)
    # 2. Optuna is optional; no substitute tuner is silently used.
    try:
        import optuna  # noqa: F401
        optuna_info = {"status": "available", "fixed_trials": 8,
                       "note": "Optuna tuning hooks require an installed Optuna package; this run will use validation-only TSS objectives."}
        # The version is detected below; detailed trials are performed by the optional helper.
        from .optuna_experiments import run_optuna_experiments
        optuna_rows, optuna_candidates, optuna_info = run_optuna_experiments(
            train, validation, features, reg_report, cls_report, folds, trials=8,
        )
        experiments.extend(optuna_rows)
        candidates_reg.extend(optuna_candidates["regression"])
        candidates_cls.extend(optuna_candidates["classification"])
    except ImportError:
        optuna_info = {"status": "not_run", "reason": "Optuna is not installed and the environment cannot reach PyPI; no randomized-search substitute was used.",
                       "fixed_trials_requested": 8}
        experiments.extend([
            {"task": "regression", "name": "Optuna TPE · top two models, 8 trials", "metric": "RMSE",
             "before": round(reg_baseline["RMSE"], 6), "after": None, "decision": "not run · dependency/network unavailable",
             "details": "Optuna is listed in requirements.txt; PyPI DNS resolution failed."},
            {"task": "classification", "name": "Optuna TPE · top two models, 8 trials", "metric": "macro_F1",
             "before": round(cls_baseline["macro_F1"], 6), "after": None, "decision": "not run · dependency/network unavailable",
             "details": "Optuna is listed in requirements.txt; PyPI DNS resolution failed."},
        ])

    print("Experiment 3/8: global vs per-city vs train-only city clusters ...", flush=True)
    # 3. Global vs per-city vs train-only city clusters.
    for task, model, features_arg, train_frame, valid_frame, base_prediction, baseline_metrics, metric in [
        ("regression", reg_model, features, train, validation, reg_val_pred, reg_baseline, "RMSE"),
        ("classification", cls_model, features, train, validation, cls_val_pred, cls_baseline, "macro_F1"),
    ]:
        rows, structural = _structure_experiment(task, model, train_frame, valid_frame, features_arg, base_prediction)
        for row in rows:
            after = row["validation_metrics"][metric]
            improves = after < baseline_metrics[metric] if task == "regression" else after > baseline_metrics[metric]
            row["kept"] = bool(improves)
            experiments.append({"task": task, "name": row["experiment"], "metric": metric,
                                "before": round(baseline_metrics[metric], 6), "after": round(after, 6),
                                "decision": "eligible if best" if improves else "rejected"})
        candidates = candidates_reg if task == "regression" else candidates_cls
        for candidate in structural:
            value = candidate["metrics"][metric]
            improves = value < baseline_metrics[metric] if task == "regression" else value > baseline_metrics[metric]
            if improves:
                candidates.append(candidate)

    print("Experiment 4/8: diverse averaging and time-aware OOF Ridge stacking ...", flush=True)
    # 4. Diverse averaging and strictly time-aware OOF Ridge stacking.
    for task, report, train_frame, valid_frame, target_metric, baseline_metrics in [
        ("regression", reg_report, train, validation, "RMSE", reg_baseline),
        ("classification", cls_report, train, validation, "macro_F1", cls_baseline),
    ]:
        ensemble_rows, ensemble_candidates = _ensemble_experiments(task, report, train_frame, valid_frame, features, folds)
        for row, candidate in zip(ensemble_rows, ensemble_candidates):
            value = row["validation_metrics"][target_metric]
            improves = value < baseline_metrics[target_metric] if task == "regression" else value > baseline_metrics[target_metric]
            row["kept"] = bool(improves)
            experiments.append({"task": task, "name": row["experiment"], "metric": target_metric,
                                "before": round(baseline_metrics[target_metric], 6), "after": round(value, 6),
                                "decision": "eligible if best" if improves else "rejected"})
            if improves:
                (candidates_reg if task == "regression" else candidates_cls).append(candidate)

    print("Experiment 5/8: multi-horizon t+2/t+3 validation ...", flush=True)
    # 5. Multi-horizon validation uses the same original pipeline and feature set.
    horizon_rows = _horizon_experiments(train, validation, clean_validation, reg_model, cls_model, features)
    for item in horizon_rows:
        metric = "RMSE" if item["task"] == "regression" else "macro_F1"
        one_day = reg_baseline["RMSE"] if item["task"] == "regression" else cls_baseline["macro_F1"]
        experiments.append({"task": item["task"], "name": f"multi-horizon t+{item['horizon_days']}",
                            "metric": metric, "before": round(one_day, 6),
                            "after": round(item["validation_metrics"][metric], 6),
                            "decision": "diagnostic horizon; separate target"})

    print("Experiment 7/8: checking for optional weather observations ...", flush=True)
    # 7. Weather experiment is not run unless a weather file is provided.
    weather_candidates = [path for path in (ROOT / "data/raw").glob("*") if "weather" in path.name.lower() and path.is_file()]
    weather = {"status": "not_run", "reason": "No weather file was provided under ml/data/raw/.",
               "expected_columns": ["Date", "City", "temperature", "humidity", "wind_speed", "rainfall"]}
    if weather_candidates:
        weather = {"status": "file_found_but_not_integrated", "files": [str(path) for path in weather_candidates],
                   "reason": "Weather schema and observation timing require confirmation before adding features."}
    else:
        experiments.extend([
            {"task": "regression", "name": "weather features", "metric": "RMSE",
             "before": round(reg_baseline["RMSE"], 6), "after": None, "decision": "not run · no weather file provided",
             "details": "Expected observed weather columns are listed in the weather section."},
            {"task": "classification", "name": "weather features", "metric": "macro_F1",
             "before": round(cls_baseline["macro_F1"], 6), "after": None, "decision": "not run · no weather file provided",
             "details": "Expected observed weather columns are listed in the weather section."},
        ])

    selected_reg = min(candidates_reg, key=lambda candidate: candidate["metrics"]["RMSE"])
    selected_cls = max(candidates_cls, key=lambda candidate: candidate["metrics"]["macro_F1"])
    final_reg, final_cls = selected_reg["model"], selected_cls["model"]
    selected_reg_fit_features = selected_reg["features"]
    # 6. Calibrate the selected regression model itself on a chronological tail
    # held out from training; validation is used only to report empirical coverage.
    conformal = _conformal_calibration(train, validation, selected_reg)
    experiments.append({"task": "regression", "name": "80% split-conformal interval for selected model", "metric": "coverage",
                        "before": .8, "after": round(conformal["validation_coverage"], 6),
                        "decision": "calibrated on a held-out tail of training dates"})

    print("Experiment 8/8: validation error analysis ...", flush=True)
    errors = _error_analysis(
        validation,
        _predict_regression_candidate(final_reg, validation, selected_reg_fit_features),
        clean_validation,
    )
    pd.DataFrame(errors["city_errors"]).to_csv(OUT_DIR / "validation_city_errors.csv", index=False)
    pd.DataFrame(errors["season_errors"]).to_csv(OUT_DIR / "validation_season_errors.csv", index=False)

    # FINAL TEST ACCESS: load target rows only now, after all choices are fixed.
    all_features = pd.read_csv(FEATURES_PATH, parse_dates=["Date"])
    all_features["Date"] = pd.to_datetime(all_features["Date"], errors="coerce").dt.normalize()
    all_features["target_date"] = all_features["Date"] + pd.Timedelta(days=1)
    test = all_features.loc[all_features["target_date"].between(CONFIG.test_start, CONFIG.test_end)].copy()
    test = test.sort_values(["target_date", "City"], kind="stable").reset_index(drop=True)
    def candidate_frame(candidate: dict[str, Any]) -> pd.DataFrame:
        names = candidate["features"]
        frame = test[names].copy()
        numeric_names = [name for name in names if name != "City"]
        frame[numeric_names] = frame[numeric_names].apply(pd.to_numeric, errors="coerce")
        return frame

    X_test_reg = candidate_frame(selected_reg)
    X_test_cls = candidate_frame(selected_cls)
    final_reg_prediction = np.asarray(final_reg.predict(X_test_reg), dtype=float)
    final_cls_prediction = np.asarray(final_cls.predict(X_test_cls), dtype=int)
    final_reg_test_metrics = _score_reg(test[TARGET_REG], final_reg_prediction)
    final_cls_test_metrics = _score_cls(test[TARGET_CLS], final_cls_prediction)

    # Apply the precomputed train-only conformal radius to the selected regressor.
    radius = conformal["interval_radius_AQI"]
    final_reg_test_metrics["conformal_80_interval_coverage"] = float(np.mean(
        (test[TARGET_REG].to_numpy() >= final_reg_prediction - radius)
        & (test[TARGET_REG].to_numpy() <= final_reg_prediction + radius)
    ))

    # Read the old baseline test values only after final selection, for the refreshed table.
    old_baselines = _read_json(BASELINE_REPORT_PATH)
    comparison_rows = []
    for task, name, candidate, validation_metrics, test_metrics, metric_name in [
        ("regression", "Block 5 best", {"name": "XGBoost Regressor"}, reg_baseline, None, "RMSE"),
        ("regression", "Final selected", selected_reg, selected_reg["metrics"], final_reg_test_metrics, "RMSE"),
        ("classification", "Block 6 best", {"name": "Random Forest · balanced"}, cls_baseline, None, "macro_F1"),
        ("classification", "Final selected", selected_cls, selected_cls["metrics"], final_cls_test_metrics, "macro_F1"),
    ]:
        comparison_rows.append({"task": task, "model": name, "candidate": candidate["name"],
                                "validation_metric": metric_name, "validation_value": validation_metrics[metric_name],
                                "validation_metrics": validation_metrics, "test_metrics": test_metrics})
    for task, baseline_key, metric_name in [("regression", "regression", "RMSE"),
                                            ("classification", "classification", "macro_F1")]:
        for baseline_name, metrics in old_baselines["baseline_results"]["validation"][baseline_key].items():
            comparison_rows.append({"task": task, "model": f"Baseline · {baseline_name}",
                                    "candidate": baseline_name, "period": "validation",
                                    "validation_metric": metric_name, "validation_value": metrics.get(metric_name),
                                    "validation_metrics": metrics, "test_metrics": None})
    for task, baseline_key in [("regression", "regression"), ("classification", "classification")]:
        for baseline_name, metrics in old_baselines["baseline_results"]["test"][baseline_key].items():
            comparison_rows.append({"task": task, "model": f"Baseline · {baseline_name}",
                                    "candidate": baseline_name, "period": "test",
                                    "validation_metric": None,
                                    "validation_value": None, "test_metrics": metrics})
    comparison_path = OUT_DIR / "updated_comparison.json"
    comparison_path.write_text(json.dumps(comparison_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.json_normalize(comparison_rows).to_csv(OUT_DIR / "updated_comparison.csv", index=False)

    # Final selected pipelines are persisted with exact inference feature lists.
    reg_path = ROOT / "models/aqi_regressor_final.joblib"
    cls_path = ROOT / "models/aqi_bucket_classifier_final.joblib"
    joblib.dump(final_reg, reg_path)
    joblib.dump(final_cls, cls_path)
    final_metadata = {
        "prediction_interval": {"nominal_coverage": conformal["nominal_coverage"],
                                "interval_radius_AQI": conformal["interval_radius_AQI"],
                                "calibration_method": conformal["calibration_method"],
                                "calibration_train_date_start": conformal["calibration_train_date_start"],
                                "calibration_train_date_end": conformal["calibration_train_date_end"],
                                "calibration_rows": conformal["calibration_rows"]},
        "regression": {"model": selected_reg["name"], "feature_columns": selected_reg_fit_features,
                       "validation_metrics": selected_reg["metrics"], "test_metrics": final_reg_test_metrics,
                       "test_evaluated_after_selection_once": True, "model_file": str(reg_path)},
        "classification": {"model": selected_cls["name"], "feature_columns": selected_cls["features"],
                           "validation_metrics": selected_cls["metrics"], "test_metrics": final_cls_test_metrics,
                           "test_evaluated_after_selection_once": True, "model_file": str(cls_path)},
    }
    (ROOT / "models/final_models_metadata.json").write_text(json.dumps(final_metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    report_text = _markdown_report(experiments, {"regression": selected_reg, "classification": selected_cls},
                                   optuna_info, weather, horizon_rows, conformal, errors,
                                   {"regression": final_reg_test_metrics, "classification": final_cls_test_metrics}, comparison_path)
    REPORT_MD.write_text(report_text, encoding="utf-8")
    json_report = {"experiments": experiments, "optuna": optuna_info, "weather": weather,
                   "multi_horizon_validation": horizon_rows, "conformal": conformal,
                   "validation_error_analysis": errors,
                   "final_selection": {"regression": selected_reg["name"], "classification": selected_cls["name"]},
                   "final_test_metrics": {"regression": final_reg_test_metrics, "classification": final_cls_test_metrics},
                   "updated_comparison": str(comparison_path)}
    (OUT_DIR / "experiments.json").write_text(json.dumps(json_report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Selected regression: {selected_reg['name']} (validation RMSE {selected_reg['metrics']['RMSE']:.3f})")
    print(f"Selected classifier: {selected_cls['name']} (validation macro-F1 {selected_cls['metrics']['macro_F1']:.3f})")
    print("Final test evaluation complete.")
    print(f"Experiments log: {REPORT_MD}")
    print(f"Updated comparison: {comparison_path}")


if __name__ == "__main__":
    # Ensure custom final estimator classes remain importable when this module
    # is launched with `python -m ml.run_experiments` and later loaded by joblib.
    import sys
    sys.modules.setdefault("ml.run_experiments", sys.modules[__name__])
    for _class in [GroupedModel, AveragingRegressor, StackedRegressor, AveragingClassifier, StackedClassifier]:
        _class.__module__ = "ml.run_experiments"
    main()
