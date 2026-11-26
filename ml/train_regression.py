"""Tune and evaluate next-day AQI regressors using chronological holdouts only."""

from __future__ import annotations

import argparse
import json
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import RandomizedSearchCV, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from .metrics import regression_metrics
    from .split import SplitConfig, expanding_window_folds, make_temporal_splits
except ImportError:  # Running as `python -m ml.train_regression`.
    from ml.metrics import regression_metrics
    from ml.split import SplitConfig, expanding_window_folds, make_temporal_splits


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data/processed/features.csv"
BASELINES_PATH = ROOT / "reports/baselines.json"
OUTPUT_DIR = ROOT / "reports/regression"
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "aqi_regressor.joblib"
TARGET = "target_AQI_next_day"
SEED = 2026
META_COLUMNS = {"City", "Date", "target_date", TARGET, "target_AQI_Bucket_next_day"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--baselines", type=Path, default=BASELINES_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--search-metric", choices=["RMSE", "MAE"], default="RMSE")
    parser.add_argument("--n-iter", type=int, default=5,
                        help="Randomized configurations per model; CV remains chronological.")
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel search jobs (default 1 for predictable memory use).")
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--train-start", default="2015-01-01")
    parser.add_argument("--train-end", default="2018-12-31")
    parser.add_argument("--validation-start", default="2019-01-01")
    parser.add_argument("--validation-end", default="2019-12-31")
    parser.add_argument("--test-start", default="2020-01-01")
    parser.add_argument("--test-end", default="2020-12-31")
    return parser.parse_args()


def build_model_search_spaces(seed: int = SEED) -> tuple[dict[str, tuple[Any, dict[str, Any]]], list[str]]:
    """Return required regression estimators and randomized parameter spaces."""
    models: dict[str, tuple[Any, dict[str, Any]]] = {}

    def scaled(estimator: Any) -> Pipeline:
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("model", estimator)])

    def tree(estimator: Any) -> Pipeline:
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])

    models["Linear Regression"] = (scaled(LinearRegression()), {
        "model__fit_intercept": [True, False],
    })
    models["Ridge"] = (scaled(Ridge()), {
        "model__alpha": loguniform(1e-3, 1e3),
        "model__fit_intercept": [True, False],
    })
    models["Lasso"] = (scaled(Lasso(max_iter=5000, tol=1e-3, random_state=seed)), {
        "model__alpha": loguniform(1e-2, 10),
        "model__fit_intercept": [True, False],
    })
    models["ElasticNet"] = (scaled(ElasticNet(max_iter=5000, tol=1e-3, random_state=seed)), {
        "model__alpha": loguniform(1e-2, 10),
        "model__l1_ratio": uniform(0.05, 0.90),
        "model__fit_intercept": [True, False],
    })
    models["SVR (RBF)"] = (scaled(SVR(kernel="rbf")), {
        "model__C": loguniform(0.1, 100),
        "model__gamma": ["scale", "auto"],
        "model__epsilon": loguniform(0.01, 2),
    })
    models["Random Forest"] = (tree(RandomForestRegressor(random_state=seed, n_jobs=1)), {
        "model__n_estimators": [20, 40],
        "model__max_depth": [8, 12],
        "model__min_samples_leaf": [2, 4, 8],
        "model__max_features": ["sqrt", 0.5],
        "model__max_leaf_nodes": [64, 128],
    })
    models["Gradient Boosting"] = (tree(GradientBoostingRegressor(random_state=seed)), {
        "model__n_estimators": [30, 60],
        "model__learning_rate": loguniform(0.02, 0.15),
        "model__max_depth": [2, 3],
        "model__subsample": [0.75, 1.0],
        "model__max_features": ["sqrt"],
    })

    try:
        from xgboost import XGBRegressor
        models["XGBoost Regressor"] = (tree(XGBRegressor(
            objective="reg:squarederror", random_state=seed, n_jobs=1, verbosity=0,
        )), {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": randint(2, 7),
            "model__learning_rate": loguniform(0.02, 0.15),
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.65, 0.35),
            "model__reg_lambda": loguniform(0.1, 10),
        })
    except ImportError:
        pass

    unavailable: list[str] = []
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = (tree(LGBMRegressor(random_state=seed, n_jobs=1, verbosity=-1)), {
            "model__n_estimators": [100, 200, 300],
            "model__num_leaves": randint(15, 64),
            "model__learning_rate": loguniform(0.02, 0.15),
            "model__max_depth": [-1, 8, 12],
            "model__subsample": uniform(0.7, 0.3),
            "model__colsample_bytree": uniform(0.65, 0.35),
            "model__reg_lambda": loguniform(0.1, 10),
        })
    except ImportError:
        unavailable.append("LightGBM (not installed)")
    return models, unavailable


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _plot_comparison(rows: list[dict[str, Any]], path: Path) -> None:
    frame = pd.DataFrame(rows)
    models = list(dict.fromkeys(frame["model"].tolist()))
    positions = np.arange(len(models))
    width = 0.36
    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(models) * 1.1), 10), sharex=True)
    for axis, metric, title in zip(axes, ["MAE", "RMSE"], ["Mean absolute error", "Root mean squared error"]):
        for offset, (period, color) in enumerate([("validation", "#3d89b5"), ("test", "#e28959")]):
            values = [next((row.get(metric) for row in rows if row["model"] == model and row["period"] == period), np.nan)
                      for model in models]
            axis.bar(positions + (offset - .5) * width, values, width, label=period.title(), color=color)
        axis.set_ylabel(metric)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
        axis.legend(frameon=False)
    axes[-1].set_xticks(positions, models, rotation=35, ha="right")
    fig.suptitle("AQI next-day regression · baselines and tuned models", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_predictions(actual: np.ndarray, predicted: np.ndarray, path: Path, title: str) -> None:
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predicted, alpha=.28, s=15, color="#287eaa", edgecolors="none")
    low = float(min(np.nanmin(actual), np.nanmin(predicted)))
    high = float(max(np.nanmax(actual), np.nanmax(predicted)))
    axis.plot([low, high], [low, high], linestyle="--", color="#db7549", linewidth=1.5)
    axis.set_xlabel("Actual next-day AQI")
    axis.set_ylabel("Predicted next-day AQI")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _tree_importances(fitted: Pipeline, feature_names: list[str], model_name: str) -> pd.DataFrame | None:
    estimator = fitted.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return None
    values = np.asarray(estimator.feature_importances_, dtype=float)
    return pd.DataFrame({"model": model_name, "feature": feature_names, "importance": values}).sort_values(
        "importance", ascending=False,
    )


def _breakdowns(frame: pd.DataFrame, predictions: np.ndarray, period: str) -> list[dict[str, Any]]:
    scored = frame[["City", "target_date", TARGET]].copy()
    scored["prediction"] = predictions
    scored["season"] = np.select(
        [scored["target_date"].dt.month.isin([12, 1, 2]),
         scored["target_date"].dt.month.isin([3, 4, 5]),
         scored["target_date"].dt.month.isin([6, 7, 8, 9])],
        ["winter", "pre_monsoon", "monsoon"], default="post_monsoon",
    )
    rows: list[dict[str, Any]] = []
    for dimension in ["City", "season"]:
        for value, group in scored.groupby(dimension, sort=True):
            metrics = regression_metrics(group[TARGET], group["prediction"])
            rows.append({"period": period, "breakdown": dimension.lower(), "group": str(value), **metrics})
    return rows


def _diagnostics_text(model_name: str, metric: str, model_value: float | None,
                      baseline_value: float | None, validation_rows: list[dict[str, Any]]) -> str:
    if model_value is None or baseline_value is None:
        gap = "not comparable (missing metric)"
    else:
        gap = f"{((baseline_value - model_value) / abs(baseline_value) * 100):.2f}% lower error" if model_value < baseline_value else f"{((model_value - baseline_value) / abs(baseline_value) * 100):.2f}% higher error"
    ranked = sorted(validation_rows, key=lambda row: float("inf") if row.get(metric) is None else row[metric])[:5]
    ranking = ", ".join(f"{row['model']}={row.get(metric):.3f}" for row in ranked if row.get(metric) is not None)
    return (f"{model_name} validation {metric}={model_value:.3f} vs persistence={baseline_value:.3f} ({gap}). "
            f"Top validation results: {ranking}.")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    for path in [args.features, args.baselines]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    if args.n_iter < 1 or args.cv_splits < 2 or args.permutation_repeats < 1:
        raise ValueError("n-iter and permutation-repeats must be positive; cv-splits must be at least 2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.features, parse_dates=["Date"])
    config = SplitConfig(
        train_start=args.train_start, train_end=args.train_end,
        validation_start=args.validation_start, validation_end=args.validation_end,
        test_start=args.test_start, test_end=args.test_end,
    )
    splits, _ = make_temporal_splits(data, config)
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Configured train, validation, and test ranges must each contain rows")

    feature_names = [column for column in data.columns if column not in META_COLUMNS]
    X_train = train[feature_names].apply(pd.to_numeric, errors="coerce")
    X_validation = validation[feature_names].apply(pd.to_numeric, errors="coerce")
    X_test = test[feature_names].apply(pd.to_numeric, errors="coerce")
    y_train = pd.to_numeric(train[TARGET], errors="coerce")
    y_validation = pd.to_numeric(validation[TARGET], errors="coerce")
    y_test = pd.to_numeric(test[TARGET], errors="coerce")
    if X_train.shape[1] == 0:
        raise ValueError("No numeric feature columns found")

    folds = expanding_window_folds(train.reset_index(drop=True), n_splits=args.cv_splits)
    cv = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in folds]
    scorer = "neg_root_mean_squared_error" if args.search_metric == "RMSE" else "neg_mean_absolute_error"
    models, unavailable = build_model_search_spaces(SEED)
    tuned: dict[str, Pipeline] = {}
    model_records: dict[str, Any] = {}
    validation_predictions: dict[str, np.ndarray] = {}

    print(f"Tuning {len(models)} models with {args.n_iter} randomized candidates and {args.cv_splits} expanding date folds.")
    print(f"Train={len(train):,}; validation={len(validation):,}; test reserved={len(test):,}. Search metric={args.search_metric}.")
    for model_number, (name, (estimator, distributions)) in enumerate(models.items(), start=1):
        print(f"[{model_number}/{len(models)}] Tuning {name} ...", flush=True)
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=distributions,
            n_iter=args.n_iter,
            scoring=scorer,
            cv=cv,
            refit=True,
            random_state=SEED + model_number,
            n_jobs=args.n_jobs,
            error_score="raise",
            return_train_score=False,
            verbose=0,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            search.fit(X_train, y_train)
        best = search.best_estimator_
        validation_pred = np.asarray(best.predict(X_validation), dtype=float)
        val_metrics = regression_metrics(y_validation, validation_pred)
        tuned[name] = best
        validation_predictions[name] = validation_pred
        model_records[name] = {
            "best_params": search.best_params_,
            "best_cv_score": float(-search.best_score_),
            "cv_metric": args.search_metric,
            "validation_metrics": val_metrics,
            "validation_predictions_cached": True,
        }
        print(f"    best CV {args.search_metric}={-search.best_score_:.3f}; validation MAE={val_metrics['MAE']:.3f}; RMSE={val_metrics['RMSE']:.3f}")

    selection_metric = "RMSE" if args.search_metric == "RMSE" else "MAE"
    winner_name = min(models, key=lambda name: model_records[name]["validation_metrics"][selection_metric])
    winner = tuned[winner_name]
    print(f"Validation winner: {winner_name} by {selection_metric}.")

    # Test is accessed only after all tuning and winner selection are complete.
    # Each fitted candidate predicts the test set once for the required comparison.
    print("Scoring each tuned candidate once on the untouched test set ...", flush=True)
    test_predictions: dict[str, np.ndarray] = {}
    for name, estimator in tuned.items():
        test_predictions[name] = np.asarray(estimator.predict(X_test), dtype=float)
        model_records[name]["test_metrics"] = regression_metrics(y_test, test_predictions[name])

    baseline_report = json.loads(args.baselines.read_text(encoding="utf-8"))
    baseline_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []
    for period in ["validation", "test"]:
        for name, metrics in baseline_report["baseline_results"][period]["regression"].items():
            baseline_rows.append({"model": f"Baseline · {name}", "period": period, **metrics})
            table_rows.append({"model": f"Baseline · {name}", "period": period, **metrics})
        for name, record in model_records.items():
            metrics = record["validation_metrics"] if period == "validation" else record["test_metrics"]
            table_rows.append({"model": name, "period": period, **metrics})
    table_rows.sort(key=lambda row: (0 if row["period"] == "validation" else 1, row["model"]))
    comparison_frame = pd.DataFrame(table_rows)
    comparison_csv_path = args.output_dir / "model_comparison.csv"
    comparison_json_path = args.output_dir / "model_comparison.json"
    comparison_frame.to_csv(comparison_csv_path, index=False)
    comparison_json_path.write_text(json.dumps(
        comparison_frame.replace({np.nan: None}).to_dict(orient="records"),
        indent=2, ensure_ascii=False, default=str,
    ), encoding="utf-8")

    persistence_validation = baseline_report["baseline_results"]["validation"]["regression"]["persistence"]
    persistence_value = persistence_validation.get(selection_metric)
    winner_validation_metric = model_records[winner_name]["validation_metrics"].get(selection_metric)
    beats_persistence = (winner_validation_metric is not None and persistence_value is not None
                         and winner_validation_metric < persistence_value)
    diagnostic = _diagnostics_text(winner_name, selection_metric, winner_validation_metric,
                                   persistence_value, [
                                       {"model": name, **record["validation_metrics"]}
                                       for name, record in model_records.items()
                                   ])

    # Visual diagnostics of the selected model use test predictions only for reporting.
    selected_test_prediction = test_predictions[winner_name]
    valid_test = y_test.notna().to_numpy() & np.isfinite(selected_test_prediction)
    test_actual = y_test.to_numpy(dtype=float)[valid_test]
    test_predicted = selected_test_prediction[valid_test]
    _plot_predictions(test_actual, test_predicted, args.output_dir / "predicted_vs_actual_test.png",
                      f"{winner_name} · test actual vs predicted")

    scored_test = test.loc[valid_test, ["City", "target_date", TARGET]].copy()
    scored_test["prediction"] = selected_test_prediction[valid_test]
    city_counts = scored_test["City"].value_counts()
    selected_cities = city_counts.head(3).index.tolist()
    fig, axis = plt.subplots(figsize=(15, 7))
    for city in selected_cities:
        city_rows = scored_test.loc[scored_test["City"].eq(city)].sort_values("target_date")
        axis.plot(city_rows["target_date"], city_rows[TARGET], linewidth=1.4, alpha=.75, label=f"{city} actual")
        axis.plot(city_rows["target_date"], city_rows["prediction"], linewidth=1.2, linestyle="--", label=f"{city} predicted")
    axis.set_title(f"{winner_name} · test time series for three cities")
    axis.set_xlabel("Target date")
    axis.set_ylabel("AQI")
    axis.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "test_time_series_three_cities.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    residuals = test_actual - test_predicted
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(residuals, bins=35, color="#397fa5", ax=axes[0])
    axes[0].set_title("Test residual distribution")
    axes[0].set_xlabel("Actual − predicted AQI")
    axes[1].scatter(test_predicted, residuals, alpha=.25, s=13, color="#397fa5", edgecolors="none")
    axes[1].axhline(0, color="#df7d4f", linestyle="--")
    axes[1].set_title("Test residuals vs predicted")
    axes[1].set_xlabel("Predicted AQI")
    axes[1].set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(args.output_dir / "test_residual_diagnostics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    _plot_comparison(table_rows, args.output_dir / "model_comparison.png")

    # Native impurity importances for every fitted tree model; no test labels used.
    importance_frames: list[pd.DataFrame] = []
    tree_models = {"Random Forest", "Gradient Boosting", "XGBoost Regressor", "LightGBM"}
    for name in tree_models.intersection(tuned):
        importance = _tree_importances(tuned[name], feature_names, name)
        if importance is not None:
            importance_frames.append(importance)
            top = importance.head(25).sort_values("importance")
            fig, axis = plt.subplots(figsize=(9, max(5, .24 * len(top))))
            axis.barh(top["feature"], top["importance"], color="#438fb1")
            axis.set_title(f"{name} · native feature importance")
            axis.set_xlabel("Importance")
            fig.tight_layout()
            fig.savefig(args.output_dir / f"feature_importance_{name.lower().replace(' ', '_')}.png",
                        dpi=180, bbox_inches="tight")
            plt.close(fig)
    if importance_frames:
        pd.concat(importance_frames, ignore_index=True).to_csv(args.output_dir / "tree_feature_importance.csv", index=False)

    # Permutation importance is measured on validation only, never on test.
    print("Computing validation permutation importance for the selected model ...", flush=True)
    permutation = permutation_importance(
        winner, X_validation, y_validation, scoring=scorer,
        n_repeats=args.permutation_repeats, random_state=SEED,
        n_jobs=args.n_jobs, max_samples=0.35,
    )
    permutation_frame = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std,
    }).sort_values("importance_mean", ascending=False)
    permutation_frame.to_csv(args.output_dir / "permutation_importance_validation.csv", index=False)
    top_permutation = permutation_frame.head(25).sort_values("importance_mean")
    fig, axis = plt.subplots(figsize=(9, max(5, .24 * len(top_permutation))))
    axis.barh(top_permutation["feature"], top_permutation["importance_mean"],
              xerr=top_permutation["importance_std"], color="#5297b5")
    axis.set_title(f"{winner_name} · permutation importance (validation)")
    axis.set_xlabel(f"Increase in {args.search_metric} when permuted")
    fig.tight_layout()
    fig.savefig(args.output_dir / "permutation_importance_validation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Learning curve uses only training rows and the same expanding date folds.
    print("Building the selected model's training-only learning curve ...", flush=True)
    learning_cv = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in folds]
    train_sizes, train_scores, validation_scores = learning_curve(
        winner, X_train, y_train, train_sizes=np.linspace(.25, 1.0, 4),
        cv=learning_cv, scoring=scorer, n_jobs=args.n_jobs,
        shuffle=False, return_times=False,
    )
    train_score_values = -train_scores.mean(axis=1)
    validation_score_values = -validation_scores.mean(axis=1)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(train_sizes, train_score_values, marker="o", label="Training")
    axis.plot(train_sizes, validation_score_values, marker="o", label="Expanding-window validation")
    axis.set_title(f"{winner_name} · learning curve ({args.search_metric})")
    axis.set_xlabel("Training rows")
    axis.set_ylabel(args.search_metric)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output_dir / "learning_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Per-city / per-season error uses cached validation predictions and the one
    # final test prediction pass above.
    breakdown_rows = []
    breakdown_rows += _breakdowns(validation, validation_predictions[winner_name], "validation")
    breakdown_rows += _breakdowns(test, selected_test_prediction, "test")
    pd.DataFrame(breakdown_rows).to_csv(args.output_dir / "per_city_per_season_errors.csv", index=False)

    # Persist the selected, train-only fit. Test data was used for reporting, not fitting.
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, args.model_path)
    best_validation_metrics = model_records[winner_name]["validation_metrics"]
    best_test_metrics = model_records[winner_name]["test_metrics"]
    train_dates = train["target_date"]
    metadata = {
        "model_name": winner_name,
        "best_params": model_records[winner_name]["best_params"],
        "target": TARGET,
        "feature_columns": feature_names,
        "selection_metric": selection_metric,
        "best_cv_score": model_records[winner_name]["best_cv_score"],
        "validation_metrics": best_validation_metrics,
        "test_metrics_reported_once": best_test_metrics,
        "beats_validation_persistence": beats_persistence,
        "training_target_date_start": train_dates.min().strftime("%Y-%m-%d"),
        "training_target_date_end": train_dates.max().strftime("%Y-%m-%d"),
        "training_feature_date_start": train["Date"].min().strftime("%Y-%m-%d"),
        "training_feature_date_end": train["Date"].max().strftime("%Y-%m-%d"),
        "validation_target_date_range": [validation["target_date"].min().strftime("%Y-%m-%d"),
                                          validation["target_date"].max().strftime("%Y-%m-%d")],
        "test_target_date_range": [test["target_date"].min().strftime("%Y-%m-%d"),
                                    test["target_date"].max().strftime("%Y-%m-%d")],
        "model_fit_rows": int(len(train)),
        "random_seed": SEED,
        "library_versions": {
            "python": __import__("platform").python_version(),
            "numpy": _version("numpy"), "pandas": _version("pandas"),
            "scikit_learn": _version("scikit-learn"), "xgboost": _version("xgboost"),
            "lightgbm": _version("lightgbm"),
        },
        "model_file": str(args.model_path),
    }
    metadata_path = args.models_dir / "aqi_regressor_metadata.json"
    feature_list_path = args.models_dir / "aqi_regressor_features.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    feature_list_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    report = {
        "protocol": {
            "selection": f"Lowest validation {selection_metric}; no test metrics used to select the winner.",
            "search": "RandomizedSearchCV with sklearn TimeSeriesSplit folds over unique training target dates only.",
            "test_access": "All fitted candidates were scored once after validation winner selection to satisfy the comparison report; no test-based tuning or selection.",
            "test_covid_note": "2020 includes the COVID-19 lockdown period.",
            "search_metric": args.search_metric,
            "n_iter": args.n_iter,
            "cv_splits": args.cv_splits,
            "train_rows": int(len(train)), "validation_rows": int(len(validation)), "test_rows": int(len(test)),
            "unavailable_models": unavailable,
        },
        "winner": winner_name,
        "beats_persistence_on_validation": beats_persistence,
        "validation_diagnostic": diagnostic,
        "models": model_records,
        "baselines": {period: baseline_report["baseline_results"][period]["regression"]
                      for period in ["validation", "test"]},
        "test_subperiod_metrics": {
            key: baseline_report["baseline_results"].get(key, {}).get("regression", {})
            for key in ["test Jan-Feb 2020", "test Apr-May 2020"]
        },
        "artifacts": {
            "comparison_csv": str(comparison_csv_path),
            "comparison_json": str(comparison_json_path),
            "comparison_chart": str(args.output_dir / "model_comparison.png"),
            "per_city_season_errors": str(args.output_dir / "per_city_per_season_errors.csv"),
            "best_model": str(args.model_path),
            "metadata": str(metadata_path),
            "feature_list": str(feature_list_path),
        },
    }
    report_path = args.output_dir / "regression_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"Winner: {winner_name}")
    print(f"Validation persistence {selection_metric}: {persistence_value:.3f}; winner: {winner_validation_metric:.3f}")
    print(f"Beats persistence on validation: {beats_persistence}")
    if not beats_persistence:
        print("DIAGNOSTICS: " + diagnostic)
        print("No model beat persistence on validation; inspect regression_report.json, model_comparison.csv, residual plots, and per-city/per-season errors.")
    print(f"Comparison report: {report_path}")
    print(f"Best model: {args.model_path}")
    return report


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
