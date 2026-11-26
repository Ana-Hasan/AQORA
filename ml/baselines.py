"""Evaluate simple time-safe AQI baselines on validation and held-out test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .metrics import AQI_BUCKETS, classification_metrics, regression_metrics
    from .split import SplitConfig, expanding_window_folds, make_temporal_splits, split_summary
except ImportError:  # Running as `python ml/baselines.py`.
    from metrics import AQI_BUCKETS, classification_metrics, regression_metrics
    from split import SplitConfig, expanding_window_folds, make_temporal_splits, split_summary


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data/processed/features.csv"
CLEAN_PATH = ROOT / "data/processed/clean.csv"
REPORTS_DIR = ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "baselines.json"
TABLE_PATH = REPORTS_DIR / "baselines_table.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [
        ("train-start", "2015-01-01"), ("train-end", "2018-12-31"),
        ("validation-start", "2019-01-01"), ("validation-end", "2019-12-31"),
        ("test-start", "2020-01-01"), ("test-end", "2020-12-31"),
    ]:
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--clean", type=Path, default=CLEAN_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def _metric_row(context: str, task: str, baseline: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"context": context, "task": task, "baseline": baseline, **result}


def _render_table(rows: list[dict[str, Any]], path: Path) -> None:
    columns = ["context", "task", "baseline", "n", "MAE", "RMSE", "R2", "MAPE_percent",
               "accuracy", "macro_F1", "weighted_F1", "accuracy_within_one_bucket", "quadratic_weighted_kappa"]
    headings = ["Evaluation", "Task", "Baseline", "N", "MAE", "RMSE", "R²", "MAPE %",
                "Accuracy", "Macro F1", "Weighted F1", "Within 1", "QWK"]
    cell_rows: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        for column in columns:
            value = row.get(column)
            if value is None:
                cells.append("—")
            elif column == "n":
                cells.append(f"{value:,}")
            elif column in {"context", "task", "baseline"}:
                cells.append(str(value))
            else:
                cells.append(f"{value:.3f}" if isinstance(value, (int, float, np.number)) else "—")
        cell_rows.append(cells)
    fig_height = max(4.5, .43 * (len(cell_rows) + 1))
    fig, axis = plt.subplots(figsize=(19, fig_height))
    axis.axis("off")
    table = axis.table(cellText=cell_rows, colLabels=headings, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, _column), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#174b70")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#edf4f8")
    axis.set_title("AQORA · Baseline evaluation", fontsize=16, weight="bold", color="#173c56", pad=22)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_baselines(features_path: Path = FEATURES_PATH, clean_path: Path = CLEAN_PATH,
                  reports_dir: Path = REPORTS_DIR, config: SplitConfig | None = None,
                  cv_splits: int = 5) -> dict[str, Any]:
    if not features_path.is_file():
        raise FileNotFoundError(f"Feature table not found: {features_path}. Run python ml/features.py first.")
    if not clean_path.is_file():
        raise FileNotFoundError(f"Cleaned data not found: {clean_path}. Run python ml/scripts/prepare_data.py first.")
    if cv_splits < 2:
        raise ValueError("--cv-splits must be at least 2")

    data = pd.read_csv(features_path, parse_dates=["Date"])
    clean = pd.read_csv(clean_path, parse_dates=["Date"], usecols=["City", "Date", "AQI", "AQI_Bucket"])
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce").dt.normalize()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce").dt.normalize()
    data = data.merge(clean, on=["City", "Date"], how="left", validate="one_to_one", suffixes=("", "_current"))
    if "AQI_current" in data:
        data["AQI_current"] = data["AQI_current"]
    elif "AQI" in data:
        data = data.rename(columns={"AQI": "AQI_current"})
    if "AQI_Bucket_current" not in data:
        if "AQI_Bucket" in data:
            data = data.rename(columns={"AQI_Bucket": "AQI_Bucket_current"})
    data["AQI_current"] = pd.to_numeric(data["AQI_current"], errors="coerce")

    # Trailing mean includes the known AQI on day t and at most the seven days
    # ending at t. All values are city-local and prior to target day t+1.
    ordered = clean.copy().sort_values(["City", "Date"], kind="stable")
    ordered["AQI"] = pd.to_numeric(ordered["AQI"], errors="coerce")
    ordered["aqi_rolling_7_mean"] = ordered.groupby("City", sort=False)["AQI"].transform(
        lambda values: values.rolling(window=7, min_periods=7).mean()
    )
    data = data.merge(ordered[["City", "Date", "aqi_rolling_7_mean"]], on=["City", "Date"],
                      how="left", validate="one_to_one")

    config = config or SplitConfig()
    splits, chronological = make_temporal_splits(data, config)
    if splits["train"].empty or splits["validation"].empty or splits["test"].empty:
        raise ValueError("Train, validation, and test must all have rows; check configured cut dates.")

    # Training-only fitted constants for the global-mean and majority baselines.
    train_targets = pd.to_numeric(splits["train"]["target_AQI_next_day"], errors="coerce")
    global_mean = float(train_targets.mean())
    training_buckets = splits["train"]["target_AQI_Bucket_next_day"].dropna()
    if training_buckets.empty:
        raise ValueError("Training split has no target AQI buckets")
    majority_class = str(training_buckets.value_counts().reindex(AQI_BUCKETS, fill_value=0).idxmax())

    cv_folds = expanding_window_folds(splits["train"], n_splits=cv_splits)
    cv_metadata = [{key: value for key, value in fold.items() if not key.endswith("_indices")} for fold in cv_folds]

    results: dict[str, Any] = {
        "protocol": {
            "note": "The 2020 test set includes the COVID-19 lockdown period; test metrics are also broken out for Jan-Feb 2020 and Apr-May 2020 to show distribution shift.",
            "covid_lockdown_period_in_test": True,
            "split_unit": "all cities together by target date; no row shuffling",
            "split_summary": split_summary(splits, config, AQI_BUCKETS),
            "training_only_time_series_cv": {
                "method": "sklearn.model_selection.TimeSeriesSplit on unique training target dates",
                "expanding_window": True,
                "n_splits": cv_splits,
                "folds": cv_metadata,
            },
            "fit_on_train_only": {"global_AQI_mean": global_mean, "majority_AQI_Bucket": majority_class},
        },
        "baseline_results": {},
    }
    table_rows: list[dict[str, Any]] = []
    evaluation_sets: list[tuple[str, pd.DataFrame]] = [
        ("validation", splits["validation"]), ("test", splits["test"]),
        ("test Jan-Feb 2020", splits["test"].loc[splits["test"]["target_date"].between("2020-01-01", "2020-02-29")]),
        ("test Apr-May 2020", splits["test"].loc[splits["test"]["target_date"].between("2020-04-01", "2020-05-31")]),
    ]

    for context, evaluation in evaluation_sets:
        y_reg = pd.to_numeric(evaluation["target_AQI_next_day"], errors="coerce")
        y_cls = evaluation["target_AQI_Bucket_next_day"]
        regression_predictions = {
            "persistence": pd.to_numeric(evaluation["AQI_current"], errors="coerce"),
            "7-day rolling mean": pd.to_numeric(evaluation["aqi_rolling_7_mean"], errors="coerce"),
            "global mean": pd.Series(global_mean, index=evaluation.index, dtype=float),
        }
        classification_predictions = {
            "majority class": pd.Series(majority_class, index=evaluation.index, dtype="string"),
            "persistence": evaluation["AQI_Bucket_current"].astype("string"),
        }
        results["baseline_results"][context] = {"regression": {}, "classification": {}}
        for baseline_name, prediction in regression_predictions.items():
            metric = regression_metrics(y_reg, prediction)
            results["baseline_results"][context]["regression"][baseline_name] = metric
            table_rows.append(_metric_row(context, "regression", baseline_name, metric))
        for baseline_name, prediction in classification_predictions.items():
            metric = classification_metrics(y_cls, prediction, labels=AQI_BUCKETS)
            results["baseline_results"][context]["classification"][baseline_name] = metric
            table_rows.append(_metric_row(context, "classification", baseline_name, metric))

    reports_dir.mkdir(parents=True, exist_ok=True)
    results_path = reports_dir / "baselines.json"
    table_path = reports_dir / "baselines_table.png"
    results_path.write_text(json.dumps(_safe_json(results), indent=2, ensure_ascii=False), encoding="utf-8")
    _render_table(table_rows, table_path)
    results["artifacts"] = {"json": str(results_path), "table_image": str(table_path)}

    print("Chronological split counts and next-day class balance:")
    for name in ["train", "validation", "test"]:
        summary = results["protocol"]["split_summary"][name]
        print(f"  {name}: {summary['row_count']:,} rows, {summary['target_date_start']} to {summary['target_date_end']}")
        print(f"    classes: {json.dumps(summary['class_balance'])}")
    print("Test year includes the COVID-19 lockdown period.")
    print(f"Expanding-window TimeSeriesSplit: {cv_splits} folds, training dates only.")
    for context, frame in evaluation_sets[2:]:
        print(f"  {context}: {len(frame):,} rows")
    print(f"Saved baseline metrics: {results_path}")
    print(f"Saved baseline results table: {table_path}")
    return results


def main() -> None:
    args = parse_args()
    config = SplitConfig(
        train_start=args.train_start, train_end=args.train_end,
        validation_start=args.validation_start, validation_end=args.validation_end,
        test_start=args.test_start, test_end=args.test_end,
    )
    run_baselines(args.features, args.clean, args.reports_dir, config, args.cv_splits)


if __name__ == "__main__":
    main()
