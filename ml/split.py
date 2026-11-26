"""Leakage-safe chronological holdouts and expanding-window CV definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


@dataclass(frozen=True)
class SplitConfig:
    train_start: str = "2015-01-01"
    train_end: str = "2018-12-31"
    validation_start: str = "2019-01-01"
    validation_end: str = "2019-12-31"
    test_start: str = "2020-01-01"
    test_end: str = "2020-12-31"
    # Rows are assigned by the date of their next-day target, preventing a
    # sample on Dec 31 from carrying a Jan 1 target into the earlier split.
    date_basis: str = "target_date"


def make_temporal_splits(data: pd.DataFrame, config: SplitConfig | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Split rows by next-day target date; preserve chronological ordering."""
    config = config or SplitConfig()
    if "Date" not in data:
        raise ValueError("Feature table must contain a Date column")
    if config.date_basis != "target_date":
        raise ValueError("Only target_date split assignment is supported")
    frame = data.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame = frame.dropna(subset=["Date"]).copy()
    frame["target_date"] = frame["Date"] + pd.Timedelta(days=1)

    boundaries = {
        name: (pd.Timestamp(getattr(config, f"{name}_start")), pd.Timestamp(getattr(config, f"{name}_end")))
        for name in ["train", "validation", "test"]
    }
    for name, (start, end) in boundaries.items():
        if start > end:
            raise ValueError(f"{name} start must be on or before its end")
    ordered = [(name, *boundaries[name]) for name in ["train", "validation", "test"]]
    for (left_name, _, left_end), (right_name, right_start, _) in zip(ordered, ordered[1:]):
        if left_end >= right_start:
            raise ValueError(f"{left_name} and {right_name} date ranges overlap or are out of order")

    splits: dict[str, pd.DataFrame] = {}
    for name, (start, end) in boundaries.items():
        part = frame.loc[frame["target_date"].between(start, end)].copy()
        splits[name] = part.sort_values(["target_date", "City"], kind="stable").reset_index(drop=True)
    return splits, frame.sort_values(["target_date", "City"], kind="stable").reset_index(drop=True)


def expanding_window_folds(train: pd.DataFrame, n_splits: int = 5) -> list[dict[str, Any]]:
    """Use sklearn TimeSeriesSplit on unique dates, mapping folds back to rows.

    Splitting unique dates keeps all cities on a given date in the same fold.
    The validation blocks move forward; each training block expands from the
    beginning. No rows outside the training split enter this procedure.
    """
    if "target_date" not in train:
        raise ValueError("Training rows must include target_date")
    dates = pd.DatetimeIndex(pd.to_datetime(train["target_date"]).drop_duplicates().sort_values())
    if len(dates) <= n_splits:
        raise ValueError(f"Need more than {n_splits} unique training dates for TimeSeriesSplit")
    splitter = TimeSeriesSplit(n_splits=n_splits)
    folds: list[dict[str, Any]] = []
    target_dates = pd.to_datetime(train["target_date"])
    for fold_number, (train_date_positions, validation_date_positions) in enumerate(splitter.split(dates), start=1):
        fold_train_dates = dates[train_date_positions]
        fold_validation_dates = dates[validation_date_positions]
        train_rows = target_dates.isin(fold_train_dates)
        validation_rows = target_dates.isin(fold_validation_dates)
        folds.append({
            "fold": fold_number,
            "train_row_count": int(train_rows.sum()),
            "validation_row_count": int(validation_rows.sum()),
            "train_target_date_start": fold_train_dates.min().strftime("%Y-%m-%d"),
            "train_target_date_end": fold_train_dates.max().strftime("%Y-%m-%d"),
            "validation_target_date_start": fold_validation_dates.min().strftime("%Y-%m-%d"),
            "validation_target_date_end": fold_validation_dates.max().strftime("%Y-%m-%d"),
            "train_row_indices": train.index[train_rows].tolist(),
            "validation_row_indices": train.index[validation_rows].tolist(),
        })
    return folds


def class_balance(data: pd.DataFrame, labels: list[str]) -> dict[str, int]:
    if "target_AQI_Bucket_next_day" not in data:
        return {label: 0 for label in labels}
    counts = data["target_AQI_Bucket_next_day"].value_counts(dropna=False)
    return {label: int(counts.get(label, 0)) for label in labels}


def split_summary(splits: dict[str, pd.DataFrame], config: SplitConfig | None = None,
                  labels: list[str] | None = None) -> dict[str, Any]:
    config = config or SplitConfig()
    labels = labels or ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    result: dict[str, Any] = {"config": asdict(config), "date_assignment": "target_date = feature Date + 1 day"}
    for name, frame in splits.items():
        result[name] = {
            "row_count": int(len(frame)),
            "target_date_start": None if frame.empty else frame["target_date"].min().strftime("%Y-%m-%d"),
            "target_date_end": None if frame.empty else frame["target_date"].max().strftime("%Y-%m-%d"),
            "class_balance": class_balance(frame, labels),
        }
    return result
