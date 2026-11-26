"""Leakage-safe, per-city daily feature engineering for next-day AQI forecasts.

Run from the repository root with ``python ml/features.py``. The single-row
builder accepts the 14 calendar days before day t plus the observed row for t;
that is the history needed for shift(1).rolling(14) to match batch features.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data/processed/clean.csv"
DEFAULT_OUTPUT = ROOT / "data/processed/features.csv"
DEFAULT_VALIDATION_REPORT = ROOT / "reports/feature_validation.json"

MAIN_SERIES = ["AQI", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
LAGS = [1, 2, 3, 7]
ROLLING_WINDOWS = [3, 7, 14]
ROLLING_AGGREGATIONS = ["mean", "std", "min", "max"]
TARGET_AQI = "target_AQI_next_day"
TARGET_BUCKET = "target_AQI_Bucket_next_day"
TARGET_COLUMNS = [TARGET_AQI, TARGET_BUCKET]


def _prepare_daily_frame(data: pd.DataFrame) -> pd.DataFrame:
    required = {"City", "Date", "AQI", "AQI_Bucket", *POLLUTANTS}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Feature input is missing columns: {', '.join(missing)}")
    frame = data.copy()
    frame["City"] = frame["City"].astype("string").str.strip()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame = frame.dropna(subset=["City", "Date"])
    frame = frame.loc[frame["City"].ne("")]
    for column in MAIN_SERIES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["AQI_Bucket"] = frame["AQI_Bucket"].astype("string").str.strip()
    frame = frame.sort_values(["City", "Date"], kind="stable")
    frame = frame.drop_duplicates(["City", "Date"], keep="first")

    # Ensure shift(7) means seven calendar days, even if an upstream file has
    # omitted dates. Missing daily records remain NaN; this module does not impute.
    daily_parts: list[pd.DataFrame] = []
    for city, group in frame.groupby("City", sort=True):
        group = group.set_index("Date").sort_index()
        dates = pd.date_range(group.index.min(), group.index.max(), freq="D")
        expanded = group.reindex(dates)
        expanded["City"] = city
        daily_parts.append(expanded.reset_index(names="Date"))
    if not daily_parts:
        return frame.iloc[0:0].copy().reset_index(drop=True)
    return pd.concat(daily_parts, ignore_index=True).sort_values(["City", "Date"], kind="stable").reset_index(drop=True)


def _engineer_all_rows(data: pd.DataFrame, city_categories: Sequence[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    frame = _prepare_daily_frame(data)
    if frame.empty:
        raise ValueError("No valid city/date observations are available for feature generation.")
    categories = sorted(frame["City"].dropna().astype(str).unique()) if city_categories is None else list(city_categories)
    if len(categories) != len(set(categories)):
        raise ValueError("city_categories must not contain duplicates")

    group = frame.groupby("City", sort=False)
    feature_values: dict[str, pd.Series] = {}

    # Lags are strictly earlier observations within the same city.
    for column in MAIN_SERIES:
        for lag in LAGS:
            feature_values[f"{column}_lag_{lag}"] = group[column].shift(lag)

        # Shift before rolling, so the value for day t excludes day t itself.
        shifted = group[column].shift(1)
        shifted_groups = shifted.groupby(frame["City"], sort=False)
        for window in ROLLING_WINDOWS:
            rolling = shifted_groups.rolling(window=window, min_periods=window)
            for aggregation in ROLLING_AGGREGATIONS:
                values = getattr(rolling, aggregation)().reset_index(level=0, drop=True)
                feature_values[f"{column}_roll_{window}_{aggregation}"] = values.reindex(frame.index)

        feature_values[f"{column}_diff_1"] = group[column].diff(1)
        feature_values[f"{column}_pct_change_1"] = group[column].pct_change(periods=1, fill_method=None)

    # Calendar features are deterministic from the row's date.
    month_angle = 2 * np.pi * (frame["Date"].dt.month - 1) / 12
    weekday_angle = 2 * np.pi * frame["Date"].dt.dayofweek / 7
    year_length = np.where(frame["Date"].dt.is_leap_year, 366, 365)
    year_angle = 2 * np.pi * (frame["Date"].dt.dayofyear - 1) / year_length
    feature_values["month_sin"] = pd.Series(np.sin(month_angle), index=frame.index)
    feature_values["month_cos"] = pd.Series(np.cos(month_angle), index=frame.index)
    feature_values["day_of_week_sin"] = pd.Series(np.sin(weekday_angle), index=frame.index)
    feature_values["day_of_week_cos"] = pd.Series(np.cos(weekday_angle), index=frame.index)
    feature_values["day_of_year_sin"] = pd.Series(np.sin(year_angle), index=frame.index)
    feature_values["day_of_year_cos"] = pd.Series(np.cos(year_angle), index=frame.index)

    month = frame["Date"].dt.month
    seasons = pd.Series(np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9])],
        ["winter", "pre_monsoon", "monsoon"], default="post_monsoon",
    ), index=frame.index)
    for season in ["winter", "pre_monsoon", "monsoon", "post_monsoon"]:
        feature_values[f"season_{season}"] = seasons.eq(season).astype("int8")
    feature_values["post_monsoon_crop_burning_period"] = month.isin([10, 11]).astype("int8")

    # Ratios use same-day values (available at day t); zero denominators stay missing.
    feature_values["PM2.5_to_PM10_ratio"] = frame["PM2.5"].div(frame["PM10"].replace(0, np.nan))

    city_values = frame["City"].astype("string")
    city_one_hot = pd.get_dummies(
        pd.Categorical(city_values, categories=categories),
        prefix="city", dtype="int8",
    )
    city_one_hot.index = frame.index
    features = pd.concat([pd.DataFrame(feature_values, index=frame.index), city_one_hot], axis=1)
    features = features.replace([np.inf, -np.inf], np.nan)

    next_date = group["Date"].shift(-1)
    next_aqi = group["AQI"].shift(-1)
    next_bucket = group["AQI_Bucket"].shift(-1)
    has_next_calendar_day = next_date.eq(frame["Date"] + pd.Timedelta(days=1))
    targets = pd.DataFrame({
        TARGET_AQI: next_aqi.where(has_next_calendar_day),
        TARGET_BUCKET: next_bucket.where(has_next_calendar_day),
    }, index=frame.index)

    result = pd.concat([
        frame[["City", "Date"]].reset_index(drop=True),
        features.reset_index(drop=True),
        targets.reset_index(drop=True),
    ], axis=1)
    feature_columns = list(features.columns)
    return result, feature_columns


def build_feature_table(data: pd.DataFrame, city_categories: Sequence[str] | None = None) -> pd.DataFrame:
    """Create one supervised feature row per city/day with both next-day targets.

    Rows are dropped only when either next-day target is absent. Feature NaNs are
    preserved for later train-only imputation in the model training pipeline.
    """
    result, _ = _engineer_all_rows(data, city_categories=city_categories)
    return result.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)


def build_single_row_features(
    last_14_days: pd.DataFrame,
    current_day: pd.Series | dict[str, Any],
    city_categories: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build features for day t from 14 prior daily rows and day t's observation.

    ``last_14_days`` must contain the 14 consecutive calendar dates immediately
    before ``current_day['Date']`` for the same city. `current_day` is the new
    observed row at t. It returns a one-row DataFrame with the same feature
    columns as batch generation; target columns are intentionally omitted.
    """
    current = pd.DataFrame([dict(current_day)])
    prior = _prepare_daily_frame(last_14_days)
    if len(prior) != 14:
        raise ValueError(f"last_14_days must contain exactly 14 daily rows; received {len(prior)}")
    current = _prepare_daily_frame(current)
    if len(current) != 1:
        raise ValueError("current_day must contain one valid city/date row")
    city = str(current.loc[0, "City"])
    if not prior["City"].eq(city).all():
        raise ValueError("All history rows and current_day must belong to the same city")
    current_date = current.loc[0, "Date"]
    expected_dates = pd.date_range(current_date - pd.Timedelta(days=14), periods=14, freq="D")
    if not pd.DatetimeIndex(prior["Date"]).equals(expected_dates):
        raise ValueError("last_14_days must be the 14 consecutive calendar dates immediately before current_day")

    combined = pd.concat([prior, current], ignore_index=True)
    engineered, feature_columns = _engineer_all_rows(combined, city_categories=city_categories)
    row = engineered.loc[engineered["Date"].eq(current_date), feature_columns]
    if len(row) != 1:
        raise RuntimeError("Could not identify the engineered current-day row")
    return row.reset_index(drop=True)


def _features_equal(left: pd.Series, right: pd.Series) -> bool:
    if list(left.index) != list(right.index):
        return False
    for column in left.index:
        a, b = left[column], right[column]
        if pd.isna(a) and pd.isna(b):
            continue
        if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
            # Pandas' rolling std can differ by a few ulps when evaluated over
            # the complete city series versus the 15-row online context.
            if not np.isclose(float(a), float(b), rtol=1e-8, atol=1e-10, equal_nan=True):
                return False
        elif a != b:
            return False
    return True


def run_leakage_and_single_row_checks(
    source_data: pd.DataFrame,
    feature_table: pd.DataFrame,
    feature_columns: Sequence[str],
    sample_size: int = 12,
    seed: int = 2026,
) -> dict[str, Any]:
    """Perturb future records and compare sampled batch rows to online features."""
    source = _prepare_daily_frame(source_data)
    batch, _ = _engineer_all_rows(source)
    city_categories = sorted(source["City"].astype(str).unique())
    candidate_positions: list[int] = []
    for city, group in source.groupby("City", sort=True):
        city_rows = group.index.to_list()
        candidate_positions.extend(city_rows[14:-1])
    if not candidate_positions:
        raise ValueError("At least 16 daily rows in a city are required for validation")
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(candidate_positions, size=min(sample_size, len(candidate_positions)), replace=False).tolist())

    single_checked = 0
    leakage_checked = 0
    pollutant_columns = MAIN_SERIES
    for position in chosen:
        row = source.loc[position]
        city = row["City"]
        date = row["Date"]
        history = source.loc[source["City"].eq(city) & source["Date"].between(
            date - pd.Timedelta(days=14), date - pd.Timedelta(days=1)
        )].copy()
        current = source.loc[position].drop(labels=[], errors="ignore")
        single = build_single_row_features(history, current, city_categories=city_categories)
        batch_row = batch.loc[(batch["City"].eq(city)) & batch["Date"].eq(date), list(feature_columns)].iloc[0]
        if not _features_equal(batch_row, single.iloc[0]):
            mismatched = [column for column in feature_columns if not _features_equal(batch_row[[column]], single.iloc[0][[column]])]
            raise AssertionError(f"Batch/single feature mismatch for {city} on {date.date()}: {mismatched[:12]}")
        single_checked += 1

        # Change all same-city measurements strictly after t. Day t's features
        # must be identical; the selected row's next-day target is allowed to change.
        city_data = source.loc[source["City"].eq(city)].copy()
        altered = city_data.copy()
        future_mask = altered["Date"].gt(date)
        future_positions = altered.index[future_mask]
        if len(future_positions):
            for offset, column in enumerate(pollutant_columns):
                values = pd.to_numeric(altered.loc[future_positions, column], errors="coerce")
                altered.loc[future_positions, column] = values.fillna(0) + (1000 + offset * 101)
            altered.loc[future_positions, "AQI_Bucket"] = "__future_perturbed__"
        altered_features, _ = _engineer_all_rows(altered, city_categories=city_categories)
        altered_row = altered_features.loc[altered_features["Date"].eq(date), list(feature_columns)].iloc[0]
        if not _features_equal(batch_row, altered_row):
            mismatched = [column for column in feature_columns if not _features_equal(batch_row[[column]], altered_row[[column]])]
            raise AssertionError(f"Future-data leakage for {city} on {date.date()}: {mismatched[:12]}")
        leakage_checked += 1

    return {
        "status": "passed",
        "seed": seed,
        "sampled_rows": len(chosen),
        "single_row_matches": single_checked,
        "future_perturbation_checks": leakage_checked,
        "feature_count": len(feature_columns),
        "features_after_day_t_used": False,
    }


def main() -> None:
    if not DEFAULT_INPUT.is_file():
        raise SystemExit(f"Processed clean data not found: {DEFAULT_INPUT}\nRun the data preparation step first.")
    data = pd.read_csv(DEFAULT_INPUT, parse_dates=["Date"])
    all_rows, feature_columns = _engineer_all_rows(data)
    feature_table = all_rows.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_csv(DEFAULT_OUTPUT, index=False, date_format="%Y-%m-%d")

    validation = run_leakage_and_single_row_checks(data, feature_table, feature_columns)
    DEFAULT_VALIDATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_VALIDATION_REPORT.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"Feature table: {DEFAULT_OUTPUT}")
    print(f"Rows with next-day targets: {len(feature_table):,}")
    print(f"Feature columns: {len(feature_columns):,}")
    print(f"Leakage and single-row checks: {validation['status']} ({validation['sampled_rows']} sampled rows)")
    print(f"Validation report: {DEFAULT_VALIDATION_REPORT}")


if __name__ == "__main__":
    main()
