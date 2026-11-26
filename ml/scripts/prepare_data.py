"""Prepare city_day style Indian AQI observations and produce reproducible EDA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


EXPECTED_COLUMNS = [
    "City", "Date", "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO",
    "SO2", "O3", "Benzene", "Toluene", "Xylene", "AQI", "AQI_Bucket",
]
POLLUTANTS = [column for column in EXPECTED_COLUMNS if column not in {"City", "Date", "AQI", "AQI_Bucket"}]
BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
BUCKET_COLORS = ["#52a879", "#a9c85a", "#efc84a", "#ec9144", "#df5a4e", "#8c4058"]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data/raw/city_day.csv")
    parser.add_argument("--output", type=Path, default=root / "data/processed/clean.csv")
    parser.add_argument("--reports", type=Path, default=root / "reports/eda")
    parser.add_argument("--column-missing-threshold", type=float, default=0.80,
                        help="Drop pollutant columns with a missing fraction strictly above this value (0-1).")
    parser.add_argument("--city-min-records", type=int, default=30,
                        help="Drop cities with fewer original, unique dated records than this value.")
    parser.add_argument("--top-cities", type=int, default=10)
    return parser.parse_args()


def aqi_bucket(value: Any) -> str | None:
    if pd.isna(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number < 0 or number > 500:
        return None
    if number <= 50:
        return "Good"
    if number <= 100:
        return "Satisfactory"
    if number <= 200:
        return "Moderate"
    if number <= 300:
        return "Poor"
    if number <= 400:
        return "Very Poor"
    return "Severe"


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def compress_integer_ranges(values: list[int]) -> str:
    """Represent an exact sorted set of row numbers as compact inclusive ranges."""
    if not values:
        return "none"
    ordered = sorted(set(values))
    ranges: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def main() -> None:
    args = parse_args()
    if not 0 <= args.column_missing_threshold <= 1:
        raise SystemExit("--column-missing-threshold must be between 0 and 1")
    if args.city_min_records < 1 or args.top_cities < 1:
        raise SystemExit("--city-min-records and --top-cities must be positive")
    if not args.input.is_file():
        raise SystemExit(f"Input CSV not found: {args.input}\nPlace city_day.csv in /ml/data/raw/ or pass --input.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    summary_path = args.reports.parent / "data_summary.json"
    audit_path = args.reports.parent / "row_audit.csv"
    sns.set_theme(style="whitegrid", context="notebook")

    source = pd.read_csv(args.input)
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in source.columns]
    if missing_columns:
        raise SystemExit(f"Input is missing required city_day columns: {', '.join(missing_columns)}")
    source = source[EXPECTED_COLUMNS].copy()
    source.insert(0, "_source_row", range(2, len(source) + 2))
    source["City"] = source["City"].astype("string").str.strip()
    source["Date"] = pd.to_datetime(source["Date"], errors="coerce", dayfirst=False).dt.normalize()
    for column in POLLUTANTS + ["AQI"]:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    source["_original_bucket"] = source["AQI_Bucket"].astype("string").str.strip()
    source["_drop_reason"] = ""
    source.loc[source["City"].isna() | source["City"].eq(""), "_drop_reason"] = "missing or blank City"
    source.loc[source["Date"].isna() & source["_drop_reason"].eq(""), "_drop_reason"] = "unparseable Date"

    valid_mask = source["_drop_reason"].eq("")
    valid = source.loc[valid_mask].copy().sort_values(["City", "Date", "_source_row"], kind="stable")
    duplicate_mask = valid.duplicated(subset=["City", "Date"], keep="first")
    duplicate_rows = valid.loc[duplicate_mask, "_source_row"].tolist()
    source.loc[source["_source_row"].isin(duplicate_rows), "_drop_reason"] = "duplicate City/Date; kept first source row"
    observed = source.loc[source["_drop_reason"].eq("")].copy().sort_values(["City", "Date"], kind="stable")

    # Pre-clean missingness is reported against valid, unique observed records.
    missing_by_column = observed[EXPECTED_COLUMNS].isna().agg(["sum"]).T.rename(columns={"sum": "missing_count"})
    missing_by_column["total_rows"] = len(observed)
    missing_by_column["missing_percent"] = (missing_by_column["missing_count"] / max(len(observed), 1) * 100).round(2)
    missing_by_column.index.name = "column"
    missing_by_column.to_csv(args.reports / "missing_by_column.csv")
    city_missing = observed.groupby("City", sort=True)[POLLUTANTS + ["AQI", "AQI_Bucket"]].agg(
        lambda values: int(values.isna().sum())
    )
    city_missing.to_csv(args.reports / "missing_by_city.csv")
    city_missing_percent = observed.groupby("City", sort=True)[POLLUTANTS + ["AQI", "AQI_Bucket"]].agg(
        lambda values: values.isna().mean() * 100
    )
    plt.figure(figsize=(max(12, len(city_missing_percent.columns) * 0.75), max(5, len(city_missing_percent) * 0.34)))
    sns.heatmap(city_missing_percent, cmap="Blues", vmin=0, vmax=100, linewidths=0.15,
                cbar_kws={"label": "Missing values (%)"})
    plt.title("Missingness by city and measurement")
    plt.xlabel("Column")
    plt.ylabel("City")
    save_plot(args.reports / "missingness_heatmap.png")

    # Calendar gaps are counted before expansion, per city.
    calendar_gaps: dict[str, dict[str, Any]] = {}
    for city, group in observed.groupby("City", sort=True):
        dates = pd.DatetimeIndex(group["Date"].dropna().unique()).sort_values()
        full_dates = pd.date_range(dates.min(), dates.max(), freq="D")
        absent = full_dates.difference(dates)
        calendar_gaps[str(city)] = {"missing_calendar_days": len(absent), "missing_dates": [d.strftime("%Y-%m-%d") for d in absent]}

    # Drop columns by original missingness; identifiers and targets are retained.
    column_missing_fraction = observed[POLLUTANTS].isna().mean() if len(observed) else pd.Series(dtype=float)
    dropped_columns = {
        str(column): float(fraction)
        for column, fraction in column_missing_fraction.items()
        if fraction > args.column_missing_threshold
    }
    kept_pollutants = [column for column in POLLUTANTS if column not in dropped_columns]
    keep_columns = ["City", "Date", *kept_pollutants, "AQI", "AQI_Bucket", "_source_row", "_original_bucket"]
    observed = observed[keep_columns].copy()

    original_city_counts = observed.groupby("City", sort=True).size().to_dict()
    dropped_cities = {
        str(city): {"records": int(count), "reason": f"fewer than city-min-records={args.city_min_records}"}
        for city, count in original_city_counts.items() if count < args.city_min_records
    }
    retained_cities = [city for city, count in original_city_counts.items() if count >= args.city_min_records]
    source.loc[source["City"].isin(dropped_cities), "_drop_reason"] = source.loc[
        source["City"].isin(dropped_cities), "_drop_reason"
    ].where(source["_drop_reason"].ne(""), "city below minimum unique record threshold")
    observed = observed[observed["City"].isin(retained_cities)].copy()

    # Reindex each retained city to daily frequency. Ffill(limit=3) only carries
    # values forward from earlier dates in the same city, never backward.
    expanded_parts: list[pd.DataFrame] = []
    inserted_rows: list[dict[str, Any]] = []
    filled_value_counts = {column: 0 for column in kept_pollutants + ["AQI"]}
    for city, group in observed.groupby("City", sort=True):
        group = group.sort_values("Date").set_index("Date")
        all_dates = pd.date_range(group.index.min(), group.index.max(), freq="D")
        expanded = group.reindex(all_dates)
        synthetic = expanded["_source_row"].isna()
        for date in expanded.index[synthetic]:
            inserted_rows.append({"City": city, "Date": date, "_source_row": pd.NA,
                                  "_original_bucket": pd.NA, "_is_synthetic": True})
        expanded["City"] = city
        expanded["_is_synthetic"] = synthetic
        fill_columns = kept_pollutants + ["AQI"]
        missing_before_fill = expanded[fill_columns].isna()
        expanded[fill_columns] = expanded[fill_columns].ffill(limit=3)
        for column in fill_columns:
            filled_value_counts[column] += int((missing_before_fill[column] & expanded[column].notna()).sum())
        expanded_parts.append(expanded.reset_index(names="Date"))
    cleaned = pd.concat(expanded_parts, ignore_index=True) if expanded_parts else pd.DataFrame(
        columns=["City", "Date", *kept_pollutants, "AQI", "_original_bucket", "_source_row", "_is_synthetic"]
    )

    # Compare original dataset labels to official categories before replacing labels.
    cleaned["_recomputed_bucket"] = cleaned["AQI"].map(aqi_bucket)
    comparable = cleaned["_original_bucket"].notna() & cleaned["_recomputed_bucket"].notna() & ~cleaned["_is_synthetic"]
    normalized_original = cleaned["_original_bucket"].str.casefold().str.strip()
    normalized_computed = cleaned["_recomputed_bucket"].str.casefold().str.strip()
    mismatches = cleaned.loc[comparable & normalized_original.ne(normalized_computed),
                             ["City", "Date", "_source_row", "AQI", "_original_bucket", "_recomputed_bucket"]].copy()
    mismatches.rename(columns={"_source_row": "source_row", "_original_bucket": "dataset_bucket",
                               "_recomputed_bucket": "official_bucket"}).to_csv(args.reports / "bucket_mismatches.csv", index=False)
    cleaned["AQI_Bucket"] = cleaned["_recomputed_bucket"]
    cleaned = cleaned.drop(columns=["_recomputed_bucket", "_original_bucket", "_is_synthetic", "_source_row"])
    cleaned = cleaned[["City", "Date", *kept_pollutants, "AQI", "AQI_Bucket"]]

    # Audit retains one row per source CSV row and its precise kept/dropped reason.
    kept_source_ids = set(pd.to_numeric(pd.concat(expanded_parts, ignore_index=True)["_source_row"], errors="coerce").dropna().astype(int)) if expanded_parts else set()
    audit = source[["_source_row", "City", "Date", "_drop_reason"]].copy()
    audit["status"] = audit.apply(lambda row: "kept" if int(row["_source_row"]) in kept_source_ids else "dropped", axis=1)
    audit["reason"] = audit.apply(
        lambda row: "retained as observed city/date record" if row["status"] == "kept" else row["_drop_reason"], axis=1
    )
    audit.rename(columns={"_source_row": "source_row"}).to_csv(audit_path, index=False)

    # Plots use cleaned output and real input values only.
    plt.figure(figsize=(9, 5))
    sns.histplot(cleaned["AQI"].dropna(), bins=35, color="#328bb8")
    plt.title("AQI distribution")
    plt.xlabel("AQI")
    plt.ylabel("Observations")
    save_plot(args.reports / "aqi_distribution.png")

    top_city_names = cleaned["City"].value_counts().head(args.top_cities).index.tolist()
    plt.figure(figsize=(13, 6))
    for city in top_city_names:
        subset = cleaned.loc[cleaned["City"].eq(city)].dropna(subset=["AQI"])
        if not subset.empty:
            plt.plot(subset["Date"], subset["AQI"], linewidth=1, alpha=.8, label=city)
    plt.title(f"Daily AQI over time · top {len(top_city_names)} cities")
    plt.xlabel("Date")
    plt.ylabel("AQI")
    if top_city_names:
        plt.legend(ncol=2, fontsize=8)
    save_plot(args.reports / "aqi_over_time_top_cities.png")

    monthly = cleaned.dropna(subset=["AQI"]).copy()
    monthly["Month"] = monthly["Date"].dt.month
    plt.figure(figsize=(11, 5))
    sns.boxplot(data=monthly, x="Month", y="AQI", color="#8fc6dd", showfliers=False)
    plt.title("AQI monthly seasonality")
    plt.xlabel("Month")
    plt.ylabel("AQI")
    save_plot(args.reports / "monthly_aqi_seasonality.png")

    numeric = [column for column in kept_pollutants + ["AQI"] if column in cleaned and cleaned[column].notna().any()]
    plt.figure(figsize=(max(8, len(numeric) * .75), max(6, len(numeric) * .62)))
    sns.heatmap(cleaned[numeric].corr(), cmap="RdBu_r", center=0, annot=len(numeric) <= 10,
                fmt=".2f", square=True, linewidths=.3)
    plt.title("Pollutant and AQI correlation")
    save_plot(args.reports / "correlation_heatmap.png")

    bucket_counts = cleaned["AQI_Bucket"].value_counts().reindex(BUCKETS, fill_value=0)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=bucket_counts.index, y=bucket_counts.values, hue=bucket_counts.index,
                palette=BUCKET_COLORS, legend=False)
    plt.title("AQI category balance (official ranges)")
    plt.xlabel("AQI category")
    plt.ylabel("Observations")
    plt.xticks(rotation=20, ha="right")
    save_plot(args.reports / "aqi_bucket_balance.png")

    counts = cleaned.groupby("City").size().sort_values(ascending=False)
    plt.figure(figsize=(10, max(5, len(counts) * .28)))
    sns.barplot(x=counts.values, y=counts.index, color="#428fb5")
    plt.title("Records per retained city")
    plt.xlabel("Daily records, including inserted calendar dates")
    plt.ylabel("City")
    save_plot(args.reports / "records_per_city.png")

    output_format = "csv"
    cleaned.to_csv(args.output, index=False, date_format="%Y-%m-%d")
    kept_ids = sorted(kept_source_ids)
    dropped = audit[audit["status"].eq("dropped")]
    summary = {
        "input_file": str(args.input), "output_file": str(args.output), "output_format": output_format,
        "input_rows": int(len(source)), "unique_valid_rows_before_city_filter": int(len(observed) + sum(d["records"] for d in dropped_cities.values())),
        "cleaned_rows_including_inserted_calendar_days": int(len(cleaned)),
        "thresholds": {"column_missing_fraction_strictly_above": args.column_missing_threshold,
                       "city_min_unique_records": args.city_min_records, "forward_fill_max_consecutive_days": 3},
        "dropped_columns": dropped_columns,
        "cities_kept": [{"city": str(city), "input_rows": int(counts_input),
                         "cleaned_rows": int((cleaned["City"] == city).sum())}
                        for city, counts_input in sorted(original_city_counts.items()) if city in retained_cities],
        "cities_dropped": dropped_cities,
        "calendar_gaps_by_city": calendar_gaps,
        "source_rows_kept": kept_ids,
        "source_rows_dropped": [{"source_row": int(row.source_row), "city": None if pd.isna(row.City) else str(row.City),
                                 "date": None if pd.isna(row.Date) else row.Date.strftime("%Y-%m-%d"),
                                 "reason": row.reason} for row in dropped.itertuples(index=False)],
        "rows_inserted_for_missing_calendar_days": len(inserted_rows),
        "values_forward_filled_by_column": filled_value_counts,
        "bucket_comparison": {"compared_rows": int(comparable.sum()), "mismatch_rows": int(len(mismatches)),
                              "official_ranges": {"Good": "0-50", "Satisfactory": "51-100", "Moderate": "101-200",
                                                  "Poor": "201-300", "Very Poor": "301-400", "Severe": "401-500"}},
        "missing_values_by_column": {str(k): int(v) for k, v in missing_by_column["missing_count"].items()},
        "missingness_reports": {"by_column_csv": "reports/eda/missing_by_column.csv",
                                "by_city_csv": "reports/eda/missing_by_city.csv",
                                "heatmap": "reports/eda/missingness_heatmap.png"},
        "row_audit_file": str(audit_path),
        "plots": sorted(path.name for path in args.reports.glob("*.png")),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== AQORA data preparation summary ===")
    print(f"Input rows: {len(source)} | Cleaned rows: {len(cleaned)} | Inserted dates: {len(inserted_rows)}")
    print(f"Output: {args.output}\nSummary: {summary_path}\nRow audit: {audit_path}")
    print(f"Dropped columns (missing fraction > {args.column_missing_threshold:.0%}): {json.dumps(dropped_columns, ensure_ascii=False)}")
    print("Missing values by column before filling:")
    print(missing_by_column.to_string())
    print("Missing values by city before filling:")
    print(city_missing.to_string())
    print(f"Values forward-filled by column (past-only, city-local, max 3 days): {json.dumps(filled_value_counts, ensure_ascii=False)}")
    print("Cities kept (unique input rows -> cleaned rows):")
    for item in summary["cities_kept"]:
        print(f"  KEEP {item['city']}: {item['input_rows']} -> {item['cleaned_rows']} rows")
    print("Cities dropped:")
    for city, details in dropped_cities.items():
        print(f"  DROP {city}: {details['records']} rows; {details['reason']}")
    print("Source rows dropped (CSV line numbers; details in row_audit.csv):")
    for row in summary["source_rows_dropped"]:
        print(f"  DROP line {row['source_row']}: {row['city']} {row['date']} — {row['reason']}")
    print(f"Source rows kept (CSV line numbers, exact ranges): {compress_integer_ranges(kept_ids)}")
    print(f"AQI bucket labels compared: {comparable.sum()} | mismatches: {len(mismatches)}")
    print("Plots:")
    for plot in summary["plots"]:
        print(f"  {args.reports / plot}")


if __name__ == "__main__":
    main()
