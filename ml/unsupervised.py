"""City clustering and per-city AQI anomaly analysis.

Run from the repository root with ``python -m ml.unsupervised``. The analysis
is descriptive and intentionally does not feed labels back into forecasting.
"""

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
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
              "Benzene", "Toluene", "Xylene"]
BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
# Calendar dates are included only for temporal overlap checks, not causal claims.
DIWALI_DATES = pd.to_datetime([
    "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14"
])


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "data/processed/clean.csv")
    parser.add_argument("--output", type=Path, default=root / "reports/unsupervised")
    parser.add_argument("--contamination", type=float, default=0.01,
                        help="Expected anomalous fraction per city (Isolation Forest).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _seasonal_amplitude(frame: pd.DataFrame, column: str) -> pd.Series:
    monthly = frame.groupby(["City", frame["Date"].dt.month])[column].mean().unstack()
    # Seasonal amplitude is the range of monthly means, requiring at least 4
    # distinct observed months to avoid describing a partial year as seasonality.
    amplitude = monthly.max(axis=1) - monthly.min(axis=1)
    month_count = frame.groupby("City")["Date"].apply(lambda dates: dates.dt.month.nunique())
    return amplitude.where(month_count >= 4)


def build_city_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    profiles = pd.DataFrame(index=sorted(frame["City"].dropna().unique()))
    for pollutant in POLLUTANTS:
        profiles[f"{pollutant} mean"] = frame.groupby("City")[pollutant].mean()
        profiles[f"{pollutant} std"] = frame.groupby("City")[pollutant].std()
        profiles[f"{pollutant} seasonal amplitude"] = _seasonal_amplitude(frame, pollutant)
    bucket_share = pd.crosstab(frame["City"], frame["AQI_Bucket"], normalize="index")
    for bucket in BUCKETS:
        profiles[f"bucket share: {bucket}"] = bucket_share[bucket] if bucket in bucket_share else 0.0
    profiles.index.name = "City"
    return profiles.replace([np.inf, -np.inf], np.nan)


def choose_k(scaled: np.ndarray, seed: int) -> tuple[int, list[dict[str, float]]]:
    n_cities = len(scaled)
    candidates = list(range(2, min(8, n_cities - 1) + 1))
    diagnostics: list[dict[str, float]] = []
    for k in candidates:
        model = KMeans(n_clusters=k, random_state=seed, n_init=20)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels) if len(set(labels)) > 1 else float("nan")
        diagnostics.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(score)})
    # Knee: greatest perpendicular distance from the normalized inertia curve
    # to the straight line joining its endpoints (maximum-distance elbow rule).
    x = np.array([item["k"] for item in diagnostics], dtype=float)
    y = np.array([item["inertia"] for item in diagnostics], dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min()) if y.max() != y.min() else y * 0
    distances = np.abs(yn - (1 - xn)) / np.sqrt(2)
    elbow_k = int(x[np.argmax(distances)])
    # Report the silhouette optimum too; retain the elbow choice as the primary
    # k so the chosen model is determined by diminishing inertia returns.
    return elbow_k, diagnostics


def describe_clusters(profiles: pd.DataFrame, labels: np.ndarray) -> dict[str, str]:
    descriptions: dict[str, str] = {}
    work = profiles.copy()
    work["cluster"] = labels
    overall = profiles.mean(numeric_only=True)
    for cluster in sorted(np.unique(labels)):
        centroid = work.loc[work["cluster"] == cluster].drop(columns="cluster").mean()
        pollutant_means = pd.Series({p: centroid.get(f"{p} mean", np.nan) for p in POLLUTANTS}).dropna()
        overall_means = pd.Series({p: overall.get(f"{p} mean", np.nan) for p in POLLUTANTS}).reindex(pollutant_means.index)
        ratio = (pollutant_means / overall_means.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        elevated = ratio.sort_values(ascending=False).head(2)
        elevated_text = " and ".join(f"{p} levels" for p in elevated.index if elevated[p] > 1.05)
        if not elevated_text:
            elevated_text = f"relatively lower {pollutant_means.idxmax()} levels" if len(pollutant_means) else "mixed pollutant levels"
        bucket_shares = pd.Series({b: centroid.get(f"bucket share: {b}", 0) for b in BUCKETS})
        bucket = str(bucket_shares.idxmax())
        seasonal = pd.Series({p: centroid.get(f"{p} seasonal amplitude", np.nan) for p in POLLUTANTS}).dropna()
        season_text = f"stronger {seasonal.idxmax()} seasonality" if len(seasonal) else "limited seasonal coverage"
        count = int((labels == cluster).sum())
        descriptions[str(int(cluster))] = (
            f"{count} cities; above-average {elevated_text}; most days fall in the {bucket} bucket; "
            f"{season_text}."
        )
    return descriptions


def run_anomalies(frame: pd.DataFrame, output: Path, contamination: float, seed: int) -> dict[str, Any]:
    available = [column for column in POLLUTANTS if column in frame and frame[column].notna().any()]
    flagged_frames = []
    top_by_city: dict[str, list[dict[str, Any]]] = {}
    city_counts = frame.groupby("City").size().sort_values(ascending=False)
    plot_cities = city_counts.head(3).index.tolist()
    for city, city_frame in frame.groupby("City", sort=True):
        data = city_frame[available].replace([np.inf, -np.inf], np.nan)
        valid = data.notna().any(axis=1)
        if valid.sum() < 20:
            continue
        data = data.loc[:, data.notna().any(axis=0)]
        imputer = SimpleImputer(strategy="median")
        scaled = StandardScaler().fit_transform(imputer.fit_transform(data.loc[valid]))
        detector = IsolationForest(n_estimators=300, contamination=contamination,
                                   random_state=seed, n_jobs=1)
        predictions = detector.fit_predict(scaled)
        scores = detector.decision_function(scaled)
        part = city_frame.loc[valid, ["City", "Date", "AQI", "AQI_Bucket"]].copy()
        part["anomaly"] = predictions == -1
        part["anomaly_score"] = -scores  # larger means more anomalous
        flagged_frames.append(part)
        anomalies = part.loc[part["anomaly"]].sort_values("anomaly_score", ascending=False).head(10)
        records = []
        for row in anomalies.to_dict(orient="records"):
            date = pd.Timestamp(row["Date"])
            nearest = min((abs((date - event).days) for event in DIWALI_DATES), default=9999)
            row["Date"] = date.strftime("%Y-%m-%d")
            row["near_diwali_window"] = nearest <= 7
            row["diwali_distance_days"] = int(nearest) if nearest < 9999 else None
            records.append(row)
        top_by_city[str(city)] = records
    flagged = pd.concat(flagged_frames, ignore_index=True) if flagged_frames else pd.DataFrame(
        columns=["City", "Date", "AQI", "AQI_Bucket", "anomaly", "anomaly_score"])
    flagged.to_csv(output / "anomalies.csv", index=False)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(len(plot_cities), 1, figsize=(14, 4 * len(plot_cities)), squeeze=False)
    for ax, city in zip(axes[:, 0], plot_cities):
        city_rows = flagged.loc[flagged["City"] == city].sort_values("Date")
        ax.plot(city_rows["Date"], city_rows["AQI"], color="#377eb8", linewidth=0.9, label="AQI")
        anomalies = city_rows.loc[city_rows["anomaly"]]
        ax.scatter(anomalies["Date"], anomalies["AQI"], color="#e34a33", s=22, label="Isolation Forest anomaly", zorder=3)
        ax.set_title(f"{city}: AQI with anomalous days")
        ax.set_ylabel("AQI")
        ax.legend(loc="upper right")
    axes[-1, 0].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output / "anomalies_top_cities.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    diwali_hits = sum(bool(item["near_diwali_window"]) for records in top_by_city.values() for item in records)
    return {
        "method": "Per-city Isolation Forest on median-imputed, per-city standardized pollutant features",
        "contamination": contamination,
        "cities_analyzed": len(top_by_city),
        "flagged_days": int(flagged["anomaly"].sum()) if len(flagged) else 0,
        "plot_cities": plot_cities,
        "top_anomalies_by_city": top_by_city,
        "event_check_note": (
            f"Among the top 10 anomalies per city, {diwali_hits} fall within seven days of the listed Diwali dates. "
            "This is a temporal overlap check only; it does not establish that Diwali caused the anomaly. "
            "Anomalies outside that window may reflect weather, local emissions, measurement issues, or other events."
        ),
    }


def main() -> None:
    args = parse_args()
    if not 0 < args.contamination < 0.5:
        raise ValueError("--contamination must be between 0 and 0.5")
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input, parse_dates=["Date"])
    required = {"City", "Date", "AQI", "AQI_Bucket", *POLLUTANTS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    frame = frame.dropna(subset=["City", "Date"]).sort_values(["City", "Date"])
    for column in POLLUTANTS + ["AQI"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.drop_duplicates(["City", "Date"], keep="last")

    profiles = build_city_profiles(frame)
    profile_features = profiles.loc[:, profiles.notna().any(axis=0)]
    imputer = SimpleImputer(strategy="median")
    profile_values = imputer.fit_transform(profile_features)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(profile_values)
    chosen_k, diagnostics = choose_k(scaled, args.seed)
    kmeans = KMeans(n_clusters=chosen_k, random_state=args.seed, n_init=50)
    labels = kmeans.fit_predict(scaled)
    silhouette_best = max(diagnostics, key=lambda row: row["silhouette"])

    pca = PCA(n_components=2, random_state=args.seed)
    coordinates = pca.fit_transform(scaled)
    city_points = pd.DataFrame({"City": profiles.index, "PC1": coordinates[:, 0],
                                "PC2": coordinates[:, 1], "cluster": labels})
    descriptions = describe_clusters(profiles, labels)
    palette = sns.color_palette("husl", chosen_k)
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.scatterplot(data=city_points, x="PC1", y="PC2", hue="cluster", palette=palette,
                    s=120, ax=ax, legend="full")
    fig.canvas.draw()
    placed_boxes: list[tuple[float, float, float, float]] = []
    candidates = [(radius * np.cos(angle), radius * np.sin(angle))
                  for radius in (12, 20, 28, 36, 44)
                  for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    pixels_per_point = fig.dpi / 72
    for row in city_points.itertuples(index=False):
        px, py = ax.transData.transform((row.PC1, row.PC2))
        width, height = max(26, len(row.City) * 5.0), 12.0
        best = None
        best_cost = float("inf")
        for dx, dy in candidates:
            cx, cy = px + dx * pixels_per_point, py + dy * pixels_per_point
            box = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
            overlap = sum(max(0, min(box[2], other[2]) - max(box[0], other[0])) *
                          max(0, min(box[3], other[3]) - max(box[1], other[1]))
                          for other in placed_boxes)
            cost = overlap + (dx * dx + dy * dy) * 0.015
            if cost < best_cost:
                best, best_cost = (dx, dy, box), cost
                if overlap == 0 and cost < 15:
                    break
        dx, dy, box = best
        placed_boxes.append(box)
        ax.annotate(row.City, (row.PC1, row.PC2), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.4,
                                "shrinkA": 1, "shrinkB": 5})
    ax.set_title(f"Indian city pollution profiles: K-Means k={chosen_k}")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    fig.tight_layout()
    fig.savefig(args.output / "city_clusters_pca.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    assignments = {
        "generated_from": str(args.input.as_posix()),
        "method": "K-Means on median-imputed, standardized city pollutant, seasonality, and AQI bucket profiles",
        "k_selection": {"method": "maximum-distance elbow on inertia; silhouette also reported",
                        "selected_k": chosen_k, "silhouette_best_k": silhouette_best["k"],
                        "silhouette_best_score": silhouette_best["silhouette"],
                        "diagnostics": diagnostics},
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "clusters": descriptions,
        "cities": [{"city": row.City, "cluster": int(row.cluster)} for row in city_points.itertuples(index=False)],
    }
    (args.output / "city_clusters.json").write_text(json.dumps(assignments, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    profiles.assign(cluster=labels).to_csv(args.output / "city_profiles_and_clusters.csv")

    anomalies = run_anomalies(frame, args.output, args.contamination, args.seed)
    (args.output / "anomaly_summary.json").write_text(json.dumps(anomalies, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    summary = {"input_rows": int(len(frame)), "cities": int(frame["City"].nunique()),
               "date_range": [frame["Date"].min().strftime("%Y-%m-%d"), frame["Date"].max().strftime("%Y-%m-%d")],
               "cluster_assignments": assignments, "anomaly_analysis": anomalies}
    (args.output / "unsupervised_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    print(f"Input: {len(frame):,} rows across {frame['City'].nunique()} cities")
    print(f"K-Means: selected k={chosen_k} by elbow; silhouette prefers k={silhouette_best['k']} ({silhouette_best['silhouette']:.3f})")
    for cluster, description in descriptions.items():
        cities = city_points.loc[city_points["cluster"] == int(cluster), "City"].tolist()
        print(f"Cluster {cluster}: {description}\n  Cities: {', '.join(cities)}")
    print(f"Isolation Forest flagged {anomalies['flagged_days']:,} city-days; {anomalies['event_check_note']}")
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
