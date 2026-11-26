"""Generate project documentation from saved AQORA run artifacts only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "ml" / "reports"
MODELS = ROOT / "ml" / "models"


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required saved report is missing: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def markdown_cell(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(headers: Iterable[Any], rows: Iterable[Iterable[Any]]) -> str:
    header = [markdown_cell(value) for value in headers]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(markdown_cell(value) for value in row) + " |")
    return "\n".join(lines)


def format_metric(value: Any) -> str:
    # str(float) keeps the exact JSON value's shortest round-tripping form.
    return "—" if value is None else str(value)


def metric_rows(report: dict[str, Any], task: str, metric_names: list[str]) -> list[list[Any]]:
    block = "regression" if task == "regression" else "classification"
    baselines = report.get("baselines", {})
    validation_block = baselines.get("validation", {})
    test_block = baselines.get("test", {})
    validation_baselines = validation_block.get(block, validation_block)
    test_baselines = test_block.get(block, test_block)
    rows: list[list[Any]] = []
    for name, metrics in validation_baselines.items():
        test_metrics = test_baselines.get(name, {})
        rows.append([f"{name} (baseline)", *[format_metric(metrics.get(key)) for key in metric_names],
                     *[format_metric(test_metrics.get(key)) for key in metric_names]])
    for name, model in report.get("models", {}).items():
        validation = model.get("validation_metrics", {})
        test = model.get("test_metrics", {})
        rows.append([name, *[format_metric(validation.get(key)) for key in metric_names],
                     *[format_metric(test.get(key)) for key in metric_names]])
    return rows


def metric_block(metrics: dict[str, Any], keys: list[str]) -> str:
    return ", ".join(f"{key}={format_metric(metrics.get(key))}" for key in keys)


def image(path: str, alt: str) -> str:
    target = REPORTS / path
    if not target.is_file():
        return f"> Saved figure unavailable: `{path}`."
    return f"![{alt}]({path})"


def build_confusion_table(metrics: dict[str, Any]) -> str:
    labels = metrics.get("confusion_matrix_labels", [])
    matrix = metrics.get("confusion_matrix", [])
    if not labels or not matrix:
        return "Saved report has no confusion matrix."
    return markdown_table(["Actual \\ Predicted", *labels], [[label, *row] for label, row in zip(labels, matrix)])


def per_class_table(metrics: dict[str, Any]) -> str:
    rows = [[name, value.get("precision"), value.get("recall"), value.get("f1"), value.get("support")]
            for name, value in metrics.get("per_class", {}).items()]
    return markdown_table(["Bucket", "Precision", "Recall", "F1", "Support"], rows)


def auc_table(report: dict[str, Any]) -> str:
    rows = [[name, value.get("roc_auc"), value.get("average_precision"), value.get("support")]
            for name, value in report.get("one_vs_rest_test_auc", {}).items()]
    return markdown_table(["Bucket", "Test ROC AUC", "Test average precision", "Support"], rows)


def comparison_section(report: dict[str, Any], task: str, metrics: list[str]) -> str:
    val_headers = [f"Validation {metric}" for metric in metrics]
    test_headers = [f"Test {metric}" for metric in metrics]
    return markdown_table(["Model", *val_headers, *test_headers], metric_rows(report, task, metrics))


def regression_baseline_table(baselines: dict[str, Any]) -> str:
    headers = ["Split", "Baseline", "n", "MAE", "RMSE", "R2", "MAPE_percent"]
    rows = []
    for split in ("validation", "test", "test Jan-Feb 2020", "test Apr-May 2020"):
        for name, metrics in baselines.get("baseline_results", {}).get(split, {}).get("regression", {}).items():
            rows.append([split, name, *[format_metric(metrics.get(key)) for key in ("n", "MAE", "RMSE", "R2", "MAPE_percent")]])
    return markdown_table(headers, rows)


def classification_baseline_table(baselines: dict[str, Any]) -> str:
    headers = ["Split", "Baseline", "n", "Accuracy", "Macro-F1", "Weighted-F1", "Within one bucket", "Quadratic weighted kappa"]
    rows = []
    for split in ("validation", "test"):
        for name, metrics in baselines.get("baseline_results", {}).get(split, {}).get("classification", {}).items():
            rows.append([split, name, *[format_metric(metrics.get(key)) for key in (
                "n", "accuracy", "macro_F1", "weighted_F1", "accuracy_within_one_bucket", "quadratic_weighted_kappa")]])
    return markdown_table(headers, rows)


def error_analysis(experiments: dict[str, Any]) -> str:
    analysis = experiments.get("validation_error_analysis", {})
    city_rows = sorted(analysis.get("city_errors", []), key=lambda item: item.get("MAE", 0), reverse=True)[:5]
    season_rows = sorted(analysis.get("season_errors", []), key=lambda item: item.get("MAE", 0), reverse=True)
    parts = [
        "City and season breakdowns below are the saved **validation** analysis, not test-set recalculations.",
        markdown_table(["City", "Rows", "MAE", "Bias"], [[item.get("City"), item.get("rows"), format_metric(item.get("MAE")), format_metric(item.get("bias"))] for item in city_rows]),
        markdown_table(["Season", "Rows", "MAE", "Bias"], [[item.get("season"), item.get("rows"), format_metric(item.get("MAE")), format_metric(item.get("bias"))] for item in season_rows]),
    ]
    spike_metric = "not recorded"
    if "sudden_spike_MAE" in analysis:
        spike_metric = (f"The saved spike definition is `{analysis.get('sudden_spike_definition')}`. "
                        f"The report records {analysis.get('sudden_spike_rows')} spike rows with MAE "
                        f"{format_metric(analysis.get('sudden_spike_MAE'))}, versus {analysis.get('other_rows')} other rows "
                        f"with MAE {format_metric(analysis.get('other_MAE'))}.")
    parts.append(spike_metric)
    implications = analysis.get("implications", [])
    if implications:
        parts.append("Saved interpretation: " + " ".join(implications))
    return "\n\n".join(parts)


def build_report() -> str:
    data = read_json(REPORTS / "data_summary.json")
    feature = read_json(REPORTS / "feature_validation.json")
    baselines = read_json(REPORTS / "baselines.json")
    regression = read_json(REPORTS / "regression" / "regression_report.json")
    classification = read_json(REPORTS / "classification" / "classification_report.json")
    unsupervised = read_json(REPORTS / "unsupervised" / "unsupervised_summary.json")
    experiments = read_json(REPORTS / "experiments" / "experiments.json")
    metadata = read_json(MODELS / "final_models_metadata.json")

    split = baselines.get("protocol", {}).get("split_summary", {})
    date_range = unsupervised.get("date_range", [])
    kept_cities = data.get("cities_kept", [])
    dropped_cities = data.get("cities_dropped", {})
    dropped_columns = data.get("dropped_columns", [])
    bucket = data.get("bucket_comparison", {})
    regression_winner = regression.get("winner", "not recorded")
    classification_winner = classification.get("winner", "not recorded")
    reg_metrics = regression.get("models", {}).get(regression_winner, {})
    class_val = classification.get("winner_validation_metrics", {})
    class_test = classification.get("winner_test_metrics", {})
    protocol = baselines.get("protocol", {})
    experiment_selection = experiments.get("final_selection", {})
    weather = experiments.get("weather", {})
    optuna = experiments.get("optuna", {})
    cluster = unsupervised.get("cluster_assignments", {})
    anomaly = unsupervised.get("anomaly_analysis", {})
    city_names = ", ".join(city.get("city", "") for city in kept_cities)
    unavailable = sorted(set(regression.get("protocol", {}).get("unavailable_models", []) + classification.get("protocol", {}).get("unavailable_models", [])))
    class_metrics = class_test
    reg_protocol = regression.get("protocol", {})
    class_protocol = classification.get("protocol", {})

    sections = [
        "# AQORA Model and Data Report",
        "> Generated from the saved AQORA reports and model metadata by `python -m ml.generate_report`. No model was retrained and no metrics or plots were fabricated.",
        "## Problem statement",
        "AQORA forecasts next-day AQI as a regression value and predicts the next-day AQI bucket for Indian cities. It also provides general, rule-based daily health guidance. This report documents the dataset preparation, chronological evaluation, saved model comparisons, and unsupervised city analysis.",
        "## Dataset description",
        f"The saved data summary identifies `{Path(data.get('input_file', 'city_day.csv')).name}` as input and `{Path(data.get('output_file', 'clean.csv')).name}` as the cleaned output. The unsupervised report records the data period as **{date_range[0] if date_range else 'not recorded'} to {date_range[-1] if date_range else 'not recorded'}**, **{data.get('input_rows', 'not recorded')}** raw rows, and **{len(kept_cities)}** retained cities. Retained cities: {city_names or 'not recorded'}.",
        "The input follows the Indian city-day AQI format and includes date, city, AQI/AQI bucket, and pollutant readings. The model feature set uses AQI plus PM2.5, PM10, NO2, SO2, CO, and O3 histories.",
        "## Cleaning steps",
        f"- The saved run reports {data.get('input_rows', 'not recorded')} input rows, {data.get('unique_valid_rows_before_city_filter', 'not recorded')} unique valid rows before city filtering, {data.get('cleaned_rows_including_inserted_calendar_days', 'not recorded')} cleaned rows, and {data.get('rows_inserted_for_missing_calendar_days', 'not recorded')} inserted calendar-day rows.",
        f"- Configured thresholds were column missing fraction strictly above {data.get('thresholds', {}).get('column_missing_fraction_strictly_above', 'not recorded')} and minimum {data.get('thresholds', {}).get('city_min_unique_records', 'not recorded')} unique observations per city; forward fill was limited to {data.get('thresholds', {}).get('forward_fill_max_consecutive_days', 'not recorded')} consecutive days.",
        f"- The run retained {len(kept_cities)} cities and dropped {len(dropped_cities)}. Dropped columns: {', '.join(dropped_columns) if dropped_columns else 'none'}; dropped cities: {', '.join(dropped_cities) if dropped_cities else 'none'}.",
        f"- Short gaps were forward-filled within each city from prior values; longer gaps remained missing. The data report records {bucket.get('mismatch_rows', 'not recorded')} AQI bucket mismatches across {bucket.get('compared_rows', 'not recorded')} compared rows before recomputing labels from the configured official ranges.",
        image("eda/missingness_heatmap.png", "Saved missingness heatmap by city"),
        image("eda/aqi_distribution.png", "Saved AQI distribution"),
        "## Feature engineering and leakage checks",
        f"Features include lags, shifted rolling summaries, AQI/pollutant differences and percentage changes, calendar cycles and seasonal flags, city representation, and the PM2.5/PM10 ratio. The feature validation report status is **{feature.get('status', 'not recorded')}**: {feature.get('feature_count', 'not recorded')} features, {feature.get('sampled_rows', 'not recorded')} sampled rows, {feature.get('single_row_matches', 'not recorded')} batch/single-row matches, and {feature.get('future_perturbation_checks', 'not recorded')} future-perturbation checks. `features_after_day_t_used` is `{feature.get('features_after_day_t_used', 'not recorded')}`.",
        "All rolling features are formed after shifting the series so the row for day *t* only uses information available through *t*. The online/batch comparison and future perturbation checks are the saved tests used to detect a mismatch or look-ahead leakage.",
        "## Split strategy and leakage prevention",
        f"Rows are grouped across cities by target date (`target_date = feature Date + 1 day`) and are not shuffled. {protocol.get('split_unit', 'The saved split unit is not recorded.')}. The 2020 test data includes the COVID-19 lockdown period; its saved date range is limited to the observations available in the prepared dataset.",
        markdown_table(["Split", "Target date start", "Target date end", "Rows"], [[name, item.get("target_date_start"), item.get("target_date_end"), item.get("row_count")] for name, item in split.items() if isinstance(item, dict) and "row_count" in item]),
        f"Baseline tuning/evaluation protocol records training-only expanding `TimeSeriesSplit` with {baselines.get('protocol', {}).get('training_only_time_series_cv', {}).get('n_splits', 'not recorded')} folds. Model search uses {reg_protocol.get('cv_splits', 'not recorded')} folds for regression and {class_protocol.get('cv_splits', 'not recorded')} for classification, on training dates only. Validation selects models; test is held out for final comparison and is not used to choose winners.",
        "## Baselines",
        "Regression baselines are persistence, a 7-day rolling mean, and the global training mean. Classification baselines are the majority class and persistence. These provide simple reference points for interpreting trained model scores.",
        "### Regression baselines",
        regression_baseline_table(baselines),
        image("baselines_table.png", "Saved baseline comparison table"),
        "### Classification baselines",
        classification_baseline_table(baselines),
        "## Models, tuning, and selection",
        f"Regression candidates are read from the saved regression report. Search used {reg_protocol.get('search', 'search method not recorded')} with {reg_protocol.get('n_iter', 'not recorded')} randomized configurations and {reg_protocol.get('cv_splits', 'not recorded')} time-series folds; selection criterion: {reg_protocol.get('search_metric', 'not recorded')}. The saved validation winner is **{regression_winner}**.",
        f"Classification candidates are read from the saved classification report. Search used {class_protocol.get('search', 'search method not recorded')} with {class_protocol.get('n_iter', 'not recorded')} randomized configurations and {class_protocol.get('cv_splits', 'not recorded')} time-series folds. {class_protocol.get('imbalance', '')} The saved validation winner is **{classification_winner}**.",
        f"Test-use notes from the saved reports: regression — {reg_protocol.get('test_access', 'not recorded')}; classification — {class_protocol.get('test_access', 'not recorded')}.",
        f"Unavailable model variants recorded by the reports: {', '.join(unavailable) if unavailable else 'none'}.",
        f"Optuna experiment status: {optuna.get('status', 'not recorded')} — {optuna.get('reason', 'no reason recorded')}",
        f"The later validation experiment selection records regression: **{experiment_selection.get('regression', 'not recorded')}**; classification: **{experiment_selection.get('classification', 'not recorded')}**. These experiment selections are reported separately from the Block 5/6 comparison winners shown in Model Insights.",
        "## Regression results",
        f"Saved validation winner: **{regression_winner}**. Validation: {metric_block(reg_metrics.get('validation_metrics', {}), ['n', 'MAE', 'RMSE', 'R2', 'MAPE_percent'])}. Test: {metric_block(reg_metrics.get('test_metrics', {}), ['n', 'MAE', 'RMSE', 'R2', 'MAPE_percent'])}.",
        f"Validation persistence comparison: {regression.get('validation_diagnostic', 'No saved diagnostic.')}",
        comparison_section(regression, "regression", ["MAE", "RMSE", "R2", "MAPE_percent"]),
        image("regression/model_comparison.png", "Saved regression model comparison chart"),
        image("regression/predicted_vs_actual_test.png", "Saved test predicted versus actual AQI chart"),
        image("regression/test_residual_diagnostics.png", "Saved test residual diagnostics"),
        image("regression/permutation_importance_validation.png", "Saved validation permutation importance"),
        image("regression/feature_importance_xgboost_regressor.png", "Saved XGBoost feature importance"),
        image("regression/learning_curve.png", "Saved regression learning curve"),
        "## Classification results",
        f"Saved validation winner: **{classification_winner}**. Validation: {metric_block(class_val, ['n', 'accuracy', 'macro_F1', 'weighted_F1', 'accuracy_within_one_bucket', 'quadratic_weighted_kappa'])}. Test: {metric_block(class_test, ['n', 'accuracy', 'macro_F1', 'weighted_F1', 'accuracy_within_one_bucket', 'quadratic_weighted_kappa'])}.",
        comparison_section(classification, "classification", ["accuracy", "macro_F1", "weighted_F1", "accuracy_within_one_bucket", "quadratic_weighted_kappa"]),
        "### Per-class test metrics",
        per_class_table(class_metrics),
        "### One-vs-rest test AUC",
        auc_table(classification),
        "### Best classifier test confusion matrix (counts)",
        "Rows are actual buckets and columns are predicted buckets; counts are taken directly from `classification_report.json`.",
        build_confusion_table(class_metrics),
        "### Saved classification figures",
        image("classification/model_comparison.png", "Saved classifier comparison chart"),
        image("classification/confusion_best_model.png", "Saved best model confusion matrix"),
        image("classification/confusion_persistence_baseline.png", "Saved persistence baseline confusion matrix"),
        image("classification/roc_one_vs_rest_test.png", "Saved one-vs-rest ROC curves"),
        image("classification/precision_recall_one_vs_rest_test.png", "Saved precision-recall curves"),
        image("classification/tree_feature_importance.png", "Saved best tree feature importance"),
        image("classification/shap_summary_best_tree.png", "Saved SHAP summary for best tree model"),
        image("classification/learning_curve.png", "Saved classification learning curve"),
        "## Error analysis",
        error_analysis(experiments),
        "## Unsupervised city analysis",
        f"The saved unsupervised report covers {unsupervised.get('cities', 'not recorded')} cities over {date_range[0] if date_range else 'not recorded'} to {date_range[-1] if date_range else 'not recorded'}. The clustering run selected k={cluster.get('k_selection', {}).get('selected_k', 'not recorded')} by {cluster.get('k_selection', {}).get('method', 'saved selection method not recorded')}; silhouette’s best k was {cluster.get('k_selection', {}).get('silhouette_best_k', 'not recorded')} with score {format_metric(cluster.get('k_selection', {}).get('silhouette_best_score'))}. Isolation Forest flagged {anomaly.get('flagged_days', 'not recorded')} days across {anomaly.get('cities_analyzed', 'not recorded')} cities. The saved event-check note: {anomaly.get('event_check_note', 'not recorded')}.",
        image("unsupervised/city_clusters_pca.png", "Saved city cluster PCA plot"),
        image("unsupervised/anomalies_top_cities.png", "Saved anomaly plots for selected cities"),
        "## Limitations",
        f"- **Coverage:** the prepared data spans {date_range[0] if date_range else 'not recorded'} to {date_range[-1] if date_range else 'not recorded'} and contains {len(kept_cities)} kept cities. City-specific record counts vary in `data_summary.json`; dropped cities: {', '.join(dropped_cities) if dropped_cities else 'none'}.",
        f"- **Temporal shift:** {baselines.get('protocol', {}).get('note', 'COVID-related test-set note not recorded.')}",
        f"- **Weather:** {weather.get('reason', 'Weather feature status is not recorded.')}",
        f"- **Optional learners/search:** {', '.join(unavailable) if unavailable else 'No unavailable learners recorded.'} {optuna.get('reason', '')}",
        "- **Scope:** these are historical, dataset-based forecasts. They do not guarantee current neighborhood exposure; the optional live data source is not implemented until a provider is selected.",
        "## Saved model artifacts",
        f"Metadata records {len(metadata.get('regression', {}).get('feature_columns', []))} regression feature columns and {len(metadata.get('classification', {}).get('feature_columns', []))} classification feature columns. The saved interval metadata is {json.dumps(metadata.get('prediction_interval', {}), ensure_ascii=False, sort_keys=True)}.",
        "## Future work",
        "- Add a weather file with the documented columns and rerun the validation-only weather experiment before retaining those features.",
        "- Extend the reference dataset beyond its saved end date and rerun the chronological evaluation to measure post-lockdown performance.",
        "- Revisit high-error city and sudden-spike cases using additional local or meteorological inputs, then select changes on validation data before a one-time test evaluation.",
        "- Install optional learners/search packages where available and rerun the same saved-report workflow; preserve the current baseline and split rules.",
        "## Artifact provenance",
        "All result tables and narrative values above are loaded from `data_summary.json`, `feature_validation.json`, `baselines.json`, `regression/regression_report.json`, `classification/classification_report.json`, `unsupervised/unsupervised_summary.json`, `experiments/experiments.json`, and `ml/models/final_models_metadata.json`. Linked figures are the corresponding saved PNGs in this report directory.",
        "",
    ]
    return "\n\n".join(sections)


def build_viva_qa() -> str:
    baselines = read_json(REPORTS / "baselines.json")
    regression = read_json(REPORTS / "regression" / "regression_report.json")
    classification = read_json(REPORTS / "classification" / "classification_report.json")
    feature = read_json(REPORTS / "feature_validation.json")
    data = read_json(REPORTS / "data_summary.json")
    experiments = read_json(REPORTS / "experiments" / "experiments.json")
    unsupervised = read_json(REPORTS / "unsupervised" / "unsupervised_summary.json")
    split = baselines["protocol"]["split_summary"]
    reg_winner = regression["winner"]
    reg_metrics = regression["models"][reg_winner]
    class_winner = classification["winner"]
    class_test = classification["winner_test_metrics"]
    persistence = regression["baselines"]["validation"]["persistence"]
    analysis = experiments.get("validation_error_analysis", {})
    range_values = unsupervised.get("date_range", ["not recorded", "not recorded"])
    short_fill = data.get("thresholds", {}).get("forward_fill_max_consecutive_days", "not recorded")
    cluster = unsupervised.get("cluster_assignments", {}).get("k_selection", {})
    experiment = experiments.get("experiments", [])
    class_ensemble = next((item for item in experiment if item.get("task") == "classification" and item.get("name", "").startswith("simple average")), {})
    answers = [
        ("Why use a time-based split instead of a random split?", f"Air-quality data is ordered over time. A random split could train on later dates and evaluate on earlier ones, overstating future performance. This run assigns rows by target date with no shuffling: train {split['train']['target_date_start']}–{split['train']['target_date_end']}, validation {split['validation']['target_date_start']}–{split['validation']['target_date_end']}, and test {split['test']['target_date_start']}–{split['test']['target_date_end']}.", "baselines.json"),
        ("Why include persistence as a baseline?", f"Persistence asks whether a complex model improves on simply carrying today’s AQI forward. Regression validation persistence RMSE was {format_metric(persistence.get('RMSE'))}; the saved {reg_winner} validation RMSE was {format_metric(reg_metrics['validation_metrics'].get('RMSE'))}. This makes the model’s improvement measurable against a simple operational reference.", "regression_report.json"),
        ("Why report macro-F1 for classification?", f"The six AQI buckets have different supports, so accuracy or weighted-F1 can be dominated by common buckets. Macro-F1 gives each class equal weight. The saved classifier validation macro-F1 is {format_metric(classification['winner_validation_metrics'].get('macro_F1'))} and test macro-F1 is {format_metric(class_test.get('macro_F1'))}.", "classification_report.json"),
        ("What is data leakage, and how did you check for it?", f"Leakage is using information unavailable at forecast time, such as future AQI in a rolling feature. Features are calculated from history through day t, and the saved validation report shows {feature.get('future_perturbation_checks')} future-perturbation checks, {feature.get('single_row_matches')} single-row parity checks, and `features_after_day_t_used={feature.get('features_after_day_t_used')}`.", "feature_validation.json"),
        ("Why was XGBoost selected for regression?", f"The saved comparison chooses the lowest validation RMSE. {reg_winner} scored {format_metric(reg_metrics['validation_metrics'].get('RMSE'))} on validation, compared with persistence at {format_metric(persistence.get('RMSE'))}. Selection is based on validation, not the test score.", "regression_report.json"),
        ("What does the classifier confusion matrix show?", f"It counts actual buckets by predicted buckets on the held-out test set. The saved {class_winner} test matrix has {format_metric(class_test.get('n'))} rows; its diagonal represents exact bucket matches, while off-diagonal cells show which categories were confused. The associated test accuracy is {format_metric(class_test.get('accuracy'))}.", "classification_report.json"),
        ("Why keep both validation and test sets?", f"Validation is used to select models and tune choices; test is held out to estimate final performance after selection. Saved report counts are {split['validation']['row_count']} validation rows and {split['test']['row_count']} test rows. The model reports state that test metrics were not used to select the winner.", "baselines.json"),
        ("Why use lagged and rolling features?", f"They summarize recent city-specific AQI and pollutant history, and calendar cycles encode recurring patterns. Rolling values are shifted before aggregation. The saved feature validation reports {feature.get('feature_count')} features and confirms that no feature after day t was used.", "feature_validation.json"),
        ("How are missing readings handled?", f"The saved cleaning threshold forward-fills a maximum of {short_fill} consecutive missing days using prior values within the same city. Longer gaps remain missing. The run retained {len(data.get('cities_kept', []))} cities and dropped {len(data.get('cities_dropped', {}))} cities under its configured minimum-record rule.", "data_summary.json"),
        ("What does the classification result say beyond accuracy?", f"For the saved test set, {class_winner} has accuracy {format_metric(class_test.get('accuracy'))}, macro-F1 {format_metric(class_test.get('macro_F1'))}, weighted-F1 {format_metric(class_test.get('weighted_F1'))}, within-one-bucket accuracy {format_metric(class_test.get('accuracy_within_one_bucket'))}, and quadratic weighted kappa {format_metric(class_test.get('quadratic_weighted_kappa'))}.", "classification_report.json"),
        ("What temporal limitation affects the test result?", f"The saved dataset covers {range_values[0]} through {range_values[-1]}; the test split covers {split['test']['target_date_start']} through {split['test']['target_date_end']}. The baseline report explicitly notes that 2020 includes the COVID-19 lockdown period, so that test distribution may differ from ordinary periods.", "baselines.json and unsupervised_summary.json"),
        ("What did the error analysis find?", f"The saved validation error analysis records {analysis.get('sudden_spike_rows')} sudden-spike rows with MAE {format_metric(analysis.get('sudden_spike_MAE'))}, versus MAE {format_metric(analysis.get('other_MAE'))} on other rows. It also reports city and season slices; these are validation diagnostics, not new test metrics.", "experiments.json"),
        ("Did adding weather features help?", f"No weather experiment was run because {experiments.get('weather', {}).get('reason', 'the report has no weather result')}. No score was imputed. A supplied weather file must be tested under the same chronological, no-leakage rules.", "experiments.json"),
        ("What did city clustering find?", f"The saved unsupervised analysis contains {unsupervised.get('cities')} cities. Its elbow selection chose k={cluster.get('selected_k')}; the highest saved silhouette was at k={cluster.get('silhouette_best_k')} with score {format_metric(cluster.get('silhouette_best_score'))}. The report also saved per-cluster descriptions and a PCA figure.", "unsupervised_summary.json"),
        ("Did the later classifier ensemble experiment improve validation?", f"The saved experiment entry records validation macro-F1 moving from {format_metric(class_ensemble.get('before'))} to {format_metric(class_ensemble.get('after'))}; its recorded decision is `{class_ensemble.get('decision', 'not recorded')}`, and the saved final-selection record names `{experiments.get('final_selection', {}).get('classification', 'no final classifier recorded')}`. This is a validation result; no test score is substituted here.", "experiments.json"),
    ]
    result = ["# AQORA Viva Q&A", "", "> Answers use the saved AQORA reports. Values are not recomputed for this document.", ""]
    for index, (question, answer, source) in enumerate(answers, start=1):
        result.extend([f"## {index}. {question}", "", answer, "", f"**Report:** `{source}`", ""])
    return "\n".join(result)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    report_text = build_report()
    qa_text = build_viva_qa()
    report_path = REPORTS / "REPORT.md"
    qa_path = REPORTS / "VIVA_QA.md"
    report_path.write_text(report_text, encoding="utf-8")
    qa_path.write_text(qa_text, encoding="utf-8")
    print(f"Generated {report_path}")
    print(f"Generated {qa_path}")
    print("Source: saved reports and model metadata only; no model training or metric recalculation was run.")


if __name__ == "__main__":
    main()
