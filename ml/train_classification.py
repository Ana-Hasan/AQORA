"""Tune, compare, and report next-day AQI bucket classifiers chronologically."""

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
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.class_weight import compute_sample_weight

try:
    from .metrics import AQI_BUCKETS, classification_metrics
    from .split import SplitConfig, expanding_window_folds, make_temporal_splits
except ImportError:  # Running as `python -m ml.train_classification`.
    from ml.metrics import AQI_BUCKETS, classification_metrics
    from ml.split import SplitConfig, expanding_window_folds, make_temporal_splits


ROOT = Path(__file__).resolve().parent
FEATURES_PATH = ROOT / "data/processed/features.csv"
CLEAN_PATH = ROOT / "data/processed/clean.csv"
BASELINES_PATH = ROOT / "reports/baselines.json"
OUTPUT_DIR = ROOT / "reports/classification"
MODELS_DIR = ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "aqi_bucket_classifier.joblib"
TARGET = "target_AQI_Bucket_next_day"
SEED = 2026
META_COLUMNS = {"City", "Date", "target_date", "AQI_Bucket", "target_AQI_next_day", TARGET}
LABEL_TO_CODE = {label: index for index, label in enumerate(AQI_BUCKETS)}
CODE_TO_LABEL = {value: key for key, value in LABEL_TO_CODE.items()}


class FoldBalancedClassifier(ClassifierMixin, BaseEstimator):
    """Apply balanced sample weights from this estimator's fit fold only."""

    def __init__(self, estimator: Any, weight_mode: str = "none"):
        self.estimator = estimator
        self.weight_mode = weight_mode

    def fit(self, X: Any, y: Any) -> "FoldBalancedClassifier":
        self.estimator_ = clone(self.estimator)
        sample_weight = compute_sample_weight(class_weight="balanced", y=y) if self.weight_mode == "balanced" else None
        if sample_weight is None:
            self.estimator_.fit(X, y)
        else:
            self.estimator_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)

    def decision_function(self, X: Any) -> np.ndarray:
        return self.estimator_.decision_function(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator_.feature_importances_


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES_PATH)
    parser.add_argument("--clean", type=Path, default=CLEAN_PATH)
    parser.add_argument("--baselines", type=Path, default=BASELINES_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--n-iter", type=int, default=2)
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--train-start", default="2015-01-01")
    parser.add_argument("--train-end", default="2018-12-31")
    parser.add_argument("--validation-start", default="2019-01-01")
    parser.add_argument("--validation-end", default="2019-12-31")
    parser.add_argument("--test-start", default="2020-01-01")
    parser.add_argument("--test-end", default="2020-12-31")
    parser.add_argument("--learning-curve-splits", type=int, default=3)
    return parser.parse_args()


def _scaled(estimator: Any) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler()), ("model", estimator)])


def _unscaled(estimator: Any) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def build_classifier_searches(seed: int = SEED) -> tuple[dict[str, tuple[Pipeline, dict[str, Any]]], list[str]]:
    """Declare weighted/unweighted estimators and randomized parameter spaces."""
    searches: dict[str, tuple[Pipeline, dict[str, Any]]] = {}

    for mode, weight in [("unweighted", None), ("balanced", "balanced")]:
        searches[f"Logistic Regression · {mode}"] = (_scaled(LogisticRegression(
            solver="lbfgs", max_iter=2500, class_weight=weight, random_state=seed,
        )), {
            "model__C": loguniform(0.03, 30),
        })
        searches[f"Linear SVM · {mode}"] = (_scaled(LinearSVC(
            class_weight=weight, max_iter=6000, random_state=seed,
        )), {
            "model__C": loguniform(0.03, 30),
        })
        searches[f"SVC RBF · {mode}"] = (_scaled(SVC(
            kernel="rbf", class_weight=weight, decision_function_shape="ovr",
        )), {
            "model__C": loguniform(0.1, 30),
            "model__gamma": ["scale", "auto"],
        })
        searches[f"Random Forest · {mode}"] = (_unscaled(RandomForestClassifier(
            class_weight=weight, n_estimators=35, max_features="sqrt", max_leaf_nodes=128,
            min_samples_leaf=2, n_jobs=1, random_state=seed,
        )), {
            "model__n_estimators": [25, 35, 50],
            "model__max_depth": [8, 12, None],
            "model__min_samples_leaf": [2, 4, 8],
            "model__max_features": ["sqrt", 0.5],
            "model__max_leaf_nodes": [64, 128],
        })

        gb = GradientBoostingClassifier(random_state=seed, max_features="sqrt")
        searches[f"Gradient Boosting · {mode}"] = (_unscaled(FoldBalancedClassifier(
            gb, weight_mode=mode,
        )), {
            "model__estimator__n_estimators": [30, 60, 90],
            "model__estimator__learning_rate": loguniform(0.02, 0.15),
            "model__estimator__max_depth": [2, 3],
            "model__estimator__min_samples_leaf": [2, 5, 10],
            "model__estimator__subsample": [0.8, 1.0],
        })

    searches["KNN"] = (_scaled(KNeighborsClassifier()), {
        "model__n_neighbors": randint(5, 35),
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    })

    unavailable: list[str] = []
    try:
        from xgboost import XGBClassifier
        for mode in ["unweighted", "balanced"]:
            xgb = XGBClassifier(
                objective="multi:softprob", num_class=len(AQI_BUCKETS), eval_metric="mlogloss",
                tree_method="hist", n_jobs=1, random_state=seed, verbosity=0,
            )
            searches[f"XGBoost Classifier · {mode}"] = (_unscaled(FoldBalancedClassifier(
                xgb, weight_mode=mode,
            )), {
                "model__estimator__n_estimators": [40, 70, 100],
                "model__estimator__max_depth": randint(2, 7),
                "model__estimator__learning_rate": loguniform(0.025, 0.15),
                "model__estimator__subsample": uniform(0.7, 0.3),
                "model__estimator__colsample_bytree": uniform(0.65, 0.35),
                "model__estimator__reg_lambda": loguniform(0.1, 10),
            })
    except ImportError:
        unavailable.append("XGBoost Classifier (not installed)")

    try:
        from lightgbm import LGBMClassifier
        for mode in ["unweighted", "balanced"]:
            searches[f"LightGBM · {mode}"] = (_unscaled(FoldBalancedClassifier(
                LGBMClassifier(objective="multiclass", n_jobs=1, verbosity=-1, random_state=seed),
                weight_mode=mode,
            )), {
                "model__estimator__n_estimators": [40, 70, 100],
                "model__estimator__num_leaves": randint(15, 64),
                "model__estimator__learning_rate": loguniform(0.025, 0.15),
                "model__estimator__max_depth": [-1, 8, 12],
                "model__estimator__subsample": uniform(0.7, 0.3),
                "model__estimator__colsample_bytree": uniform(0.65, 0.35),
            })
    except ImportError:
        unavailable.append("LightGBM (not installed)")
    return searches, unavailable


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _scores_by_class(estimator: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, str]:
    codes = np.arange(len(AQI_BUCKETS))
    classes = np.asarray(estimator.classes_, dtype=int)
    if hasattr(estimator, "predict_proba"):
        raw = np.asarray(estimator.predict_proba(X), dtype=float)
        method = "predict_proba"
        fill_value = 0.0
    else:
        raw = np.asarray(estimator.decision_function(X), dtype=float)
        method = "softmax(decision_function) confidence; decision scores used for AUC"
        fill_value = -1e9
    if raw.ndim == 1:
        raw = np.column_stack([-raw, raw])
    aligned = np.full((len(X), len(codes)), fill_value, dtype=float)
    for column_index, class_code in enumerate(classes):
        if class_code in codes:
            aligned[:, class_code] = raw[:, column_index]
    if method != "predict_proba":
        shifted = aligned - np.max(aligned, axis=1, keepdims=True)
        aligned = np.exp(shifted)
        aligned /= np.maximum(aligned.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        return aligned, method + " (softmax confidence)"
    return aligned, method


def _save_confusion_pair(y_true: np.ndarray, y_pred: np.ndarray, title: str, output_dir: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(AQI_BUCKETS)))
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=AQI_BUCKETS,
                yticklabels=AQI_BUCKETS, ax=axes[0], cbar=False)
    axes[0].set_title("Counts")
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=AQI_BUCKETS, yticklabels=AQI_BUCKETS, ax=axes[1], cbar=False)
    axes[1].set_title("Row normalized")
    for axis in axes:
        axis.set_xlabel("Predicted bucket")
        axis.set_ylabel("Actual bucket")
        axis.tick_params(axis="x", rotation=35)
        axis.tick_params(axis="y", rotation=0)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_{title.lower().replace(' ', '_')}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_auc_curves(y_true: np.ndarray, scores: np.ndarray, output_dir: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    fig_roc, ax_roc = plt.subplots(figsize=(8, 7))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 7))
    for code, label in enumerate(AQI_BUCKETS):
        binary = (y_true == code).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            rows[label] = {"roc_auc": None, "average_precision": None, "support": int(binary.sum())}
            continue
        fpr, tpr, _ = roc_curve(binary, scores[:, code])
        roc_auc = float(roc_auc_score(binary, scores[:, code]))
        precision, recall, _ = precision_recall_curve(binary, scores[:, code])
        average_precision = float(average_precision_score(binary, scores[:, code]))
        ax_roc.plot(fpr, tpr, label=f"{label} (AUC {roc_auc:.3f})")
        ax_pr.plot(recall, precision, label=f"{label} (AP {average_precision:.3f})")
        rows[label] = {"roc_auc": roc_auc, "average_precision": average_precision,
                       "support": int(binary.sum())}
    ax_roc.plot([0, 1], [0, 1], "--", color="#777", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC · test")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="One-vs-rest precision-recall · test")
    for axis in [ax_roc, ax_pr]:
        axis.legend(fontsize=8, frameon=False)
        axis.grid(alpha=.2)
    fig_roc.tight_layout()
    fig_pr.tight_layout()
    fig_roc.savefig(output_dir / "roc_one_vs_rest_test.png", dpi=180, bbox_inches="tight")
    fig_pr.savefig(output_dir / "precision_recall_one_vs_rest_test.png", dpi=180, bbox_inches="tight")
    plt.close(fig_roc)
    plt.close(fig_pr)
    return rows


def _per_class_table(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(AQI_BUCKETS)), zero_division=0,
    )
    return pd.DataFrame({"model": model_name, "class": AQI_BUCKETS, "precision": precision,
                         "recall": recall, "f1": f1, "support": support})


def _tree_estimator(pipeline: Pipeline) -> Any:
    model = pipeline.named_steps["model"]
    return model.estimator_ if isinstance(model, FoldBalancedClassifier) else model


def _plot_shap_summary(tree_pipeline: Pipeline, X: pd.DataFrame, feature_names: list[str],
                       y_pred: np.ndarray, background: pd.DataFrame,
                       output_dir: Path) -> dict[str, Any]:
    """Create a genuine SHAP summary, using XGBoost TreeSHAP when shap is absent."""
    model = tree_pipeline.named_steps["model"]
    estimator = _tree_estimator(tree_pipeline)
    sample_count = min(1200, len(X))
    sample = X.iloc[np.linspace(0, len(X) - 1, sample_count, dtype=int)]
    if isinstance(model, FoldBalancedClassifier) and estimator.__class__.__module__.startswith("xgboost"):
        import xgboost as xgb
        dmatrix = xgb.DMatrix(tree_pipeline.named_steps["imputer"].transform(sample), feature_names=feature_names)
        contributions = estimator.get_booster().predict(dmatrix, pred_contribs=True, approx_contribs=False)
        contributions = np.asarray(contributions)
        if contributions.ndim == 2:
            contributions = contributions.reshape(len(sample), len(AQI_BUCKETS), len(feature_names) + 1)
        shap_by_class = contributions[:, :, :-1]
        predicted_codes = y_pred[np.linspace(0, len(y_pred) - 1, sample_count, dtype=int)]
        selected = np.stack([shap_by_class[row, code, :] for row, code in enumerate(predicted_codes)])
        mean_abs = np.abs(selected).mean(axis=0)
        order = np.argsort(mean_abs)[-20:]
        rng = np.random.default_rng(SEED)
        fig, axis = plt.subplots(figsize=(10, 7))
        for y_position, feature_index in enumerate(order):
            values = selected[:, feature_index]
            colors = sample.iloc[:, feature_index].to_numpy(dtype=float)
            if np.isfinite(colors).any() and np.nanmax(colors) > np.nanmin(colors):
                colors = (colors - np.nanmin(colors)) / (np.nanmax(colors) - np.nanmin(colors))
            else:
                colors = np.zeros(len(colors))
            jitter = rng.uniform(-.28, .28, len(values))
            axis.scatter(values, y_position + jitter, c=colors, cmap="coolwarm", s=8, alpha=.58,
                         vmin=0, vmax=1, edgecolors="none")
        axis.set_yticks(np.arange(len(order)), [feature_names[index] for index in order])
        axis.set_xlabel("SHAP value (predicted-class logit contribution)")
        axis.set_title("XGBoost TreeSHAP summary · test samples")
        axis.grid(axis="x", alpha=.2)
        fig.tight_layout()
        fig.savefig(output_dir / "shap_summary_best_tree.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        importance = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values(
            "mean_abs_shap", ascending=False,
        )
        importance.to_csv(output_dir / "shap_mean_abs_importance.csv", index=False)
        return {"status": "generated", "method": "XGBoost exact TreeSHAP pred_contribs",
                "samples": sample_count, "class_axis": "each row uses its predicted class contribution"}

    try:
        import shap
    except ImportError:
        # SHAP is optional at runtime. This deterministic permutation estimator
        # calculates interventional Shapley contributions against a train-only
        # median reference row, so the report still contains real explanations.
        sample_positions = np.linspace(0, len(X) - 1, min(80, len(X)), dtype=int)
        sample = X.iloc[sample_positions]
        sample_pred = np.asarray(y_pred, dtype=int)[sample_positions]
        imputer = tree_pipeline.named_steps["imputer"]
        sample_values = np.asarray(imputer.transform(sample), dtype=float)
        background_values = np.asarray(imputer.transform(background), dtype=float)
        reference = np.nanmedian(background_values, axis=0)
        estimator = _tree_estimator(tree_pipeline)
        contributions = np.zeros_like(sample_values, dtype=float)
        rng = np.random.default_rng(SEED)
        permutations = 12

        def class_score(matrix: np.ndarray) -> np.ndarray:
            probabilities = estimator.predict_proba(matrix)
            return probabilities[np.arange(len(matrix)), sample_pred]

        for _ in range(permutations):
            order = rng.permutation(len(feature_names))
            coalition = np.tile(reference, (len(sample_values), 1))
            previous = class_score(coalition)
            for feature_index in order:
                coalition[:, feature_index] = sample_values[:, feature_index]
                current = class_score(coalition)
                contributions[:, feature_index] += (current - previous) / permutations
                previous = current

        mean_abs = np.abs(contributions).mean(axis=0)
        importance = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values(
            "mean_abs_shap", ascending=False,
        )
        importance.to_csv(output_dir / "shap_mean_abs_importance.csv", index=False)
        order = np.argsort(mean_abs)[-20:]
        fig, axis = plt.subplots(figsize=(10, 7))
        for y_position, feature_index in enumerate(order):
            values = contributions[:, feature_index]
            colors = sample_values[:, feature_index]
            low, high = np.nanmin(colors), np.nanmax(colors)
            colors = (colors - low) / (high - low) if high > low else np.zeros(len(colors))
            jitter = rng.uniform(-.28, .28, len(values))
            axis.scatter(values, y_position + jitter, c=colors, cmap="coolwarm", s=10, alpha=.65,
                         vmin=0, vmax=1, edgecolors="none")
        axis.set_yticks(np.arange(len(order)), [feature_names[index] for index in order])
        axis.set_xlabel("Approximate SHAP value (predicted-class probability contribution)")
        axis.set_title("Interventional SHAP summary · Monte Carlo permutations")
        axis.grid(axis="x", alpha=.2)
        fig.tight_layout()
        fig.savefig(output_dir / "shap_summary_best_tree.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        return {"status": "generated", "method": "Monte Carlo interventional Shapley approximation",
                "samples": len(sample), "permutations": permutations,
                "reference": "median of imputed training features", "class_axis": "predicted class probability"}

    transformed = tree_pipeline.named_steps["imputer"].transform(sample)
    if "scaler" in tree_pipeline.named_steps:
        transformed = tree_pipeline.named_steps["scaler"].transform(transformed)
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(transformed)
    shap.summary_plot(shap_values, features=sample, feature_names=feature_names,
                      class_names=AQI_BUCKETS, show=False, max_display=20)
    plt.gcf().set_size_inches(10, 8)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary_best_tree.png", dpi=180, bbox_inches="tight")
    plt.close()
    return {"status": "generated", "method": "shap.TreeExplainer", "samples": sample_count}


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    for path in [args.features, args.clean, args.baselines]:
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    if min(args.n_iter, args.learning_curve_splits) < 1 or args.cv_splits < 2:
        raise ValueError("n-iter and learning-curve-splits must be positive; cv-splits at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.features, parse_dates=["Date"])
    clean = pd.read_csv(args.clean, parse_dates=["Date"], usecols=["City", "Date", "AQI_Bucket"])
    clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce").dt.normalize()
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce").dt.normalize()
    raw = raw.merge(clean, on=["City", "Date"], how="left", validate="one_to_one")
    config = SplitConfig(
        train_start=args.train_start, train_end=args.train_end,
        validation_start=args.validation_start, validation_end=args.validation_end,
        test_start=args.test_start, test_end=args.test_end,
    )
    splits, _ = make_temporal_splits(raw, config)
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Configured train, validation, and test ranges must each contain rows")

    feature_names = [column for column in raw.columns if column not in META_COLUMNS]
    X_train = train[feature_names].apply(pd.to_numeric, errors="coerce")
    X_validation = validation[feature_names].apply(pd.to_numeric, errors="coerce")
    X_test = test[feature_names].apply(pd.to_numeric, errors="coerce")
    y_train_text = train[TARGET].astype("string")
    y_validation_text = validation[TARGET].astype("string")
    y_test_text = test[TARGET].astype("string")
    unknown_labels = set(y_train_text.dropna().unique()).union(y_validation_text.dropna().unique(), y_test_text.dropna().unique()) - set(AQI_BUCKETS)
    if unknown_labels:
        raise ValueError(f"Unknown AQI bucket labels: {sorted(unknown_labels)}")
    y_train = y_train_text.map(LABEL_TO_CODE).astype(int).to_numpy()
    y_validation = y_validation_text.map(LABEL_TO_CODE).astype(int).to_numpy()
    y_test = y_test_text.map(LABEL_TO_CODE).astype(int).to_numpy()

    folds = expanding_window_folds(train.reset_index(drop=True), n_splits=args.cv_splits)
    cv = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in folds]
    scorer = make_scorer(f1_score, average="macro", labels=np.arange(len(AQI_BUCKETS)), zero_division=0)
    searches, unavailable = build_classifier_searches(SEED)
    fitted: dict[str, Pipeline] = {}
    records: dict[str, Any] = {}
    validation_predictions: dict[str, np.ndarray] = {}

    print(f"Tuning {len(searches)} classifier variants: weighted/unweighted where supported; {args.n_iter} candidates × {args.cv_splits} expanding date folds.")
    print(f"Train={len(train):,}; validation={len(validation):,}; test reserved={len(test):,}; optimizing fixed-label macro-F1.")
    for model_number, (name, (estimator, distributions)) in enumerate(searches.items(), start=1):
        print(f"[{model_number}/{len(searches)}] Tuning {name} ...", flush=True)
        search = RandomizedSearchCV(
            estimator, param_distributions=distributions, n_iter=args.n_iter,
            scoring=scorer, cv=cv, refit=True, random_state=SEED + model_number,
            n_jobs=args.n_jobs, error_score="raise", return_train_score=False,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            search.fit(X_train, y_train)
        model = search.best_estimator_
        prediction = np.asarray(model.predict(X_validation), dtype=int)
        validation_metrics = classification_metrics(y_validation_text, [CODE_TO_LABEL[int(code)] for code in prediction])
        fitted[name] = model
        validation_predictions[name] = prediction
        weight_mode = "balanced" if "· balanced" in name else "unweighted" if "· unweighted" in name else "not supported"
        records[name] = {
            "imbalance_handling": weight_mode,
            "best_params": search.best_params_,
            "best_cv_macro_F1": float(search.best_score_),
            "validation_metrics": validation_metrics,
        }
        print(f"    best CV macro-F1={search.best_score_:.3f}; validation macro-F1={validation_metrics['macro_F1']:.3f}; accuracy={validation_metrics['accuracy']:.3f}")

    winner_name = max(records, key=lambda name: records[name]["validation_metrics"]["macro_F1"])
    winner = fitted[winner_name]
    tree_names = [name for name in fitted if any(key in name for key in ["Random Forest", "Gradient Boosting", "XGBoost Classifier", "LightGBM"])]
    best_tree_name = max(tree_names, key=lambda name: records[name]["validation_metrics"]["macro_F1"]) if tree_names else None
    best_tree = fitted[best_tree_name] if best_tree_name else None
    print(f"Validation winner: {winner_name}. Best tree model for tree reports: {best_tree_name}.")

    # Final holdout scoring is deferred until every hyperparameter and winner is fixed.
    print("Scoring tuned classifier candidates once on the untouched test set ...", flush=True)
    test_predictions: dict[str, np.ndarray] = {}
    for name, model in fitted.items():
        prediction = np.asarray(model.predict(X_test), dtype=int)
        test_predictions[name] = prediction
        records[name]["test_metrics"] = classification_metrics(
            y_test_text, [CODE_TO_LABEL[int(code)] for code in prediction],
        )

    winner_validation = validation_predictions[winner_name]
    winner_test = test_predictions[winner_name]
    # Score confidence and one-vs-rest curves for the selected classifier on test.
    winner_scores, confidence_method = _scores_by_class(winner, X_test)
    persistence_validation = validation["AQI_Bucket"].astype("string")
    persistence_test = test["AQI_Bucket"].astype("string")
    persistence_val_metrics = classification_metrics(y_validation_text, persistence_validation)
    persistence_test_metrics = classification_metrics(y_test_text, persistence_test)

    comparison_rows: list[dict[str, Any]] = []
    baseline_report = json.loads(args.baselines.read_text(encoding="utf-8"))
    for period, base in [("validation", baseline_report["baseline_results"]["validation"]["classification"]),
                         ("test", baseline_report["baseline_results"]["test"]["classification"])]:
        for baseline_name, metric in base.items():
            comparison_rows.append({"period": period, "model": f"Baseline · {baseline_name}",
                                    "imbalance_handling": "not applicable", **metric})
        for name, record in records.items():
            metric = record["validation_metrics"] if period == "validation" else record["test_metrics"]
            comparison_rows.append({"period": period, "model": name,
                                    "imbalance_handling": record["imbalance_handling"], **metric})
    comparison_frame = pd.DataFrame(comparison_rows)
    comparison_frame.to_csv(args.output_dir / "model_comparison.csv", index=False)
    (args.output_dir / "model_comparison.json").write_text(
        json.dumps(comparison_frame.replace({np.nan: None}).to_dict(orient="records"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fig, axes = plt.subplots(1, 2, figsize=(16, max(6, len(comparison_frame["model"].unique()) * .34)))
    for axis, period in zip(axes, ["validation", "test"]):
        subset = comparison_frame.loc[comparison_frame["period"].eq(period)].sort_values("macro_F1")
        axis.barh(subset["model"], subset["macro_F1"], color="#3488af")
        axis.set_title(f"{period.title()} macro-F1")
        axis.set_xlim(0, 1)
        axis.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    winner_label_predictions = np.array([CODE_TO_LABEL[int(code)] for code in winner_test], dtype=object)
    y_test_labels = y_test_text.to_numpy(dtype=object)
    persistence_labels = persistence_test.to_numpy(dtype=object)
    _save_confusion_pair(y_test, winner_test, "best_model", args.output_dir)
    persistence_valid = pd.notna(persistence_labels) & np.isin(
        np.array([LABEL_TO_CODE.get(str(label), -1) for label in persistence_labels]), np.arange(len(AQI_BUCKETS))
    )
    persistence_codes = np.array([LABEL_TO_CODE.get(str(label), -1) for label in persistence_labels])[persistence_valid]
    _save_confusion_pair(y_test[persistence_valid], persistence_codes, "persistence_baseline", args.output_dir)

    auc_results = _plot_auc_curves(y_test, winner_scores, args.output_dir)
    per_class = pd.concat([
        _per_class_table(y_test, winner_test, winner_name),
        _per_class_table(y_test[persistence_valid], persistence_codes, "Persistence baseline"),
    ], ignore_index=True)
    per_class.to_csv(args.output_dir / "per_class_metrics_test.csv", index=False)

    # Use predicted-class probability when available; for margin-only estimators
    # confidence is the softmax-normalized decision margin and is labeled as such.
    predicted_confidence = winner_scores[np.arange(len(winner_test)), winner_test]
    wrong = np.flatnonzero(winner_test != y_test)
    top_wrong = wrong[np.argsort(predicted_confidence[wrong])[::-1][:20]]
    wrong_frame = test.iloc[top_wrong][["City", "Date", "target_date", TARGET]].copy()
    wrong_frame = wrong_frame.rename(columns={TARGET: "actual_bucket"})
    wrong_frame["predicted_bucket"] = [CODE_TO_LABEL[int(winner_test[index])] for index in top_wrong]
    wrong_frame["confidence"] = predicted_confidence[top_wrong]
    wrong_frame["confidence_method"] = confidence_method
    wrong_frame = pd.concat([wrong_frame.reset_index(drop=True), X_test.iloc[top_wrong].reset_index(drop=True)], axis=1)
    wrong_frame.to_csv(args.output_dir / "top_20_confident_misclassifications.csv", index=False)

    city_rows: list[dict[str, Any]] = []
    for period, frame, predictions, actual in [
        ("validation", validation, winner_validation, y_validation), ("test", test, winner_test, y_test),
    ]:
        local = frame[["City"]].copy()
        local["correct"] = predictions == actual
        for city, group in local.groupby("City", sort=True):
            city_rows.append({"period": period, "City": city, "rows": len(group), "accuracy": float(group["correct"].mean())})
    pd.DataFrame(city_rows).to_csv(args.output_dir / "per_city_accuracy.csv", index=False)

    # Native tree feature importance for the best tree candidate selected by validation.
    tree_model = _tree_estimator(best_tree) if best_tree is not None else None
    tree_importance: pd.DataFrame | None = None
    if tree_model is not None and hasattr(tree_model, "feature_importances_"):
        values = np.asarray(tree_model.feature_importances_, dtype=float)
        tree_importance = pd.DataFrame({"feature": feature_names, "importance": values}).sort_values(
            "importance", ascending=False,
        )
        tree_importance.to_csv(args.output_dir / "tree_feature_importance.csv", index=False)
        top = tree_importance.head(25).sort_values("importance")
        fig, axis = plt.subplots(figsize=(10, max(5, .25 * len(top))))
        axis.barh(top["feature"], top["importance"], color="#3488af")
        axis.set_title(f"{best_tree_name} · native feature importance")
        axis.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(args.output_dir / "tree_feature_importance.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    shap_report: dict[str, Any] = {"status": "skipped", "reason": "No tree candidate available."}
    if best_tree is not None:
        shap_report = _plot_shap_summary(best_tree, X_test, feature_names,
                                         test_predictions[best_tree_name], X_train, args.output_dir)

    # Train-only learning curve; the test set is never used for this plot.
    learning_folds = expanding_window_folds(train.reset_index(drop=True), n_splits=args.learning_curve_splits)
    lc_cv = [(fold["train_row_indices"], fold["validation_row_indices"]) for fold in learning_folds]
    train_sizes, train_scores, cv_scores = learning_curve(
        winner, X_train, y_train, train_sizes=np.linspace(.25, 1.0, 4), cv=lc_cv,
        scoring=scorer, n_jobs=args.n_jobs, shuffle=False, return_times=False,
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(train_sizes, train_scores.mean(axis=1), marker="o", label="Training macro-F1")
    axis.plot(train_sizes, cv_scores.mean(axis=1), marker="o", label="Expanding-window validation macro-F1")
    axis.set(xlabel="Training rows", ylabel="Macro-F1", title=f"{winner_name} · learning curve")
    axis.legend(frameon=False)
    axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "learning_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, args.model_path)
    metadata_path = args.models_dir / "aqi_bucket_classifier_metadata.json"
    features_path = args.models_dir / "aqi_bucket_classifier_features.json"
    metadata_report = {
        "model_name": winner_name,
        "best_params": records[winner_name]["best_params"],
        "imbalance_handling": records[winner_name]["imbalance_handling"],
        "target": TARGET,
        "class_order": AQI_BUCKETS,
        "label_to_code": LABEL_TO_CODE,
        "feature_columns": feature_names,
        "validation_metrics": records[winner_name]["validation_metrics"],
        "test_metrics_reported_once": records[winner_name]["test_metrics"],
        "training_target_date_start": train["target_date"].min().strftime("%Y-%m-%d"),
        "training_target_date_end": train["target_date"].max().strftime("%Y-%m-%d"),
        "model_fit_rows": len(train), "random_seed": SEED,
        "library_versions": {"python": __import__("platform").python_version(),
                             "numpy": _version("numpy"), "pandas": _version("pandas"),
                             "scikit_learn": _version("scikit-learn"), "xgboost": _version("xgboost"),
                             "lightgbm": _version("lightgbm"), "shap": _version("shap")},
        "model_file": str(args.model_path),
    }
    metadata_path.write_text(json.dumps(metadata_report, indent=2, ensure_ascii=False), encoding="utf-8")
    features_path.write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    report = {
        "protocol": {
            "selection": "Highest validation macro-F1; test not used to select model or class-weight mode.",
            "search": "RandomizedSearchCV using expanding TimeSeriesSplit folds over unique training target dates.",
            "test_access": "Each tuned variant was scored once after selection for the required comparison table; no test-based tuning.",
            "imbalance": "Weighted/unweighted variants compared where supported. Balanced sample weights are computed inside each estimator fit, including each training fold. No SMOTE used.",
            "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
            "n_iter": args.n_iter, "cv_splits": args.cv_splits, "unavailable_models": unavailable,
        },
        "winner": winner_name,
        "winner_validation_metrics": records[winner_name]["validation_metrics"],
        "winner_test_metrics": records[winner_name]["test_metrics"],
        "best_tree_model": best_tree_name,
        "tree_shap": shap_report,
        "one_vs_rest_test_auc": auc_results,
        "models": records,
        "baselines": {period: baseline_report["baseline_results"][period]["classification"]
                      for period in ["validation", "test"]},
        "artifacts": {"comparison_csv": str(args.output_dir / "model_comparison.csv"),
                      "comparison_json": str(args.output_dir / "model_comparison.json"),
                      "best_model": str(args.model_path), "metadata": str(metadata_path),
                      "feature_list": str(features_path)},
    }
    report_path = args.output_dir / "classification_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"Winner: {winner_name}; validation macro-F1={records[winner_name]['validation_metrics']['macro_F1']:.3f}; test macro-F1={records[winner_name]['test_metrics']['macro_F1']:.3f}")
    print(f"Best tree for feature importance / SHAP: {best_tree_name}; SHAP status={shap_report['status']}")
    if unavailable:
        print("Unavailable optional models: " + ", ".join(unavailable))
    print(f"Classification report: {report_path}")
    print(f"Best classifier: {args.model_path}")
    return report


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
