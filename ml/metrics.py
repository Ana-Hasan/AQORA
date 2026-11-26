"""Metrics for AQI regression and ordinal AQI category classification."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)


AQI_BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, Any]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"n": 0, "MAE": None, "RMSE": None, "R2": None, "MAPE_percent": None,
                "mape_nonzero_n": 0, "mape_zero_actual_n": 0}
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {
        "n": int(len(actual)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)) if len(actual) >= 2 else None,
        "MAPE_percent": mape,
        "mape_nonzero_n": int(nonzero.sum()),
        "mape_zero_actual_n": int((~nonzero).sum()),
    }


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           labels: Sequence[str] = AQI_BUCKETS) -> dict[str, Any]:
    label_order = list(labels)
    actual = np.asarray(y_true, dtype=object)
    predicted = np.asarray(y_pred, dtype=object)
    valid = pd_notna(actual) & pd_notna(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {"n": 0, "accuracy": None, "macro_F1": None, "weighted_F1": None,
                "per_class": {label: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0} for label in label_order},
                "confusion_matrix": [[0 for _ in label_order] for _ in label_order],
                "confusion_matrix_labels": label_order, "accuracy_within_one_bucket": None,
                "quadratic_weighted_kappa": None}
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=label_order, zero_division=0,
    )
    ordinal = {label: index for index, label in enumerate(label_order)}
    known = np.array([value in ordinal for value in actual]) & np.array([value in ordinal for value in predicted])
    within_one = float(np.mean([
        abs(ordinal[truth] - ordinal[pred]) <= 1 for truth, pred in zip(actual[known], predicted[known])
    ])) if known.any() else None
    try:
        qwk = float(cohen_kappa_score(actual, predicted, labels=label_order, weights="quadratic"))
        if not np.isfinite(qwk):
            qwk = None
    except (ValueError, ZeroDivisionError):
        qwk = None
    return {
        "n": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_F1": float(f1_score(actual, predicted, labels=label_order, average="macro", zero_division=0)),
        "weighted_F1": float(f1_score(actual, predicted, labels=label_order, average="weighted", zero_division=0)),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(label_order)
        },
        "confusion_matrix": confusion_matrix(actual, predicted, labels=label_order).tolist(),
        "confusion_matrix_labels": label_order,
        "accuracy_within_one_bucket": within_one,
        "quadratic_weighted_kappa": qwk,
    }


def pd_notna(values: np.ndarray) -> np.ndarray:
    """Null check that also handles pandas nullable string values."""
    import pandas as pd
    return np.asarray(pd.notna(values), dtype=bool)
