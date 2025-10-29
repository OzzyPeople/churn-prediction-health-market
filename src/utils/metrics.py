"""
Metrics and evaluation utilities for churn prediction models.

Provides functions for calculating model performance metrics.
"""

from typing import Tuple, Dict
import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc, precision_recall_curve,
    classification_report, confusion_matrix, f1_score
)
import pandas as pd


def calculate_auc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """
    Calculate ROC AUC score.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities

    Returns:
        AUC score (0-1)
    """
    return roc_auc_score(y_true, y_pred_proba)


def calculate_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate ROC curve coordinates.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities

    Returns:
        Tuple of (fpr, tpr, thresholds)
    """
    return roc_curve(y_true, y_pred_proba)


def calculate_precision_recall_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate precision-recall curve coordinates.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities

    Returns:
        Tuple of (precision, recall, thresholds)
    """
    return precision_recall_curve(y_true, y_pred_proba)


def calculate_metrics_at_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Calculate classification metrics at a specific threshold.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        threshold: Classification threshold

    Returns:
        Dict with metrics
    """
    y_pred = (y_pred_proba >= threshold).astype(int)

    return {
        "auc": roc_auc_score(y_true, y_pred_proba),
        "f1": f1_score(y_true, y_pred),
        "threshold": threshold
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1"
) -> Tuple[float, float]:
    """
    Find optimal classification threshold.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        metric: Metric to optimize ("f1", "precision", "recall")

    Returns:
        Tuple of (optimal_threshold, metric_value)
    """
    if metric == "f1":
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        idx = np.argmax(f1_scores)
        return thresholds[idx] if idx < len(thresholds) else 0.5, f1_scores[idx]
    else:
        raise ValueError(f"Unsupported metric: {metric}")


def analyze_predictions_by_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    thresholds: list = None
) -> pd.DataFrame:
    """
    Analyze prediction metrics across different thresholds.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        thresholds: List of thresholds to test (default: 0.1 to 0.9)

    Returns:
        DataFrame with metrics at each threshold
    """
    if thresholds is None:
        thresholds = [i / 10.0 for i in range(1, 10)]

    results = []

    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        n_positive = (y_pred == 1).sum()
        n_true_positives = ((y_pred == 1) & (y_true == 1)).sum()
        n_false_positives = ((y_pred == 1) & (y_true == 0)).sum()
        n_true_negatives = ((y_pred == 0) & (y_true == 0)).sum()

        precision = n_true_positives / (n_true_positives + n_false_positives + 1e-8)
        recall = n_true_positives / (y_true == 1).sum()
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        accuracy = (y_pred == y_true).sum() / len(y_true)

        results.append({
            "threshold": threshold,
            "n_targeted": n_positive,
            "n_positive_class": (y_true == 1).sum(),
            "n_true_positives": n_true_positives,
            "n_false_positives": n_false_positives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "pct_population_targeted": (n_positive / len(y_true)) * 100
        })

    return pd.DataFrame(results)


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> str:
    """
    Get detailed classification report.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Formatted classification report
    """
    return classification_report(y_true, y_pred, target_names=["No Churn", "Churn"])


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> np.ndarray:
    """
    Get confusion matrix.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        2x2 confusion matrix
    """
    return confusion_matrix(y_true, y_pred)
