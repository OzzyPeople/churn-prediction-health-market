"""
Visualization utilities for churn prediction analysis.

Provides functions for creating charts and plots.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def set_style():
    """Set plotting style for consistency."""
    plt.style.use("seaborn-v0_8-darkgrid")
    sns.set_palette("husl")


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    save_path: Optional[Path] = None,
    title: str = "ROC Curve"
) -> None:
    """
    Plot ROC curve.

    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc: AUC score
        save_path: Path to save figure
        title: Plot title
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(fpr, tpr, color="#2ecc71", lw=2, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#95a5a6", lw=2, linestyle="--", label="Random Classifier")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_precision_recall_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    save_path: Optional[Path] = None,
    title: str = "Precision-Recall Curve"
) -> None:
    """
    Plot precision-recall curve.

    Args:
        precision: Precision values
        recall: Recall values
        save_path: Path to save figure
        title: Plot title
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.plot(recall, precision, color="#3498db", lw=2)
    ax.fill_between(recall, precision, alpha=0.2, color="#3498db")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_metrics_by_threshold(
    metrics_df: pd.DataFrame,
    save_path: Optional[Path] = None
) -> None:
    """
    Plot multiple metrics across thresholds.

    Args:
        metrics_df: DataFrame with metrics
        save_path: Path to save figure
    """
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Precision and Recall
    axes[0, 0].plot(metrics_df["threshold"], metrics_df["precision"], label="Precision", marker="o")
    axes[0, 0].plot(metrics_df["threshold"], metrics_df["recall"], label="Recall", marker="s")
    axes[0, 0].set_xlabel("Threshold")
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].set_title("Precision vs Recall by Threshold")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # F1 Score
    axes[0, 1].plot(metrics_df["threshold"], metrics_df["f1"], color="#2ecc71", marker="o", linewidth=2)
    axes[0, 1].set_xlabel("Threshold")
    axes[0, 1].set_ylabel("F1 Score")
    axes[0, 1].set_title("F1 Score by Threshold")
    axes[0, 1].grid(alpha=0.3)

    # Accuracy
    axes[1, 0].plot(metrics_df["threshold"], metrics_df["accuracy"], color="#e74c3c", marker="o", linewidth=2)
    axes[1, 0].set_xlabel("Threshold")
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].set_title("Accuracy by Threshold")
    axes[1, 0].grid(alpha=0.3)

    # Members Targeted
    axes[1, 1].bar(metrics_df["threshold"], metrics_df["n_targeted"], color="#3498db", alpha=0.7)
    axes[1, 1].set_xlabel("Threshold")
    axes[1, 1].set_ylabel("Members Targeted")
    axes[1, 1].set_title("Members Targeted by Threshold")
    axes[1, 1].grid(alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_uplift_distribution(
    uplift_scores: np.ndarray,
    segments: pd.Series = None,
    save_path: Optional[Path] = None
) -> None:
    """
    Plot distribution of uplift scores.

    Args:
        uplift_scores: Array of uplift scores
        segments: Series of segment labels (optional)
        save_path: Path to save figure
    """
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    axes[0].hist(uplift_scores, bins=50, color="#3498db", alpha=0.7, edgecolor="black")
    axes[0].axvline(x=0, color="red", linestyle="--", linewidth=2, label="No Effect")
    axes[0].set_xlabel("Uplift Score", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Frequency", fontsize=11, fontweight="bold")
    axes[0].set_title("Distribution of Uplift Scores", fontsize=12, fontweight="bold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # CDF
    sorted_scores = np.sort(uplift_scores)
    cdf = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
    axes[1].plot(sorted_scores, cdf * 100, linewidth=2.5, color="#3498db")
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=2, label="No Effect")
    axes[1].fill_between(sorted_scores, 0, cdf * 100, alpha=0.2, color="#3498db")
    axes[1].set_xlabel("Uplift Score", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Cumulative %", fontsize=11, fontweight="bold")
    axes[1].set_title("Cumulative Distribution", fontsize=12, fontweight="bold")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0, 105)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_segment_distribution(
    segments: pd.Series,
    save_path: Optional[Path] = None
) -> None:
    """
    Plot distribution of uplift segments.

    Args:
        segments: Series of segment labels
        save_path: Path to save figure
    """
    set_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    counts = segments.value_counts()
    colors = ["#2ecc71", "#3498db", "#95a5a6", "#e74c3c", "#f39c12"]

    ax.barh(counts.index, counts.values, color=colors[:len(counts)], alpha=0.7, edgecolor="black")
    ax.set_xlabel("Count", fontsize=12, fontweight="bold")
    ax.set_title("Member Distribution by Segment", fontsize=14, fontweight="bold")

    for i, v in enumerate(counts.values):
        ax.text(v + 10, i, str(int(v)), va="center", fontweight="bold")

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()
