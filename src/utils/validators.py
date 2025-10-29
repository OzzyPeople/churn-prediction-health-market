"""
Data validation utilities for the churn prediction pipeline.

Provides validation functions for data quality checks.
"""

from typing import List, Tuple
import pandas as pd
import numpy as np


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    raise_error: bool = True
) -> Tuple[bool, List[str]]:
    """
    Validate that a DataFrame has required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        raise_error: If True, raise error on validation failure

    Returns:
        Tuple of (is_valid, missing_columns)

    Raises:
        ValueError: If columns are missing and raise_error=True
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing and raise_error:
        raise ValueError(f"Missing required columns: {missing}")

    return len(missing) == 0, missing


def check_missing_values(
    df: pd.DataFrame,
    threshold: float = 0.5
) -> dict:
    """
    Check for missing values in DataFrame.

    Args:
        df: DataFrame to check
        threshold: Maximum allowed missing % per column

    Returns:
        Dict with missing value statistics
    """
    missing_pct = df.isnull().sum() / len(df)
    problematic = missing_pct[missing_pct > threshold]

    return {
        "total_missing_pct": missing_pct.sum() / len(df.columns),
        "missing_by_column": missing_pct.to_dict(),
        "problematic_columns": problematic.to_dict() if len(problematic) > 0 else {},
    }


def check_duplicates(df: pd.DataFrame, subset: List[str] = None) -> dict:
    """
    Check for duplicate rows.

    Args:
        df: DataFrame to check
        subset: Columns to consider for duplicates

    Returns:
        Dict with duplicate statistics
    """
    n_duplicates = df.duplicated(subset=subset).sum()
    n_total = len(df)

    return {
        "n_duplicates": n_duplicates,
        "pct_duplicates": (n_duplicates / n_total) * 100,
        "has_duplicates": n_duplicates > 0
    }


def validate_target_distribution(
    df: pd.DataFrame,
    target_column: str,
    min_positive_pct: float = 0.05,
    max_positive_pct: float = 0.95
) -> dict:
    """
    Validate that target variable has reasonable distribution.

    Args:
        df: DataFrame containing target
        target_column: Name of target column
        min_positive_pct: Minimum % of positive class
        max_positive_pct: Maximum % of positive class

    Returns:
        Dict with target distribution statistics
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")

    value_counts = df[target_column].value_counts()
    positive_pct = value_counts.iloc[1] / len(df) if len(value_counts) > 1 else 0

    is_valid = min_positive_pct <= positive_pct <= max_positive_pct

    return {
        "positive_class_count": int(value_counts.iloc[1]) if len(value_counts) > 1 else 0,
        "positive_class_pct": positive_pct * 100,
        "negative_class_count": int(value_counts.iloc[0]),
        "negative_class_pct": (1 - positive_pct) * 100,
        "class_imbalance_ratio": value_counts.iloc[0] / value_counts.iloc[1] if len(value_counts) > 1 else 0,
        "is_balanced": is_valid,
        "warning": "Moderate class imbalance detected" if not is_valid else ""
    }


def validate_features(
    df: pd.DataFrame,
    feature_columns: List[str]
) -> dict:
    """
    Validate feature columns for modeling.

    Args:
        df: DataFrame containing features
        feature_columns: List of feature column names

    Returns:
        Dict with feature validation results
    """
    results = {
        "n_features": len(feature_columns),
        "missing_features": [],
        "non_numeric_features": [],
        "constant_features": [],
        "high_variance_features": [],
        "issues": []
    }

    # Check for missing columns
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        results["missing_features"] = missing
        results["issues"].append(f"Missing {len(missing)} features")

    # Check feature types and values
    for col in feature_columns:
        if col not in df.columns:
            continue

        # Type check
        if not pd.api.types.is_numeric_dtype(df[col]):
            results["non_numeric_features"].append(col)
            results["issues"].append(f"Feature '{col}' is not numeric")

        # Constant check
        if df[col].nunique() == 1:
            results["constant_features"].append(col)
            results["issues"].append(f"Feature '{col}' is constant (no variance)")

        # High variance check
        if pd.api.types.is_numeric_dtype(df[col]):
            cv = df[col].std() / (df[col].mean() + 1e-8)
            if cv > 100:
                results["high_variance_features"].append(col)

    results["n_valid_features"] = len(feature_columns) - len(
        set(results["missing_features"] + results["non_numeric_features"] +
            results["constant_features"])
    )

    return results


def validate_treatment_distribution(
    df: pd.DataFrame,
    treatment_column: str
) -> dict:
    """
    Validate treatment (outreach) group sizes.

    Args:
        df: DataFrame containing treatment indicator
        treatment_column: Name of treatment column

    Returns:
        Dict with treatment distribution statistics
    """
    if treatment_column not in df.columns:
        raise ValueError(f"Treatment column '{treatment_column}' not found")

    value_counts = df[treatment_column].value_counts()

    return {
        "control_group_size": int(value_counts.get(0, 0)),
        "treatment_group_size": int(value_counts.get(1, 0)),
        "control_group_pct": (value_counts.get(0, 0) / len(df)) * 100,
        "treatment_group_pct": (value_counts.get(1, 0) / len(df)) * 100,
        "imbalance_ratio": value_counts.get(0, 0) / value_counts.get(1, 1) if value_counts.get(1, 0) > 0 else 0,
    }
