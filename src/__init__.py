"""
Churn Prediction ML Pipeline - Modular package for logistic regression and uplift modeling.

This package provides a complete ML workflow for predicting customer churn and
calculating uplift scores to optimize outreach ROI.

Modules:
- pipeline: Data loading, feature engineering, model training, uplift analysis
- serving: Model loading, prediction, member ranking
- utils: Configuration, logging, metrics, validation
"""

__version__ = "1.0.0"
__author__ = "Analytics Team"

from src.config import Config

__all__ = ["Config"]
