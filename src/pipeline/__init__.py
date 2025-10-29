"""
Pipeline package - Data processing, feature engineering, model training, and uplift analysis.

Modules:
- data_loader: Load and validate input data
- feature_engineer: Create 36 engineered features
- model_trainer: Train logistic regression models
- uplift_engine: Calculate uplift scores and segment members
- roi_optimizer: Optimize thresholds based on ROI
"""

__all__ = [
    "data_loader",
    "feature_engineer",
    "model_trainer",
    "uplift_engine",
    "roi_optimizer"
]
