"""
Prediction serving for churn and uplift models.

Makes predictions for churn risk and uplift scores.
"""

import numpy as np
import pandas as pd
from typing import Union, Tuple

from src.config import Config
from src.utils.logger import PipelineLogger
from src.serving.model_loader import ModelLoader

logger = PipelineLogger.get_logger(__name__)


class Predictor:
    """Make churn and uplift predictions."""

    def __init__(self, config: Config = None):
        """
        Initialize Predictor.

        Args:
            config: Configuration object
        """
        self.config = config or Config
        self.loader = ModelLoader(config)
        self.model = None
        self.scaler = None
        self.control_model = None
        self.control_scaler = None
        self.treatment_model = None
        self.treatment_scaler = None

    def load_models(self):
        """Load all models."""
        self.model, self.scaler = self.loader.load_churn_model()
        (self.control_model, self.control_scaler,
         self.treatment_model, self.treatment_scaler) = self.loader.load_uplift_models()
        logger.info("All models loaded")

    def predict_churn_probability(self,
                                 X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict churn probability.

        Args:
            X: Feature matrix or DataFrame

        Returns:
            Predicted probabilities (0-1)
        """
        if self.model is None or self.scaler is None:
            self.load_models()

        if isinstance(X, pd.DataFrame):
            X = X.values

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict_churn_label(self,
                           X: Union[np.ndarray, pd.DataFrame],
                           threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary churn label.

        Args:
            X: Feature matrix
            threshold: Classification threshold

        Returns:
            Binary predictions (0 or 1)
        """
        proba = self.predict_churn_probability(X)
        return (proba >= threshold).astype(int)

    def predict_uplift_score(self,
                            X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict uplift scores.

        Uplift = P(churn|no outreach) - P(churn|with outreach)

        Args:
            X: Feature matrix

        Returns:
            Uplift scores
        """
        if (self.control_model is None or self.control_scaler is None or
            self.treatment_model is None or self.treatment_scaler is None):
            self.load_models()

        if isinstance(X, pd.DataFrame):
            X = X.values

        # Predict under both scenarios
        X_control_scaled = self.control_scaler.transform(X)
        prob_churn_no_outreach = self.control_model.predict_proba(X_control_scaled)[:, 1]

        X_treatment_scaled = self.treatment_scaler.transform(X)
        prob_churn_with_outreach = self.treatment_model.predict_proba(X_treatment_scaled)[:, 1]

        # Calculate uplift
        return prob_churn_no_outreach - prob_churn_with_outreach

    def predict_both(self,
                    X: Union[np.ndarray, pd.DataFrame]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict both churn probability and uplift score.

        Args:
            X: Feature matrix

        Returns:
            Tuple of (churn_probability, uplift_score)
        """
        churn_proba = self.predict_churn_probability(X)
        uplift_score = self.predict_uplift_score(X)
        return churn_proba, uplift_score

    def batch_predict(self,
                     df: pd.DataFrame,
                     feature_columns: list,
                     member_id_column: str = "member_id") -> pd.DataFrame:
        """
        Make batch predictions on a DataFrame.

        Args:
            df: Input DataFrame with features
            feature_columns: List of feature column names
            member_id_column: Name of member ID column

        Returns:
            DataFrame with predictions
        """
        logger.info(f"Making batch predictions for {len(df):,} members...")

        X = df[feature_columns].values

        # Make predictions
        churn_proba = self.predict_churn_probability(X)
        uplift_score = self.predict_uplift_score(X)

        # Create result DataFrame
        result = pd.DataFrame({
            "prob_churn": churn_proba,
            "uplift_score": uplift_score,
        })

        if member_id_column in df.columns:
            result.insert(0, "member_id", df[member_id_column].values)

        logger.info(f"Predictions complete. Mean churn prob: {churn_proba.mean():.4f}")

        return result
