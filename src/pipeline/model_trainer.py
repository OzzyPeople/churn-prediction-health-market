"""
Model training for the churn prediction pipeline.

Trains logistic regression models for churn prediction.
"""

from pathlib import Path
from typing import Tuple, Optional
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.utils.logger import PipelineLogger
from src.utils.metrics import (
    calculate_auc, calculate_roc_curve, analyze_predictions_by_threshold,
    find_optimal_threshold
)

logger = PipelineLogger.get_logger(__name__)


class ModelTrainer:
    """Train logistic regression models for churn prediction."""

    def __init__(self, config: Config = None):
        """
        Initialize ModelTrainer.

        Args:
            config: Configuration object
        """
        self.config = config or Config
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.feature_coefficients = None

    def train_model(self,
                   X: np.ndarray,
                   y: np.ndarray,
                   feature_names: list = None) -> Tuple[LogisticRegression, StandardScaler]:
        """
        Train logistic regression model.

        Args:
            X: Feature matrix
            y: Target vector
            feature_names: List of feature names

        Returns:
            Tuple of (trained_model, scaler)
        """
        logger.info("Training logistic regression model...")

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Train model
        model = LogisticRegression(
            class_weight=self.config.Model.CLASS_WEIGHT,
            max_iter=self.config.Model.MAX_ITER,
            solver=self.config.Model.SOLVER,
            random_state=self.config.Model.RANDOM_STATE
        )
        model.fit(X_scaled, y)

        # Store model info
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]

        # Calculate feature coefficients
        self.feature_coefficients = pd.DataFrame({
            "feature": self.feature_names,
            "coefficient": model.coef_[0],
            "abs_coefficient": np.abs(model.coef_[0])
        }).sort_values("abs_coefficient", ascending=False)

        logger.info(f"Model trained with {X.shape[1]} features")
        logger.info(f"Model intercept: {model.intercept_[0]:.4f}")

        return model, scaler

    def evaluate_model(self,
                      X_test: np.ndarray,
                      y_test: np.ndarray,
                      X_train: np.ndarray = None,
                      y_train: np.ndarray = None) -> dict:
        """
        Evaluate model performance.

        Args:
            X_test: Test features
            y_test: Test targets
            X_train: Train features (optional, for train-test comparison)
            y_train: Train targets (optional)

        Returns:
            Dict with evaluation metrics
        """
        logger.info("Evaluating model...")

        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained. Call train_model() first.")

        # Predict
        X_test_scaled = self.scaler.transform(X_test)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        y_pred = self.model.predict(X_test_scaled)

        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = (y_pred == y_test).mean()

        results = {
            "test_auc": auc,
            "test_accuracy": accuracy,
            "n_test_samples": len(y_test),
            "test_positive_class_pct": (y_test == 1).mean() * 100,
        }

        # Optional: train metrics
        if X_train is not None and y_train is not None:
            X_train_scaled = self.scaler.transform(X_train)
            y_train_pred_proba = self.model.predict_proba(X_train_scaled)[:, 1]
            train_auc = roc_auc_score(y_train, y_train_pred_proba)
            results["train_auc"] = train_auc
            results["train_test_auc_gap"] = train_auc - auc

        logger.info(f"Test AUC: {auc:.4f}")
        if "train_auc" in results:
            logger.info(f"Train AUC: {results['train_auc']:.4f}")

        return results

    def cross_validate(self,
                      X: np.ndarray,
                      y: np.ndarray,
                      cv_folds: int = 5) -> dict:
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target vector
            cv_folds: Number of folds

        Returns:
            Dict with CV results
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation...")

        # Scale features
        X_scaled = self.scaler.transform(X) if self.scaler else StandardScaler().fit_transform(X)

        # CV
        model = LogisticRegression(
            class_weight=self.config.Model.CLASS_WEIGHT,
            max_iter=self.config.Model.MAX_ITER,
            solver=self.config.Model.SOLVER,
            random_state=self.config.Model.RANDOM_STATE
        )

        cv_scores = cross_val_score(model, X_scaled, y, cv=cv_folds, scoring="roc_auc")

        results = {
            "cv_folds": cv_folds,
            "cv_scores": cv_scores.tolist(),
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "cv_min": cv_scores.min(),
            "cv_max": cv_scores.max(),
        }

        logger.info(f"CV mean AUC: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})")

        return results

    def find_optimal_outreach_size(self,
                                  y_test: np.ndarray,
                                  y_pred_proba: np.ndarray,
                                  outreach_sizes: list = None) -> pd.DataFrame:
        """
        Find optimal outreach list size based on metrics.

        Args:
            y_test: True labels
            y_pred_proba: Predicted probabilities
            outreach_sizes: List of sizes to test

        Returns:
            DataFrame with metrics at each size
        """
        logger.info("Finding optimal outreach size...")

        if outreach_sizes is None:
            outreach_sizes = [50, 100, 500, 1000, 2000, 5000]

        results = []
        n_total = len(y_test)

        for size in outreach_sizes:
            if size > n_total:
                continue

            # Get top size by probability
            top_indices = np.argsort(y_pred_proba)[-size:]
            top_labels = y_test[top_indices]

            n_positives = (top_labels == 1).sum()
            precision = n_positives / size
            recall = n_positives / (y_test == 1).sum()
            f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

            results.append({
                "outreach_size": size,
                "n_churners_found": n_positives,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "pct_population": (size / n_total) * 100
            })

        results_df = pd.DataFrame(results)
        optimal_f1_idx = results_df["f1"].idxmax()
        optimal_size = results_df.loc[optimal_f1_idx, "outreach_size"]

        logger.info(f"Optimal outreach size: {optimal_size} (F1={results_df.loc[optimal_f1_idx, 'f1']:.4f})")

        return results_df

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get most important features based on coefficients.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature importance
        """
        if self.feature_coefficients is None:
            raise ValueError("Model not trained. Call train_model() first.")

        return self.feature_coefficients.head(top_n)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Make probability predictions.

        Args:
            X: Feature matrix

        Returns:
            Predicted probabilities
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained. Call train_model() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make binary predictions.

        Args:
            X: Feature matrix

        Returns:
            Predicted labels (0 or 1)
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained. Call train_model() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def save_model(self, model_path: Path, scaler_path: Path) -> None:
        """
        Save trained model and scaler.

        Args:
            model_path: Path to save model
            scaler_path: Path to save scaler
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained. Call train_model() first.")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(self.model, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

        logger.info(f"Model saved to {model_path}")
        logger.info(f"Scaler saved to {scaler_path}")

    def load_model(self, model_path: Path, scaler_path: Path) -> None:
        """
        Load trained model and scaler.

        Args:
            model_path: Path to model file
            scaler_path: Path to scaler file
        """
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        logger.info(f"Model loaded from {model_path}")
        logger.info(f"Scaler loaded from {scaler_path}")
