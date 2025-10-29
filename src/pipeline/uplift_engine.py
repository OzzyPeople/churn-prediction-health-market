"""
Uplift modeling for the churn prediction pipeline.

Two-model approach: train separate models on control and treatment groups,
then calculate uplift scores and segment members.
"""

from pathlib import Path
from typing import Tuple
import pandas as pd
import numpy as np

from src.config import Config
from src.utils.logger import PipelineLogger
from src.pipeline.model_trainer import ModelTrainer

logger = PipelineLogger.get_logger(__name__)


class UpliftEngine:
    """Calculate uplift scores and segment members."""

    def __init__(self, config: Config = None):
        """
        Initialize UpliftEngine.

        Args:
            config: Configuration object
        """
        self.config = config or Config
        self.control_model = ModelTrainer(config)
        self.treatment_model = ModelTrainer(config)
        self.uplift_ranking = None

    def train_models(self,
                    X_control: np.ndarray,
                    y_control: np.ndarray,
                    X_treatment: np.ndarray,
                    y_treatment: np.ndarray,
                    feature_names: list = None) -> Tuple[dict, dict]:
        """
        Train separate models for control and treatment groups.

        Args:
            X_control: Control group features
            y_control: Control group targets
            X_treatment: Treatment group features
            y_treatment: Treatment group targets
            feature_names: List of feature names

        Returns:
            Tuple of (control_results, treatment_results)
        """
        logger.info("Training two-model uplift approach...")

        # Train control model
        logger.info(f"Training control model ({len(X_control):,} members)...")
        self.control_model.train_model(X_control, y_control, feature_names)

        # Train treatment model
        logger.info(f"Training treatment model ({len(X_treatment):,} members)...")
        self.treatment_model.train_model(X_treatment, y_treatment, feature_names)

        return {
            "n_samples": len(X_control),
            "positive_rate": (y_control == 1).mean()
        }, {
            "n_samples": len(X_treatment),
            "positive_rate": (y_treatment == 1).mean()
        }

    def calculate_uplift_scores(self,
                               X_all: np.ndarray,
                               member_ids: np.ndarray,
                               actual_churn: np.ndarray = None,
                               received_outreach: np.ndarray = None) -> pd.DataFrame:
        """
        Calculate uplift scores for all members.

        Uplift = P(churn | no outreach) - P(churn | with outreach)

        Args:
            X_all: Features for all members
            member_ids: Member ID array
            actual_churn: Actual churn labels (optional)
            received_outreach: Actual outreach received (optional)

        Returns:
            DataFrame with uplift scores and analysis
        """
        logger.info(f"Calculating uplift scores for {len(X_all):,} members...")

        # Predict under both scenarios
        prob_churn_no_outreach = self.control_model.predict_proba(X_all)
        prob_churn_with_outreach = self.treatment_model.predict_proba(X_all)

        # Calculate uplift
        uplift_scores = prob_churn_no_outreach - prob_churn_with_outreach

        # Create ranking DataFrame
        self.uplift_ranking = pd.DataFrame({
            "member_id": member_ids,
            "prob_churn_no_outreach": prob_churn_no_outreach,
            "prob_churn_with_outreach": prob_churn_with_outreach,
            "uplift_score": uplift_scores,
        }).sort_values("uplift_score", ascending=False).reset_index(drop=True)

        # Add optional columns
        if actual_churn is not None:
            self.uplift_ranking["actual_churn"] = actual_churn
        if received_outreach is not None:
            self.uplift_ranking["received_outreach"] = received_outreach

        logger.info(f"Uplift score stats:")
        logger.info(f"  Mean: {uplift_scores.mean():.4f}")
        logger.info(f"  Median: {np.median(uplift_scores):.4f}")
        logger.info(f"  Std: {uplift_scores.std():.4f}")
        logger.info(f"  Min: {uplift_scores.min():.4f}")
        logger.info(f"  Max: {uplift_scores.max():.4f}")

        return self.uplift_ranking

    def segment_members(self,
                       uplift_ranking: pd.DataFrame = None,
                       uplift_threshold: float = None,
                       baseline_threshold: float = None) -> pd.DataFrame:
        """
        Segment members into four uplift categories.

        Args:
            uplift_ranking: DataFrame with uplift scores
            uplift_threshold: Custom uplift threshold (overrides config)
            baseline_threshold: Custom baseline threshold (overrides config)

        Returns:
            DataFrame with segment labels
        """
        logger.info("Segmenting members...")

        if uplift_ranking is None:
            if self.uplift_ranking is None:
                raise ValueError("No uplift ranking available. Call calculate_uplift_scores() first.")
            uplift_ranking = self.uplift_ranking.copy()
        else:
            uplift_ranking = uplift_ranking.copy()

        # Auto-detect baseline risk column name
        baseline_col = None
        for col in ["prob_churn_no_outreach", "prob_churn"]:
            if col in uplift_ranking.columns:
                baseline_col = col
                break

        if baseline_col is None:
            raise ValueError("Could not find baseline churn probability column. Tried: prob_churn_no_outreach, prob_churn")

        # Use provided thresholds or config defaults
        if uplift_threshold is None:
            uplift_threshold = self.config.Uplift.PERSUADABLES_UPLIFT_MIN
        if baseline_threshold is None:
            baseline_threshold = self.config.Uplift.PERSUADABLES_BASELINE_MIN

        def classify_segment(row):
            """Classify member into segment."""
            uplift = row["uplift_score"]
            prob_no_outreach = row[baseline_col]

            # Sleeping Dogs (negative uplift)
            if uplift < self.config.Uplift.SLEEPING_DOGS_UPLIFT_MAX:
                return "Sleeping Dogs"

            # Persuadables (high uplift + high baseline risk)
            if uplift > uplift_threshold and prob_no_outreach > baseline_threshold:
                return "Persuadables"

            # Sure Things (low baseline risk + low uplift)
            if prob_no_outreach < self.config.Uplift.SURE_THINGS_BASELINE_MAX and uplift < self.config.Uplift.SURE_THINGS_UPLIFT_MAX:
                return "Sure Things"

            # Lost Causes (high baseline risk + low uplift)
            if prob_no_outreach > self.config.Uplift.LOST_CAUSES_BASELINE_MIN and uplift < self.config.Uplift.LOST_CAUSES_UPLIFT_MAX:
                return "Lost Causes"

            # Uncertain
            return "Uncertain"

        uplift_ranking["segment"] = uplift_ranking.apply(classify_segment, axis=1)

        segment_counts = uplift_ranking["segment"].value_counts()
        logger.info(f"Segment distribution:")
        for segment, count in segment_counts.items():
            pct = (count / len(uplift_ranking)) * 100
            logger.info(f"  {segment}: {count:,} ({pct:.1f}%)")

        return uplift_ranking

    def analyze_segments(self, uplift_ranking: pd.DataFrame = None) -> dict:
        """
        Analyze characteristics of each segment.

        Args:
            uplift_ranking: DataFrame with segments

        Returns:
            Dict with segment analysis
        """
        if uplift_ranking is None:
            if self.uplift_ranking is None:
                raise ValueError("No uplift ranking available.")
            uplift_ranking = self.uplift_ranking

        # Auto-detect baseline risk column name
        baseline_col = None
        for col in ["prob_churn_no_outreach", "prob_churn"]:
            if col in uplift_ranking.columns:
                baseline_col = col
                break

        # Auto-detect treatment effect column name
        treatment_col = None
        for col in ["prob_churn_with_outreach"]:
            if col in uplift_ranking.columns:
                treatment_col = col
                break

        analysis = {}

        for segment in uplift_ranking["segment"].unique():
            segment_data = uplift_ranking[uplift_ranking["segment"] == segment]

            analysis[segment] = {
                "count": len(segment_data),
                "pct": (len(segment_data) / len(uplift_ranking)) * 100,
                "avg_uplift_score": segment_data["uplift_score"].mean(),
            }

            # Add baseline risk if available
            if baseline_col is not None:
                analysis[segment]["avg_baseline_risk"] = segment_data[baseline_col].mean()

            # Add treatment effect if available
            if treatment_col is not None:
                analysis[segment]["avg_treatment_effect"] = segment_data[treatment_col].mean()

            if "actual_churn" in segment_data.columns:
                analysis[segment]["actual_churn_rate"] = segment_data["actual_churn"].mean()

        return analysis

    def get_recommendation(self,
                          uplift_ranking: pd.DataFrame = None,
                          strategy: str = "balanced") -> pd.DataFrame:
        """
        Get recommended outreach list based on strategy.

        Args:
            uplift_ranking: DataFrame with uplift scores
            strategy: "max_roi", "max_benefit", or "balanced"

        Returns:
            Filtered DataFrame with recommended members
        """
        if uplift_ranking is None:
            if self.uplift_ranking is None:
                raise ValueError("No uplift ranking available.")
            uplift_ranking = self.uplift_ranking

        # Get thresholds from config
        rec = self.config.ROI.RECOMMENDATIONS.get(strategy)
        if rec is None:
            raise ValueError(f"Unknown strategy: {strategy}")

        uplift_thresh = rec["uplift_threshold"]
        baseline_thresh = rec["baseline_threshold"]

        # Filter
        recommended = uplift_ranking[
            (uplift_ranking["uplift_score"] > uplift_thresh) &
            (uplift_ranking["prob_churn_no_outreach"] > baseline_thresh)
        ].copy()

        logger.info(f"Strategy: {strategy}")
        logger.info(f"  Uplift threshold: {uplift_thresh:.3f}")
        logger.info(f"  Baseline threshold: {baseline_thresh:.3f}")
        logger.info(f"  Members recommended: {len(recommended):,}")
        logger.info(f"  Expected prevented churn: {recommended['uplift_score'].sum():.0f}")

        return recommended

    def save_models(self, control_model_path: Path, control_scaler_path: Path,
                   treatment_model_path: Path, treatment_scaler_path: Path) -> None:
        """
        Save control and treatment models.

        Args:
            control_model_path: Path to control model
            control_scaler_path: Path to control scaler
            treatment_model_path: Path to treatment model
            treatment_scaler_path: Path to treatment scaler
        """
        self.control_model.save_model(control_model_path, control_scaler_path)
        self.treatment_model.save_model(treatment_model_path, treatment_scaler_path)
        logger.info("Control and treatment models saved")
