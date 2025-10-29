"""
Data loading and preprocessing for the churn prediction pipeline.

Loads data from CSV files and performs initial validation.
"""

from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from src.config import Config
from src.utils.logger import PipelineLogger
from src.utils.validators import (
    validate_dataframe, check_missing_values, check_duplicates,
    validate_target_distribution, validate_treatment_distribution
)

logger = PipelineLogger.get_logger(__name__)


class DataLoader:
    """Load and preprocess data from CSV files."""

    def __init__(self, config: Config = None):
        """
        Initialize DataLoader.

        Args:
            config: Configuration object (uses global Config if None)
        """
        self.config = config or Config
        self.data = {}

    def load_all_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all required data files.

        Returns:
            Tuple of (churn_labels, web_visits, app_usage, claims)
        """
        logger.info("Loading all data files...")

        churn_labels = self.load_churn_labels()
        web_visits = self.load_web_visits()
        app_usage = self.load_app_usage()
        claims = self.load_claims()

        logger.info(f"Loaded {len(churn_labels):,} members with labels")
        logger.info(f"Loaded {len(web_visits):,} web visits")
        logger.info(f"Loaded {len(app_usage):,} app sessions")
        logger.info(f"Loaded {len(claims):,} claims")

        self.data = {
            "churn_labels": churn_labels,
            "web_visits": web_visits,
            "app_usage": app_usage,
            "claims": claims
        }

        return churn_labels, web_visits, app_usage, claims

    def load_churn_labels(self) -> pd.DataFrame:
        """Load churn labels and treatment indicators."""
        logger.info(f"Loading {self.config.Files.CHURN_LABELS}")
        df = pd.read_csv(self.config.Files.CHURN_LABELS)

        # Validate
        required_cols = [self.config.Data.MEMBER_ID_COLUMN,
                        self.config.Data.TARGET_COLUMN,
                        self.config.Data.TREATMENT_COLUMN]
        validate_dataframe(df, required_cols)

        # Check data quality
        missing_check = check_missing_values(df)
        if missing_check["total_missing_pct"] > 0:
            logger.warning(f"Missing values detected: {missing_check}")

        target_check = validate_target_distribution(df, self.config.Data.TARGET_COLUMN)
        logger.info(f"Target distribution: {target_check['positive_class_pct']:.2f}% churn")

        treatment_check = validate_treatment_distribution(df, self.config.Data.TREATMENT_COLUMN)
        logger.info(f"Treatment distribution: {treatment_check['treatment_group_pct']:.2f}% treated")

        return df

    def load_web_visits(self) -> pd.DataFrame:
        """Load web visit data."""
        logger.info(f"Loading {self.config.Files.WEB_VISITS}")
        df = pd.read_csv(self.config.Files.WEB_VISITS)

        required_cols = [self.config.Data.MEMBER_ID_COLUMN, "url", "timestamp"]
        validate_dataframe(df, required_cols)

        # Clean timestamps
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        logger.info(f"Web visits shape: {df.shape}")
        return df

    def load_app_usage(self) -> pd.DataFrame:
        """Load app usage data."""
        logger.info(f"Loading {self.config.Files.APP_USAGE}")
        df = pd.read_csv(self.config.Files.APP_USAGE)

        required_cols = [self.config.Data.MEMBER_ID_COLUMN, "event_type", "timestamp"]
        validate_dataframe(df, required_cols)

        # Clean timestamps
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        logger.info(f"App usage shape: {df.shape}")
        return df

    def load_claims(self) -> pd.DataFrame:
        """Load claims data."""
        logger.info(f"Loading {self.config.Files.CLAIMS}")
        df = pd.read_csv(self.config.Files.CLAIMS)

        required_cols = [self.config.Data.MEMBER_ID_COLUMN, "icd_code"]
        validate_dataframe(df, required_cols)

        # Clean dates if present
        if "diagnosis_date" in df.columns:
            df["diagnosis_date"] = pd.to_datetime(df["diagnosis_date"], errors="coerce")

        logger.info(f"Claims shape: {df.shape}")
        return df

    def merge_data(self,
                  churn_labels: pd.DataFrame,
                  web_visits: pd.DataFrame,
                  app_usage: pd.DataFrame,
                  claims: pd.DataFrame) -> pd.DataFrame:
        """
        Merge all data sources.

        Args:
            churn_labels: Churn labels
            web_visits: Web visit data
            app_usage: App usage data
            claims: Claims data

        Returns:
            Merged DataFrame with all member information
        """
        logger.info("Merging data sources...")

        # Start with churn labels
        merged = churn_labels.copy()

        # All data is already aggregated by pipeline features,
        # but we can add raw features if needed
        logger.info(f"Merged dataset shape: {merged.shape}")
        return merged

    @staticmethod
    def create_member_feature_matrix(
        churn_labels: pd.DataFrame,
        web_visits: pd.DataFrame,
        app_usage: pd.DataFrame,
        claims: pd.DataFrame,
        observation_days: int = 14
    ) -> pd.DataFrame:
        """
        Create feature matrix for members.

        Args:
            churn_labels: Churn labels
            web_visits: Web visit data
            app_usage: App usage data
            claims: Claims data
            observation_days: Number of days in observation window

        Returns:
            DataFrame with member features
        """
        logger.info(f"Creating feature matrix ({observation_days} day window)...")

        # Initialize with churn labels
        feature_df = churn_labels[[
            "member_id", "churn", "outreach"
        ]].copy()

        # Note: Feature engineering is done in feature_engineer.py
        # This function prepares the base structure

        logger.info(f"Feature matrix shape: {feature_df.shape}")
        return feature_df

    def split_by_treatment(self,
                          df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data by treatment status.

        Args:
            df: DataFrame with treatment column

        Returns:
            Tuple of (control_group, treatment_group)
        """
        control = df[df[self.config.Data.TREATMENT_COLUMN] == 0].copy()
        treatment = df[df[self.config.Data.TREATMENT_COLUMN] == 1].copy()

        logger.info(f"Control group: {len(control):,} members")
        logger.info(f"Treatment group: {len(treatment):,} members")

        return control, treatment
