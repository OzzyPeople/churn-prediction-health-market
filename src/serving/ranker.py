"""
Member ranking and outreach list generation.

Ranks members by churn risk or uplift score and generates prioritized lists.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from src.config import Config
from src.utils.logger import PipelineLogger

logger = PipelineLogger.get_logger(__name__)


class Ranker:
    """Rank members and generate outreach lists."""

    def __init__(self, config: Config = None):
        """
        Initialize Ranker.

        Args:
            config: Configuration object
        """
        self.config = config or Config

    @staticmethod
    def rank_by_churn_risk(predictions_df: pd.DataFrame,
                          churn_proba_column: str = None,
                          member_id_column: str = "member_id") -> pd.DataFrame:
        """
        Rank members by churn probability (descending).

        Args:
            predictions_df: DataFrame with predictions
            churn_proba_column: Name of churn probability column (auto-detect if None)
            member_id_column: Name of member ID column

        Returns:
            Ranked DataFrame with rank column
        """
        # Auto-detect churn probability column if not provided
        if churn_proba_column is None:
            # Try common column names
            for col in ["prob_churn", "prob_churn_no_outreach", "churn_proba"]:
                if col in predictions_df.columns:
                    churn_proba_column = col
                    break
            if churn_proba_column is None:
                raise ValueError("Could not find churn probability column. Tried: prob_churn, prob_churn_no_outreach, churn_proba")

        logger.info("Ranking members by churn risk...")

        ranked = predictions_df.copy().sort_values(
            churn_proba_column, ascending=False
        ).reset_index(drop=True)

        ranked["rank"] = range(1, len(ranked) + 1)
        ranked["risk_percentile"] = (ranked["rank"] / len(ranked)) * 100

        # Assign risk categories
        ranked["risk_category"] = pd.cut(
            ranked[churn_proba_column],
            bins=[0, 0.2, 0.4, 0.6, 1.0],
            labels=["Low Risk", "Moderate Risk", "High Risk", "Critical Risk"],
            include_lowest=True
        )

        logger.info(f"Top 5 members by churn risk:")
        for idx, row in ranked.head(5).iterrows():
            logger.info(f"  {row.get(member_id_column, 'N/A')}: {row[churn_proba_column]:.4f}")

        return ranked

    @staticmethod
    def rank_by_uplift(predictions_df: pd.DataFrame,
                      uplift_column: str = "uplift_score",
                      member_id_column: str = "member_id") -> pd.DataFrame:
        """
        Rank members by uplift score (descending).

        Args:
            predictions_df: DataFrame with predictions
            uplift_column: Name of uplift score column
            member_id_column: Name of member ID column

        Returns:
            Ranked DataFrame with rank column
        """
        logger.info("Ranking members by uplift score...")

        ranked = predictions_df.copy().sort_values(
            uplift_column, ascending=False
        ).reset_index(drop=True)

        ranked["rank"] = range(1, len(ranked) + 1)

        logger.info(f"Top 5 members by uplift:")
        for idx, row in ranked.head(5).iterrows():
            logger.info(f"  {row.get(member_id_column, 'N/A')}: {row[uplift_column]:.4f}")

        return ranked

    @staticmethod
    def get_top_n(ranked_df: pd.DataFrame,
                 n: int,
                 strategy: str = "churn_risk") -> pd.DataFrame:
        """
        Get top N members from ranked list.

        Args:
            ranked_df: Ranked DataFrame
            n: Number of members to select
            strategy: "churn_risk", "uplift", or "combined"

        Returns:
            Top N members
        """
        logger.info(f"Selecting top {n:,} members (strategy: {strategy})")

        if n > len(ranked_df):
            logger.warning(f"Requested {n:,} members but only {len(ranked_df):,} available")
            n = len(ranked_df)

        top_n = ranked_df.head(n).copy()
        logger.info(f"Selected {len(top_n):,} members")

        return top_n

    def get_outreach_list(self,
                         predictions_df: pd.DataFrame,
                         segment_filter: str = "Persuadables") -> pd.DataFrame:
        """
        Generate outreach list for target segment (default: Persuadables only).

        Persuadables = High uplift + High baseline churn risk (TARGET SEGMENT)

        Args:
            predictions_df: DataFrame with predictions and segment column
            segment_filter: Segment to target (default: "Persuadables")

        Returns:
            Filtered members ranked by churn probability
        """
        logger.info(f"Generating outreach list (segment: {segment_filter})...")

        # Filter to target segment
        if "segment" not in predictions_df.columns:
            raise ValueError("DataFrame must contain 'segment' column")

        filtered = predictions_df[predictions_df["segment"] == segment_filter].copy()

        if len(filtered) == 0:
            logger.warning(f"No members found in segment: {segment_filter}")
            return filtered

        # Rank by churn probability
        ranked = self.rank_by_churn_risk(filtered)

        logger.info(f"Outreach list generated: {len(ranked):,} members ({segment_filter})")

        return ranked.reset_index(drop=True)

    @staticmethod
    def add_context(outreach_df: pd.DataFrame,
                   context_df: pd.DataFrame,
                   on: str = "member_id") -> pd.DataFrame:
        """
        Add context columns to outreach list.

        Args:
            outreach_df: Outreach list
            context_df: Context data (tenure, engagement, etc.)
            on: Column to join on

        Returns:
            Outreach list with context
        """
        logger.info(f"Adding context from {len(context_df):,} records...")

        merged = outreach_df.merge(context_df, on=on, how="left")

        logger.info(f"Merged context. Shape: {merged.shape}")

        return merged

    @staticmethod
    def segment_by_risk(ranked_df: pd.DataFrame,
                       churn_column: str = "prob_churn") -> pd.DataFrame:
        """
        Segment ranked list by risk category.

        Args:
            ranked_df: Ranked DataFrame
            churn_column: Name of churn probability column

        Returns:
            DataFrame with segment labels
        """
        segmented = ranked_df.copy()

        segmented["segment"] = pd.cut(
            segmented[churn_column],
            bins=[0, 0.2, 0.4, 0.6, 1.0],
            labels=["Low", "Moderate", "High", "Critical"],
            include_lowest=True
        )

        segment_counts = segmented["segment"].value_counts()
        logger.info(f"Segmentation: {dict(segment_counts)}")

        return segmented

    @staticmethod
    def export_outreach_list(outreach_df: pd.DataFrame,
                            output_path: Path,
                            include_columns: Optional[list] = None) -> None:
        """
        Export outreach list to CSV.

        Args:
            outreach_df: Outreach DataFrame
            output_path: Path to save CSV
            include_columns: Specific columns to include (None = all)
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if include_columns is not None:
            export_df = outreach_df[include_columns]
        else:
            export_df = outreach_df

        export_df.to_csv(output_path, index=False)

        logger.info(f"Outreach list exported to {output_path}")
        logger.info(f"  Records: {len(export_df):,}")
        logger.info(f"  Columns: {len(export_df.columns)}")

    @staticmethod
    def summary_statistics(outreach_df: pd.DataFrame) -> dict:
        """
        Calculate summary statistics for outreach list.

        Args:
            outreach_df: Outreach DataFrame

        Returns:
            Dict with summary statistics
        """
        stats = {
            "n_members": len(outreach_df),
            "n_columns": len(outreach_df.columns),
        }

        # Add numeric column statistics
        numeric_cols = outreach_df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            stats[f"{col}_mean"] = outreach_df[col].mean()
            stats[f"{col}_std"] = outreach_df[col].std()
            stats[f"{col}_min"] = outreach_df[col].min()
            stats[f"{col}_max"] = outreach_df[col].max()

        return stats
