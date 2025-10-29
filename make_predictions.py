"""
Example: Make predictions using trained models.

This script demonstrates how to:
1. Load trained models
2. Make churn and uplift predictions
3. Rank members by risk/uplift
4. Generate outreach lists
"""

import sys
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.pipeline.data_loader import DataLoader
from src.pipeline.feature_engineer import FeatureEngineer
from src.pipeline.uplift_engine import UpliftEngine
from src.serving.predictor import Predictor
from src.serving.ranker import Ranker
from src.utils.logger import PipelineLogger

logger = PipelineLogger.get_logger(__name__)


def main():
    """Run the prediction pipeline."""

    logger.info("=" * 70)
    logger.info("CHURN PREDICTION - MAKING PREDICTIONS")
    logger.info("=" * 70)

    # Initialize configuration
    config = Config()
    config.validate()

    # ============================================================================
    # STEP 1: LOAD DATA
    # ============================================================================

    logger.info("\nSTEP 1: LOADING DATA")
    logger.info("-" * 70)

    loader = DataLoader(config)
    churn_labels, web_visits, app_usage, claims = loader.load_all_data()

    # ============================================================================
    # STEP 2: ENGINEER FEATURES
    # ============================================================================

    logger.info("\nSTEP 2: ENGINEERING FEATURES")
    logger.info("-" * 70)

    # Create base feature DataFrame
    feature_df = churn_labels[["member_id", "churn", "outreach"]].copy()
    feature_df = feature_df.set_index("member_id")

    # Engineer all features
    engineer = FeatureEngineer(config)
    feature_df = engineer.engineer_all_features(
        feature_df, web_visits, app_usage, claims
    )

    # Fill missing values
    feature_df = engineer.fill_missing_values(feature_df, strategy="zero")

    # Get feature columns (exclude target and treatment)
    feature_columns = [col for col in feature_df.columns
                      if col not in ["churn", "outreach"]]

    logger.info(f"Feature matrix shape: {feature_df.shape}")

    # ============================================================================
    # STEP 3: LOAD MODELS AND MAKE PREDICTIONS
    # ============================================================================

    logger.info("\nSTEP 3: MAKING PREDICTIONS")
    logger.info("-" * 70)

    # Initialize predictor
    predictor = Predictor(config)
    predictor.load_models()

    # Make predictions
    X = feature_df[feature_columns].values
    churn_proba = predictor.predict_churn_probability(X)
    uplift_score = predictor.predict_uplift_score(X)

    # Create predictions DataFrame
    predictions_df = pd.DataFrame({
        "member_id": feature_df.index,
        "prob_churn": churn_proba,
        "uplift_score": uplift_score,
        "actual_churn": feature_df["churn"].values,
        "received_outreach": feature_df["outreach"].values
    })

    logger.info(f"Predictions complete: {len(predictions_df):,} members")
    logger.info(f"Mean churn probability: {churn_proba.mean():.4f}")
    logger.info(f"Mean uplift score: {uplift_score.mean():.4f}")

    # ============================================================================
    # STEP 4: RANK MEMBERS AND GENERATE OUTREACH LIST
    # ============================================================================

    logger.info("\nSTEP 4: RANKING AND GENERATING OUTREACH LIST")
    logger.info("-" * 70)

    ranker = Ranker(config)

    # Rank by churn risk
    ranked_churn = ranker.rank_by_churn_risk(predictions_df)
    logger.info(f"Ranked by churn risk: {len(ranked_churn):,} members")

    # Rank by uplift
    ranked_uplift = ranker.rank_by_uplift(predictions_df)
    logger.info(f"Ranked by uplift: {len(ranked_uplift):,} members")

    # ============================================================================
    # STEP 5: SEGMENT MEMBERS BY UPLIFT
    # ============================================================================

    logger.info("\nSTEP 5: SEGMENTING MEMBERS BY UPLIFT")
    logger.info("-" * 70)

    # Segment members using uplift engine
    uplift = UpliftEngine(config)
    segmented_df = uplift.segment_members(predictions_df)

    segment_analysis = uplift.analyze_segments(segmented_df)
    for segment, analysis in segment_analysis.items():
        logger.info(f"{segment}: {analysis['count']:,} members ({analysis['pct']:.1f}%)")

    # ============================================================================
    # STEP 6: GENERATE PERSUADABLES OUTREACH LIST
    # ============================================================================

    logger.info("\nSTEP 6: GENERATING PERSUADABLES OUTREACH LIST")
    logger.info("-" * 70)

    # Generate outreach list: Persuadables only
    outreach_list = ranker.get_outreach_list(segmented_df, segment_filter="Persuadables")
    logger.info(f"Generated outreach list: {len(outreach_list):,} members (Persuadables)")

    # ============================================================================
    # STEP 7: FILTER TO HIGH + CRITICAL RISK ONLY
    # ============================================================================

    logger.info("\nSTEP 7: FILTERING TO HIGH + CRITICAL RISK")
    logger.info("-" * 70)

    original_count = len(outreach_list)
    outreach_list = outreach_list[
        outreach_list["risk_category"].isin(["High Risk", "Critical Risk"])
    ].copy()

    logger.info(f"Original outreach list: {original_count:,} members")
    logger.info(f"Filtered (High + Critical): {len(outreach_list):,} members")

    # ============================================================================
    # STEP 8: SAVE RESULTS
    # ============================================================================

    logger.info("\nSTEP 8: SAVING RESULTS")
    logger.info("-" * 70)

    # Save full ranking
    ranked_churn.to_csv(config.Files.FULL_RANKING, index=False)
    logger.info(f"Saved full ranking to {config.Files.FULL_RANKING}")

    # Save outreach list
    outreach_columns = ["member_id", "rank", "prob_churn", "risk_category"]
    if "uplift_score" in outreach_list.columns:
        outreach_columns.append("uplift_score")
    if "segment" in outreach_list.columns:
        outreach_columns.append("segment")

    ranker.export_outreach_list(
        outreach_list,
        config.Outputs.OUTREACH_LIST,
        include_columns=outreach_columns
    )
    logger.info(f"Saved outreach list to {config.Outputs.OUTREACH_LIST}")
    logger.info(f"Final outreach list size: {len(outreach_list):,} members")

    # ============================================================================
    # STEP 9: SUMMARY
    # ============================================================================

    logger.info("\nSTEP 9: SUMMARY")
    logger.info("-" * 70)

    # Population statistics
    logger.info(f"\nPopulation Statistics:")
    logger.info(f"  Total members: {len(predictions_df):,}")
    logger.info(f"  Persuadables identified: {original_count:,}")
    logger.info(f"  Members selected for outreach (High+Critical): {len(outreach_list):,}")

    # Risk distribution
    logger.info(f"\nRisk Category Distribution (selected):")
    segmented = ranker.segment_by_risk(outreach_list)
    for segment, count in segmented["segment"].value_counts().items():
        logger.info(f"    {segment}: {count:,}")

    # Churn probability range
    logger.info(f"\nChurn Probability Range (selected):")
    logger.info(f"  Min: {outreach_list['prob_churn'].min():.2%}")
    logger.info(f"  Mean: {outreach_list['prob_churn'].mean():.2%}")
    logger.info(f"  Max: {outreach_list['prob_churn'].max():.2%}")

    logger.info("\n" + "=" * 70)
    logger.info("PREDICTIONS COMPLETE")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
