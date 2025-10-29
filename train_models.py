"""
Example: Train churn and uplift models using the modular pipeline.

This script demonstrates the complete workflow:
1. Load data
2. Engineer features
3. Train standard churn model
4. Train uplift models
5. Calculate uplift scores
6. Segment members by uplift
7. Generate baseline outreach list (ranked by churn probability)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.pipeline.data_loader import DataLoader
from src.pipeline.feature_engineer import FeatureEngineer
from src.pipeline.model_trainer import ModelTrainer
from src.pipeline.uplift_engine import UpliftEngine
from src.serving.ranker import Ranker
from src.utils.logger import PipelineLogger
from sklearn.model_selection import train_test_split

logger = PipelineLogger.get_logger(__name__)


def main():
    """Run the complete training pipeline."""

    logger.info("=" * 70)
    logger.info("CHURN PREDICTION TRAINING PIPELINE")
    logger.info("=" * 70)

    # Initialize configuration
    config = Config()
    config.validate()
    logger.info(config.summary())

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

    logger.info(f"Feature matrix shape: {feature_df.shape}")
    logger.info(f"Feature list: {list(feature_df.columns)}")

    # ============================================================================
    # STEP 3: PREPARE DATA FOR MODELING
    # ============================================================================

    logger.info("\nSTEP 3: PREPARING DATA")
    logger.info("-" * 70)

    # Get feature and target columns
    target_col = "churn"
    treatment_col = "outreach"
    feature_columns = [col for col in feature_df.columns
                      if col not in [target_col, treatment_col]]

    X = feature_df[feature_columns].values
    y = feature_df[target_col].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.Data.TEST_SIZE,
        random_state=config.Data.RANDOM_STATE,
        stratify=y
    )

    logger.info(f"Training set: {len(X_train):,} members")
    logger.info(f"Test set: {len(X_test):,} members")
    logger.info(f"Positive class % (train): {(y_train == 1).mean() * 100:.2f}%")
    logger.info(f"Positive class % (test): {(y_test == 1).mean() * 100:.2f}%")

    # ============================================================================
    # STEP 4: TRAIN STANDARD CHURN MODEL
    # ============================================================================

    logger.info("\nSTEP 4: TRAINING CHURN MODEL")
    logger.info("-" * 70)

    trainer = ModelTrainer(config)
    model, scaler = trainer.train_model(X_train, y_train, feature_columns)

    # Evaluate
    eval_results = trainer.evaluate_model(
        X_test, y_test,
        X_train=X_train, y_train=y_train
    )

    logger.info(f"Test AUC: {eval_results['test_auc']:.4f}")
    if "train_auc" in eval_results:
        logger.info(f"Train AUC: {eval_results['train_auc']:.4f}")
        logger.info(f"Overfitting gap: {eval_results['train_test_auc_gap']:.4f}")

    # Save model
    trainer.save_model(config.Models.LR_MODEL, config.Models.LR_SCALER)

    # ============================================================================
    # STEP 5: TRAIN UPLIFT MODELS
    # ============================================================================

    logger.info("\nSTEP 5: TRAINING UPLIFT MODELS")
    logger.info("-" * 70)

    # Split by treatment
    control_mask = feature_df[treatment_col] == 0
    treatment_mask = feature_df[treatment_col] == 1

    X_control = X[control_mask]
    y_control = y[control_mask]
    X_treatment = X[treatment_mask]
    y_treatment = y[treatment_mask]

    # Train uplift engine
    uplift = UpliftEngine(config)
    uplift.train_models(X_control, y_control, X_treatment, y_treatment, feature_columns)

    # Save uplift models
    uplift.save_models(
        config.Models.CONTROL_MODEL, config.Models.CONTROL_SCALER,
        config.Models.TREATMENT_MODEL, config.Models.TREATMENT_SCALER
    )

    # ============================================================================
    # STEP 6: CALCULATE UPLIFT SCORES
    # ============================================================================

    logger.info("\nSTEP 6: CALCULATING UPLIFT SCORES")
    logger.info("-" * 70)

    uplift_ranking = uplift.calculate_uplift_scores(
        X, feature_df.index.values,
        actual_churn=y,
        received_outreach=feature_df[treatment_col].values
    )

    # Save uplift ranking
    uplift_ranking.to_csv(config.Files.UPLIFT_RANKING, index=False)
    logger.info(f"Uplift ranking saved to {config.Files.UPLIFT_RANKING}")

    # ============================================================================
    # STEP 7: SEGMENT MEMBERS
    # ============================================================================

    logger.info("\nSTEP 7: SEGMENTING MEMBERS")
    logger.info("-" * 70)

    uplift_ranking = uplift.segment_members(uplift_ranking)

    segment_analysis = uplift.analyze_segments(uplift_ranking)
    for segment, analysis in segment_analysis.items():
        logger.info(f"{segment}: {analysis['count']:,} members ({analysis['pct']:.1f}%)")

    # ============================================================================
    # STEP 8: GENERATE PERSUADABLES OUTREACH LIST
    # ============================================================================

    logger.info("\nSTEP 8: GENERATING PERSUADABLES OUTREACH LIST")
    logger.info("-" * 70)

    # Generate outreach list: Persuadables only (high uplift + high baseline risk)
    ranker = Ranker(config)
    outreach_list = ranker.get_outreach_list(uplift_ranking, segment_filter="Persuadables")
    logger.info(f"Generated outreach list: {len(outreach_list):,} members (Persuadables)")

    # ============================================================================
    # STEP 9: FILTER TO HIGH + CRITICAL RISK ONLY
    # ============================================================================

    logger.info("\nSTEP 9: FILTERING TO HIGH + CRITICAL RISK")
    logger.info("-" * 70)

    original_count = len(outreach_list)
    outreach_list = outreach_list[
        outreach_list["risk_category"].isin(["High Risk", "Critical Risk"])
    ].copy()

    logger.info(f"Original outreach list: {original_count:,} members")
    logger.info(f"Filtered (High + Critical): {len(outreach_list):,} members")

    # ============================================================================
    # STEP 10: SAVE OUTREACH LIST
    # ============================================================================

    logger.info("\nSTEP 10: SAVING OUTREACH LIST")
    logger.info("-" * 70)

    outreach_list.to_csv(config.Outputs.OUTREACH_LIST, index=False)
    logger.info(f"Saved to {config.Outputs.OUTREACH_LIST}")
    logger.info(f"Final outreach list size: {len(outreach_list):,} members")

    if len(outreach_list) > 0:
        # Detect churn probability column
        churn_col = None
        for col in ['prob_churn', 'prob_churn_no_outreach']:
            if col in outreach_list.columns:
                churn_col = col
                break

        if churn_col:
            logger.info(f"Top member churn probability: {outreach_list.iloc[0][churn_col]:.2%}")
            logger.info(f"Bottom member churn probability: {outreach_list.iloc[-1][churn_col]:.2%}")
            logger.info(f"Average churn probability: {outreach_list[churn_col].mean():.2%}")

        if 'uplift_score' in outreach_list.columns:
            logger.info(f"Average uplift score: {outreach_list['uplift_score'].mean():.4f}")
    else:
        logger.warning("No Persuadables with High+Critical risk found in dataset")

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
