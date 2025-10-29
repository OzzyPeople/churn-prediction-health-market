"""
Global configuration for the churn prediction pipeline.

Contains paths, model parameters, business constants, and feature definitions.
"""

import os
from pathlib import Path
from typing import Dict, List

# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
OUTPUT_DIR = PROJECT_ROOT / "output"
SCHEMA_DIR = PROJECT_ROOT / "schema"

# Ensure directories exist
for directory in [MODELS_DIR, LOGS_DIR, OUTPUT_DIR, SCHEMA_DIR]:
    directory.mkdir(exist_ok=True)

# ============================================================================
# DATA FILES
# ============================================================================

class DataFiles:
    """Input and output data file paths."""

    # Input data
    CHURN_LABELS = DATA_DIR / "churn_labels.csv"
    WEB_VISITS = DATA_DIR / "web_visits.csv"
    APP_USAGE = DATA_DIR / "app_usage.csv"
    CLAIMS = DATA_DIR / "claims.csv"

    # Analysis output (in data/)
    FULL_RANKING = DATA_DIR / "full_member_ranking.csv"
    UPLIFT_RANKING = DATA_DIR / "uplift_ranking.csv"


class OutputFiles:
    """Final outreach lists and business-ready outputs."""

    # Outreach lists (in output/)
    OUTREACH_LIST = OUTPUT_DIR / "outreach_list_final.csv"

# ============================================================================
# MODEL FILES
# ============================================================================

class ModelFiles:
    """Trained model and scaler file paths."""

    LR_MODEL = MODELS_DIR / "logistic_regression_model.pkl"
    LR_SCALER = MODELS_DIR / "logistic_regression_scaler.pkl"
    CONTROL_MODEL = MODELS_DIR / "control_model.pkl"
    CONTROL_SCALER = MODELS_DIR / "control_scaler.pkl"
    TREATMENT_MODEL = MODELS_DIR / "treatment_model.pkl"
    TREATMENT_SCALER = MODELS_DIR / "treatment_scaler.pkl"

class SchemaFiles:
    """Data schema documentation file paths."""

    CHURN_LABELS_SCHEMA = SCHEMA_DIR / "schema_churn_labels.md"
    WEB_VISITS_SCHEMA = SCHEMA_DIR / "schema_web_visits.md"
    APP_USAGE_SCHEMA = SCHEMA_DIR / "schema_app_usage.md"
    CLAIMS_SCHEMA = SCHEMA_DIR / "schema_claims.md"

# ============================================================================
# DATA PARAMETERS
# ============================================================================

class DataConfig:
    """Data loading and preprocessing parameters."""

    # Train/test split
    TEST_SIZE = 0.25
    RANDOM_STATE = 42
    STRATIFY_ON_TARGET = True

    # Data observation window
    OBSERVATION_WINDOW_DAYS = 14

    # Churn definition
    TARGET_COLUMN = "churn"
    TREATMENT_COLUMN = "outreach"
    MEMBER_ID_COLUMN = "member_id"

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

class FeatureConfig:
    """Feature engineering parameters and definitions."""

    # Feature scaling
    SCALE_FEATURES = True
    SCALER_TYPE = "standard"  # StandardScaler

    # Web visit categories
    WEB_CATEGORIES = {
        "clinical": [
            "diabetes", "hypertension", "heart health", "blood pressure",
            "cholesterol", "cardiovascular", "medication", "clinical"
        ],
        "nutrition": [
            "nutrition", "diet", "fiber", "weight management", "calories",
            "healthy eating", "meal planning"
        ],
        "exercise": [
            "exercise", "physical activity", "strength training", "cardio",
            "workout", "fitness", "activity"
        ],
        "mental_health": [
            "mental health", "stress", "anxiety", "depression", "mindfulness",
            "meditation", "wellness"
        ],
        "sleep": [
            "sleep", "insomnia", "apnea", "sleep hygiene", "rest"
        ]
    }

    # ICD-10 priority conditions
    PRIORITY_CONDITIONS = {
        "diabetes": "E11.9",
        "hypertension": "I10",
        "dietary_counseling": "Z71.3"
    }

    # Feature categories and counts
    WEB_FEATURES_COUNT = 12
    APP_FEATURES_COUNT = 8
    CLAIMS_FEATURES_COUNT = 8
    PROFILE_FEATURES_COUNT = 2
    DERIVED_FEATURES_COUNT = 6
    TOTAL_FEATURES = (WEB_FEATURES_COUNT + APP_FEATURES_COUNT +
                     CLAIMS_FEATURES_COUNT + PROFILE_FEATURES_COUNT +
                     DERIVED_FEATURES_COUNT)

    # Feature names (in order)
    FEATURE_NAMES = [
        # Web visit features (12)
        "total_web_visits", "web_engagement_span_days", "web_visit_frequency",
        "weekend_web_visits_pct", "web_visit_recency_days", "unique_pages_visited",
        "visit_time_variability",
        "visits_clinical", "visits_nutrition", "visits_exercise",
        "visits_mental_health", "visits_sleep",
        # App usage features (8)
        "total_sessions", "session_engagement_span_days", "session_frequency",
        "weekend_sessions_pct", "sessions_last_7d", "sessions_last_14d",
        "sessions_last_30d", "session_time_variability",
        # Claims/clinical features (8)
        "has_diabetes", "has_hypertension", "has_dietary_counseling",
        "priority_condition_count", "total_claims", "unique_diagnoses",
        "days_since_last_claim", "has_any_claim",
        # Member profile features (2)
        "tenure_days", "outreach",
        # Derived/composite features (6)
        "has_web_activity", "has_app_activity", "has_any_activity",
        "multi_channel_engagement", "total_engagement_score", "engagement_decline_7d"
    ]

    assert len(FEATURE_NAMES) == TOTAL_FEATURES, "Feature names count mismatch"

# ============================================================================
# MODEL TRAINING
# ============================================================================

class ModelConfig:
    """Model training parameters."""

    # Logistic regression
    MODEL_TYPE = "logistic_regression"
    CLASS_WEIGHT = "balanced"  # Handle class imbalance
    MAX_ITER = 1000
    SOLVER = "lbfgs"
    RANDOM_STATE = 42

    # Cross-validation
    CV_FOLDS = 5

    # Model selection metrics
    PRIMARY_METRIC = "roc_auc"  # Optimize for AUC

# ============================================================================
# UPLIFT MODELING
# ============================================================================

class UpliftConfig:
    """Uplift modeling parameters."""

    # Segment thresholds (original values)
    PERSUADABLES_UPLIFT_MIN = 0.05
    PERSUADABLES_BASELINE_MIN = 0.30

    SURE_THINGS_BASELINE_MAX = 0.20
    SURE_THINGS_UPLIFT_MAX = 0.05

    LOST_CAUSES_BASELINE_MIN = 0.50
    LOST_CAUSES_UPLIFT_MAX = 0.05

    SLEEPING_DOGS_UPLIFT_MAX = -0.02

    # Segment definitions
    SEGMENTS = {
        "Persuadables": "High uplift, high baseline risk - TARGET!",
        "Sure Things": "Low baseline risk - skip (will stay anyway)",
        "Lost Causes": "High baseline risk, low uplift - skip (will churn anyway)",
        "Sleeping Dogs": "Negative uplift - AVOID (contact increases churn)",
        "Uncertain": "Mixed signals"
    }

# ============================================================================
# OUTREACH STRATEGY
# ============================================================================

class OutreachConfig:
    """Outreach targeting parameters."""

    # Optimal outreach list size
    OPTIMAL_OUTREACH_SIZE = 2000

    # Risk categories for segmentation
    RISK_CATEGORIES = {
        "critical": (0.60, 1.0),    # 60-100% churn probability
        "high": (0.40, 0.60),       # 40-60% churn probability
        "moderate": (0.20, 0.40),   # 20-40% churn probability
        "low": (0.0, 0.20)          # 0-20% churn probability
    }

# ============================================================================
# LOGGING & MONITORING
# ============================================================================

class LoggingConfig:
    """Logging configuration."""

    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_FILE = LOGS_DIR / "churn_pipeline.log"

# ============================================================================
# HIGH-LEVEL CONFIG CLASS
# ============================================================================

class Config:
    """Main configuration class - aggregates all sub-configs."""

    # Sub-configs
    Data = DataConfig
    Files = DataFiles
    Outputs = OutputFiles
    Models = ModelFiles
    Schemas = SchemaFiles
    Features = FeatureConfig
    Model = ModelConfig
    Uplift = UpliftConfig
    Outreach = OutreachConfig
    Logging = LoggingConfig

    # Paths
    PROJECT_ROOT = PROJECT_ROOT
    DATA_DIR = DATA_DIR
    OUTPUT_DIR = OUTPUT_DIR
    MODELS_DIR = MODELS_DIR
    LOGS_DIR = LOGS_DIR
    SCHEMA_DIR = SCHEMA_DIR

    # Utility
    RANDOM_STATE = 42
    VERBOSE = True

    @classmethod
    def summary(cls) -> str:
        """Return a summary of configuration."""
        return f"""
Configuration Summary:
- Project root: {cls.PROJECT_ROOT}
- Data directory: {cls.DATA_DIR}
- Output directory: {cls.OUTPUT_DIR}
- Models directory: {cls.MODELS_DIR}
- Schema directory: {cls.SCHEMA_DIR}
- Features: {cls.Features.TOTAL_FEATURES}
- Train/test split: {cls.Data.TEST_SIZE}
"""

    @classmethod
    def validate(cls) -> bool:
        """Validate that all required directories and files exist or can be created."""
        # Check data directory
        if not cls.DATA_DIR.exists():
            raise FileNotFoundError(f"Data directory not found: {cls.DATA_DIR}")

        # Check critical input files
        required_files = [
            cls.Files.CHURN_LABELS,
            cls.Files.WEB_VISITS,
            cls.Files.APP_USAGE,
            cls.Files.CLAIMS
        ]

        missing = [f for f in required_files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"Missing required data files: {missing}")

        return True

if __name__ == "__main__":
    print(Config.summary())
