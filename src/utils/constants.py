"""
Constants and reference data for the churn prediction pipeline.

Includes ICD-10 codes, medical conditions, and other constants.
"""

# ============================================================================
# ICD-10 DIAGNOSIS CODES
# ============================================================================

ICD_CODES = {
    # Priority Conditions
    "E11.9": "Type 2 diabetes without complications",
    "I10": "Essential hypertension",
    "Z71.3": "Dietary counseling and surveillance",

    # Common Comorbidities
    "E78.5": "Unspecified dyslipidemia",
    "N18.3": "Chronic kidney disease, stage 3",
    "F41.1": "Generalized anxiety disorder",
    "F32.9": "Major depressive disorder",
    "M79.3": "Panniculitis, unspecified",
    "J44.9": "Chronic obstructive pulmonary disease",
    "J45.9": "Asthma, unspecified",
}

PRIORITY_CONDITIONS = {
    "diabetes": "E11.9",
    "hypertension": "I10",
    "dietary_counseling": "Z71.3"
}

# ============================================================================
# CONTENT CATEGORIES FOR WEB VISITS
# ============================================================================

WEB_CONTENT_CATEGORIES = {
    "clinical": {
        "keywords": [
            "diabetes", "hypertension", "heart health", "blood pressure",
            "cholesterol", "cardiovascular", "medication", "clinical",
            "disease management", "condition management"
        ],
        "description": "Clinical disease management content"
    },
    "nutrition": {
        "keywords": [
            "nutrition", "diet", "fiber", "weight management", "calories",
            "healthy eating", "meal planning", "recipes", "macros",
            "nutrition facts", "dietary"
        ],
        "description": "Nutrition and dietary guidance"
    },
    "exercise": {
        "keywords": [
            "exercise", "physical activity", "strength training", "cardio",
            "workout", "fitness", "activity", "walking", "running",
            "sports", "movement", "aerobic"
        ],
        "description": "Physical activity and exercise"
    },
    "mental_health": {
        "keywords": [
            "mental health", "stress", "anxiety", "depression", "mindfulness",
            "meditation", "wellness", "mental", "psychological", "coping",
            "resilience", "emotional"
        ],
        "description": "Mental health and stress management"
    },
    "sleep": {
        "keywords": [
            "sleep", "insomnia", "apnea", "sleep hygiene", "rest",
            "sleep quality", "sleep schedule", "sleeplessness"
        ],
        "description": "Sleep quality and sleep disorders"
    },
    "other": {
        "keywords": [],  # Catch-all category
        "description": "Other health topics"
    }
}

# ============================================================================
# MEMBER RISK CATEGORIES
# ============================================================================

RISK_CATEGORIES = {
    "critical": {"min": 0.60, "max": 1.0, "label": "Critical Risk"},
    "high": {"min": 0.40, "max": 0.60, "label": "High Risk"},
    "moderate": {"min": 0.20, "max": 0.40, "label": "Moderate Risk"},
    "low": {"min": 0.00, "max": 0.20, "label": "Low Risk"},
}

# ============================================================================
# UPLIFT SEGMENTS
# ============================================================================

UPLIFT_SEGMENTS = {
    "Persuadables": {
        "description": "High uplift + high baseline risk",
        "action": "TARGET",
        "emoji": "",
        "color": "#2ecc71"  # Green
    },
    "Sure Things": {
        "description": "Low baseline risk + low uplift",
        "action": "SKIP",
        "emoji": "",
        "color": "#3498db"  # Blue
    },
    "Lost Causes": {
        "description": "High baseline risk + low uplift",
        "action": "SKIP",
        "emoji": "",
        "color": "#95a5a6"  # Gray
    },
    "Sleeping Dogs": {
        "description": "Negative uplift (contact increases churn)",
        "action": "AVOID",
        "emoji": "",
        "color": "#e74c3c"  # Red
    },
    "Uncertain": {
        "description": "Mixed signals",
        "action": "MONITOR",
        "emoji": "",
        "color": "#f39c12"  # Orange
    }
}

# ============================================================================
# FEATURE NAMES AND GROUPS
# ============================================================================

FEATURE_GROUPS = {
    "web_features": [
        "total_web_visits", "web_engagement_span_days", "web_visit_frequency",
        "weekend_web_visits_pct", "web_visit_recency_days", "unique_pages_visited",
        "visit_time_variability",
        "visits_clinical", "visits_nutrition", "visits_exercise",
        "visits_mental_health", "visits_sleep",
    ],
    "app_features": [
        "total_sessions", "session_engagement_span_days", "session_frequency",
        "weekend_sessions_pct", "sessions_last_7d", "sessions_last_14d",
        "sessions_last_30d", "session_time_variability",
    ],
    "claims_features": [
        "has_diabetes", "has_hypertension", "has_dietary_counseling",
        "priority_condition_count", "total_claims", "unique_diagnoses",
        "days_since_last_claim", "has_any_claim",
    ],
    "profile_features": [
        "tenure_days", "outreach",
    ],
    "derived_features": [
        "has_web_activity", "has_app_activity", "has_any_activity",
        "multi_channel_engagement", "total_engagement_score", "engagement_decline_7d"
    ]
}

# Flatten for easy reference
ALL_FEATURE_NAMES = [
    item for sublist in FEATURE_GROUPS.values() for item in sublist
]

# ============================================================================
# METRICS AND THRESHOLDS
# ============================================================================

METRICS = {
    "ROC_AUC": "Area under the ROC curve (0-1, higher is better)",
    "PRECISION": "Of predicted positives, % that are correct",
    "RECALL": "Of actual positives, % that we capture",
    "F1_SCORE": "Harmonic mean of precision and recall",
    "ACCURACY": "Overall % of correct predictions",
}

# ============================================================================
# BUSINESS CONSTANTS
# ============================================================================

BUSINESS_CONSTANTS = {
    "outreach_cost_usd": 50,
    "retention_value_usd": 500,
    "observation_window_days": 14,
    "baseline_churn_rate": 0.202,  # 20.2% from data
    "treatment_effect_pct": 1.34,  # 1.34% reduction in churn from outreach
}

if __name__ == "__main__":
    print(f"Loaded {len(ICD_CODES)} ICD-10 codes")
    print(f"Loaded {len(PRIORITY_CONDITIONS)} priority conditions")
    print(f"Loaded {len(WEB_CONTENT_CATEGORIES)} web content categories")
    print(f"Loaded {len(ALL_FEATURE_NAMES)} features")
