"""
Feature engineering for the churn prediction pipeline.

Creates 36 features from web visits, app usage, and claims data.
"""

from typing import Dict, List
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from src.config import Config
from src.utils.logger import PipelineLogger
from src.utils.constants import WEB_CONTENT_CATEGORIES, PRIORITY_CONDITIONS

logger = PipelineLogger.get_logger(__name__)


class FeatureEngineer:
    """Engineer features from raw data."""

    def __init__(self, config: Config = None):
        """
        Initialize FeatureEngineer.

        Args:
            config: Configuration object
        """
        self.config = config or Config
        self.web_categories = config.Features.WEB_CATEGORIES if config else WEB_CONTENT_CATEGORIES

    def engineer_all_features(self,
                             feature_df: pd.DataFrame,
                             web_visits: pd.DataFrame,
                             app_usage: pd.DataFrame,
                             claims: pd.DataFrame,
                             observation_end_date: datetime = None) -> pd.DataFrame:
        """
        Engineer all features.

        Args:
            feature_df: Base feature DataFrame with member_id, churn, outreach
            web_visits: Web visit data
            app_usage: App usage data
            claims: Claims data
            observation_end_date: End date of observation window

        Returns:
            DataFrame with all engineered features
        """
        if observation_end_date is None:
            observation_end_date = web_visits["timestamp"].max()

        logger.info("Engineering all features...")

        # Web features (12)
        web_features = self.engineer_web_features(feature_df, web_visits, observation_end_date)
        feature_df = feature_df.join(web_features)

        # App features (8)
        app_features = self.engineer_app_features(feature_df, app_usage, observation_end_date)
        feature_df = feature_df.join(app_features)

        # Claims features (8)
        claims_features = self.engineer_claims_features(feature_df, claims, observation_end_date)
        feature_df = feature_df.join(claims_features)

        # Derived features (6)
        derived_features = self.engineer_derived_features(feature_df)
        feature_df = feature_df.join(derived_features)

        logger.info(f"Engineered {len(feature_df.columns) - 3} features")
        return feature_df

    def engineer_web_features(self,
                             feature_df: pd.DataFrame,
                             web_visits: pd.DataFrame,
                             observation_end_date: datetime) -> pd.DataFrame:
        """
        Engineer web visit features (12 total).

        Features:
        1-7: General web engagement
        8-12: Category-specific visits
        """
        logger.info("Engineering web features...")

        web_features = pd.DataFrame(index=feature_df.index)

        for member_id in feature_df.index:
            member_visits = web_visits[web_visits["member_id"] == member_id].copy()

            # 1. Total web visits
            web_features.loc[member_id, "total_web_visits"] = len(member_visits)

            if len(member_visits) == 0:
                web_features.loc[member_id, "web_engagement_span_days"] = 0
                web_features.loc[member_id, "web_visit_frequency"] = 0
                web_features.loc[member_id, "weekend_web_visits_pct"] = 0
                web_features.loc[member_id, "web_visit_recency_days"] = 999
                web_features.loc[member_id, "unique_pages_visited"] = 0
                web_features.loc[member_id, "visit_time_variability"] = 0

                # Category visits
                for category in ["visits_clinical", "visits_nutrition", "visits_exercise",
                               "visits_mental_health", "visits_sleep"]:
                    web_features.loc[member_id, category] = 0
                continue

            # 2. Engagement span (days between first and last visit)
            first_visit = member_visits["timestamp"].min()
            last_visit = member_visits["timestamp"].max()
            web_features.loc[member_id, "web_engagement_span_days"] = (
                last_visit - first_visit
            ).days

            # 3. Visit frequency (visits per day)
            span_days = max((last_visit - first_visit).days, 1)
            web_features.loc[member_id, "web_visit_frequency"] = len(member_visits) / span_days

            # 4. Weekend visits percentage
            member_visits["day_of_week"] = member_visits["timestamp"].dt.day_of_week
            weekend_pct = (member_visits["day_of_week"] >= 5).sum() / len(member_visits) * 100
            web_features.loc[member_id, "weekend_web_visits_pct"] = weekend_pct

            # 5. Recency (days since last visit)
            recency = (observation_end_date - last_visit).days
            web_features.loc[member_id, "web_visit_recency_days"] = recency

            # 6. Unique pages visited
            web_features.loc[member_id, "unique_pages_visited"] = member_visits["url"].nunique()

            # 7. Visit time variability (std dev of visits per day)
            visits_per_day = member_visits.groupby(member_visits["timestamp"].dt.date).size()
            web_features.loc[member_id, "visit_time_variability"] = visits_per_day.std()

            # 8-12. Category-specific visits
            url_lower = member_visits["url"].str.lower()
            title_lower = member_visits["title"].str.lower() if "title" in member_visits.columns else ""

            for category, keywords in self.config.Features.WEB_CATEGORIES.items():
                if category == "other":
                    continue

                count = 0
                for keyword in keywords:
                    if isinstance(title_lower, str):
                        count += (title_lower.str.contains(keyword, na=False)).sum()
                    else:
                        count += (url_lower.str.contains(keyword, na=False)).sum()

                web_features.loc[member_id, f"visits_{category}"] = count

        return web_features

    def engineer_app_features(self,
                             feature_df: pd.DataFrame,
                             app_usage: pd.DataFrame,
                             observation_end_date: datetime) -> pd.DataFrame:
        """
        Engineer app usage features (8 total).

        Features:
        1-2: General engagement
        3-7: Recency (sessions in last 7/14/30 days + variability)
        8: Recency
        """
        logger.info("Engineering app features...")

        app_features = pd.DataFrame(index=feature_df.index)

        for member_id in feature_df.index:
            member_sessions = app_usage[app_usage["member_id"] == member_id].copy()

            # 1. Total sessions
            app_features.loc[member_id, "total_sessions"] = len(member_sessions)

            if len(member_sessions) == 0:
                app_features.loc[member_id, "session_engagement_span_days"] = 0
                app_features.loc[member_id, "session_frequency"] = 0
                app_features.loc[member_id, "weekend_sessions_pct"] = 0
                app_features.loc[member_id, "sessions_last_7d"] = 0
                app_features.loc[member_id, "sessions_last_14d"] = 0
                app_features.loc[member_id, "sessions_last_30d"] = 0
                app_features.loc[member_id, "session_time_variability"] = 0
                continue

            # 2. Engagement span
            first_session = member_sessions["timestamp"].min()
            last_session = member_sessions["timestamp"].max()
            app_features.loc[member_id, "session_engagement_span_days"] = (
                last_session - first_session
            ).days

            # 3. Session frequency
            span_days = max((last_session - first_session).days, 1)
            app_features.loc[member_id, "session_frequency"] = len(member_sessions) / span_days

            # 4. Weekend sessions
            member_sessions["day_of_week"] = member_sessions["timestamp"].dt.day_of_week
            weekend_pct = (member_sessions["day_of_week"] >= 5).sum() / len(member_sessions) * 100
            app_features.loc[member_id, "weekend_sessions_pct"] = weekend_pct

            # 5-7. Recency sessions
            days_7 = (member_sessions["timestamp"] >= observation_end_date - timedelta(days=7)).sum()
            days_14 = (member_sessions["timestamp"] >= observation_end_date - timedelta(days=14)).sum()
            days_30 = (member_sessions["timestamp"] >= observation_end_date - timedelta(days=30)).sum()

            app_features.loc[member_id, "sessions_last_7d"] = days_7
            app_features.loc[member_id, "sessions_last_14d"] = days_14
            app_features.loc[member_id, "sessions_last_30d"] = days_30

            # 8. Session time variability
            sessions_per_day = member_sessions.groupby(member_sessions["timestamp"].dt.date).size()
            app_features.loc[member_id, "session_time_variability"] = sessions_per_day.std()

        return app_features

    def engineer_claims_features(self,
                                feature_df: pd.DataFrame,
                                claims: pd.DataFrame,
                                observation_end_date: datetime) -> pd.DataFrame:
        """
        Engineer claims/health features (8 total).

        Features:
        1-3: Priority condition flags
        4: Total priority conditions
        5-8: Overall claims metrics
        """
        logger.info("Engineering claims features...")

        claims_features = pd.DataFrame(index=feature_df.index)

        for member_id in feature_df.index:
            member_claims = claims[claims["member_id"] == member_id].copy()

            # 1-3. Priority condition flags
            icd_codes = set(member_claims["icd_code"].values) if len(member_claims) > 0 else set()

            claims_features.loc[member_id, "has_diabetes"] = (
                1 if self.config.Features.PRIORITY_CONDITIONS["diabetes"] in icd_codes else 0
            )
            claims_features.loc[member_id, "has_hypertension"] = (
                1 if self.config.Features.PRIORITY_CONDITIONS["hypertension"] in icd_codes else 0
            )
            claims_features.loc[member_id, "has_dietary_counseling"] = (
                1 if self.config.Features.PRIORITY_CONDITIONS["dietary_counseling"] in icd_codes else 0
            )

            # 4. Total priority conditions
            priority_count = (claims_features.loc[member_id, "has_diabetes"] +
                            claims_features.loc[member_id, "has_hypertension"] +
                            claims_features.loc[member_id, "has_dietary_counseling"])
            claims_features.loc[member_id, "priority_condition_count"] = priority_count

            # 5. Total claims
            claims_features.loc[member_id, "total_claims"] = len(member_claims)

            # 6. Unique diagnoses
            claims_features.loc[member_id, "unique_diagnoses"] = member_claims["icd_code"].nunique()

            # 7. Days since last claim
            if len(member_claims) > 0 and "diagnosis_date" in member_claims.columns:
                last_claim = member_claims["diagnosis_date"].max()
                days_since = (observation_end_date - last_claim).days
            else:
                days_since = 999

            claims_features.loc[member_id, "days_since_last_claim"] = days_since

            # 8. Has any claim
            claims_features.loc[member_id, "has_any_claim"] = 1 if len(member_claims) > 0 else 0

        return claims_features

    def engineer_derived_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer derived/composite features (6 total).

        Features:
        1-3: Activity indicators
        4: Multi-channel engagement
        5: Total engagement score
        6: Engagement decline
        """
        logger.info("Engineering derived features...")

        derived = pd.DataFrame(index=feature_df.index)

        # 1. Has web activity
        derived["has_web_activity"] = (feature_df["total_web_visits"] > 0).astype(int)

        # 2. Has app activity
        derived["has_app_activity"] = (feature_df["total_sessions"] > 0).astype(int)

        # 3. Has any activity
        derived["has_any_activity"] = (
            (derived["has_web_activity"] == 1) | (derived["has_app_activity"] == 1)
        ).astype(int)

        # 4. Multi-channel engagement (1 if both web and app, 0 otherwise)
        derived["multi_channel_engagement"] = (
            (feature_df["total_web_visits"] > 0) & (feature_df["total_sessions"] > 0)
        ).astype(int)

        # 5. Total engagement score (weighted)
        derived["total_engagement_score"] = (
            feature_df["total_web_visits"] * 0.3 +
            feature_df["total_sessions"] * 0.3 +
            feature_df["total_claims"] * 0.4
        )

        # 6. Engagement decline (sessions_last_7d < sessions_last_14d)
        derived["engagement_decline_7d"] = (
            (feature_df["sessions_last_7d"] < feature_df["sessions_last_14d"] / 2)
        ).astype(int)

        return derived

    @staticmethod
    def fill_missing_values(feature_df: pd.DataFrame, strategy: str = "zero") -> pd.DataFrame:
        """
        Fill missing feature values.

        Args:
            feature_df: DataFrame with features
            strategy: Filling strategy ("zero", "median", "mean")

        Returns:
            DataFrame with filled values
        """
        logger.info(f"Filling missing values (strategy: {strategy})...")

        if strategy == "zero":
            feature_df = feature_df.fillna(0)
        elif strategy == "median":
            feature_df = feature_df.fillna(feature_df.median())
        elif strategy == "mean":
            feature_df = feature_df.fillna(feature_df.mean())

        return feature_df

    @staticmethod
    def scale_features(feature_df: pd.DataFrame,
                      feature_columns: List[str],
                      scaler=None):
        """
        Scale numeric features.

        Args:
            feature_df: DataFrame with features
            feature_columns: List of columns to scale
            scaler: Sklearn scaler object (if None, creates new StandardScaler)

        Returns:
            Tuple of (scaled_array, scaler_object)
        """
        from sklearn.preprocessing import StandardScaler

        if scaler is None:
            scaler = StandardScaler()
            scaled = scaler.fit_transform(feature_df[feature_columns])
        else:
            scaled = scaler.transform(feature_df[feature_columns])

        return scaled, scaler
