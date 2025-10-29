"""
Model loading and management for serving.

Loads trained models from disk and manages model versions.
"""

from pathlib import Path
from typing import Tuple, Optional
import pickle

from src.config import Config
from src.utils.logger import PipelineLogger

logger = PipelineLogger.get_logger(__name__)


class ModelLoader:
    """Load and manage trained models."""

    def __init__(self, config: Config = None):
        """
        Initialize ModelLoader.

        Args:
            config: Configuration object
        """
        self.config = config or Config
        self.model = None
        self.scaler = None
        self.control_model = None
        self.control_scaler = None
        self.treatment_model = None
        self.treatment_scaler = None

    def load_churn_model(self,
                        model_path: Optional[Path] = None,
                        scaler_path: Optional[Path] = None) -> Tuple:
        """
        Load churn prediction model.

        Args:
            model_path: Path to model file (uses config default if None)
            scaler_path: Path to scaler file (uses config default if None)

        Returns:
            Tuple of (model, scaler)
        """
        if model_path is None:
            model_path = self.config.Models.LR_MODEL
        if scaler_path is None:
            scaler_path = self.config.Models.LR_SCALER

        logger.info(f"Loading churn model from {model_path}")

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found: {scaler_path}")

        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        logger.info("Churn model loaded successfully")
        return self.model, self.scaler

    def load_uplift_models(self,
                          control_model_path: Optional[Path] = None,
                          control_scaler_path: Optional[Path] = None,
                          treatment_model_path: Optional[Path] = None,
                          treatment_scaler_path: Optional[Path] = None) -> Tuple:
        """
        Load control and treatment models for uplift.

        Args:
            control_model_path: Path to control model
            control_scaler_path: Path to control scaler
            treatment_model_path: Path to treatment model
            treatment_scaler_path: Path to treatment scaler

        Returns:
            Tuple of (control_model, control_scaler, treatment_model, treatment_scaler)
        """
        if control_model_path is None:
            control_model_path = self.config.Models.CONTROL_MODEL
        if control_scaler_path is None:
            control_scaler_path = self.config.Models.CONTROL_SCALER
        if treatment_model_path is None:
            treatment_model_path = self.config.Models.TREATMENT_MODEL
        if treatment_scaler_path is None:
            treatment_scaler_path = self.config.Models.TREATMENT_SCALER

        logger.info("Loading uplift models...")

        # Validate files exist
        for path in [control_model_path, control_scaler_path, treatment_model_path, treatment_scaler_path]:
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")

        # Load control
        with open(control_model_path, "rb") as f:
            self.control_model = pickle.load(f)
        with open(control_scaler_path, "rb") as f:
            self.control_scaler = pickle.load(f)

        # Load treatment
        with open(treatment_model_path, "rb") as f:
            self.treatment_model = pickle.load(f)
        with open(treatment_scaler_path, "rb") as f:
            self.treatment_scaler = pickle.load(f)

        logger.info("Uplift models loaded successfully")
        return self.control_model, self.control_scaler, self.treatment_model, self.treatment_scaler

    @staticmethod
    def load_model_from_path(model_path: Path) -> object:
        """
        Load any pickled model from path.

        Args:
            model_path: Path to model file

        Returns:
            Loaded model object
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        logger.info(f"Loaded model from {model_path}")
        return model

    @staticmethod
    def save_model_to_path(model: object, model_path: Path) -> None:
        """
        Save model to disk.

        Args:
            model: Model object to save
            model_path: Path to save to
        """
        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        logger.info(f"Saved model to {model_path}")
