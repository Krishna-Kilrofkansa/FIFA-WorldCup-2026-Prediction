"""Abstract base class for World Cup prediction models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ModelMetrics:
    """Evaluation metrics for a prediction model."""
    log_loss: float
    brier: float
    accuracy: float
    rps: float | None = None  # Ranked probability score
    calibration_error: float | None = None


class BaseModel(ABC):
    """Abstract base for World Cup prediction models.
    
    All models must:
    1. Be trainable on feature + label data
    2. Produce calibrated probability outputs (H/D/A)
    3. Report standard evaluation metrics
    4. Support orientation-invariant training (symmetrization)
    """

    def __init__(self, name: str, hyperparams: dict | None = None):
        """Initialize model.
        
        Args:
            name: Model identifier (e.g., 'linear', 'xgboost')
            hyperparams: Optional model hyperparameters
        """
        self.name = name
        self.hyperparams = hyperparams or {}
        self.model = None
        self.feature_names = None
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseModel:
        """Fit model on training data.
        
        Args:
            X: Feature matrix (N, features)
            y: Target labels (N,) with values {0: Home, 1: Draw, 2: Away}
            
        Returns:
            self (for chaining)
        """
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Feature matrix (N, features)
            
        Returns:
            Probability matrix (N, 3) where columns are [Home, Draw, Away]
            Each row sums to 1.0
        """
        pass

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels (argmax of probabilities).
        
        Args:
            X: Feature matrix (N, features)
            
        Returns:
            Predicted class labels (N,) with values {0, 1, 2}
        """
        return np.argmax(self.predict_proba(X), axis=1)

    @abstractmethod
    def evaluate(self, X: pd.DataFrame, y: np.ndarray) -> ModelMetrics:
        """Evaluate model on test data.
        
        Args:
            X: Feature matrix (N, features)
            y: True labels (N,) with values {0, 1, 2}
            
        Returns:
            ModelMetrics with log_loss, Brier, accuracy, etc.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, fitted={self.is_fitted})"
