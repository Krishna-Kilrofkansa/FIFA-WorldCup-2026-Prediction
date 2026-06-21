"""Linear logistic regression model for World Cup predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src.analysis import evaluation as ev
except ImportError:
    from ...analysis import evaluation as ev

from .. import config as C
from .base import BaseModel, ModelMetrics


class LinearModel(BaseModel):
    """Multinomial logistic regression with optional Platt (sigmoid) calibration."""

    def __init__(self, calibrate: bool = True, hyperparams: dict | None = None):
        """Initialize linear model.
        
        Args:
            calibrate: Whether to apply sigmoid (Platt) calibration
            hyperparams: Optional sklearn LogisticRegression parameters
        """
        super().__init__("linear", hyperparams or {})
        self.calibrate = calibrate
        self.scaler = StandardScaler()
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> LinearModel:
        """Fit logistic regression with optional calibration.
        
        Args:
            X: Feature matrix (N, features)
            y: Target labels (N,)
            
        Returns:
            self
        """
        if "date" in X.columns:
            X_sorted = X.sort_values("date").reset_index(drop=True)
            y_sorted = y.iloc[X.sort_values("date").index].reset_index(drop=True)
        else:
            X_sorted = X.reset_index(drop=True)
            y_sorted = y.reset_index(drop=True)
        
        self.feature_names = [col for col in X.columns if col != "date"]
        
        # Build base pipeline
        base = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                C=1.0,
                random_state=C.__dict__.get("RANDOM_STATE", 7)
            ),
        )
        
        if not self.calibrate or len(X_sorted) < 400:
            # No calibration: fit on all data
            base.fit(X_sorted[self.feature_names], y_sorted)
            self.model = base
        else:
            # Platt (sigmoid) calibration on temporal tail
            cut = int(len(X_sorted) * 0.85)
            X_fit, X_cal = X_sorted.iloc[:cut], X_sorted.iloc[cut:]
            y_fit, y_cal = y_sorted.iloc[:cut], y_sorted.iloc[cut:]
            
            base.fit(X_fit[self.feature_names], y_fit)
            
            try:
                from sklearn.calibration import FrozenEstimator
                cal = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
            except ImportError:
                cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
            cal.fit(X_cal[self.feature_names], y_cal)
            self.model = cal
        
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Feature matrix (N, features)
            
        Returns:
            Probability matrix (N, 3)
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self.model.predict_proba(X[self.feature_names])

    def evaluate(self, X: pd.DataFrame, y: np.ndarray) -> ModelMetrics:
        """Evaluate on test data.
        
        Args:
            X: Feature matrix (N, features)
            y: True labels (N,)
            
        Returns:
            ModelMetrics
        """
        proba = self.predict_proba(X)
        return ModelMetrics(
            log_loss=ev.log_loss(proba, y),
            brier=ev.brier_multiclass(proba, y),
            accuracy=ev.accuracy(proba, y),
        )
