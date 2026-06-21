"""Gradient boosting tree model with multiclass calibration for World Cup predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

try:
    from src.analysis import evaluation as ev
except ImportError:
    from ...analysis import evaluation as ev

from .. import config as C
from .base import BaseModel, ModelMetrics


class TreeModel(BaseModel):
    """XGBoost gradient boosting with isotonic or sigmoid multiclass calibration.
    
    Tree-based models typically outperform linear models on complex feature interactions
    and can achieve better calibration through proper regularization and calibration methods.
    """

    def __init__(self, calibrate: bool = True, hyperparams: dict | None = None):
        """Initialize tree model.
        
        Args:
            calibrate: Whether to apply multiclass calibration
            hyperparams: Optional XGBoost parameters. Common ones:
                - max_depth: Max tree depth (default: 5)
                - learning_rate: Learning rate (default: 0.1)
                - n_estimators: Number of boosting rounds (default: 100)
                - subsample: Row sampling (default: 0.8)
                - colsample_bytree: Feature sampling (default: 0.8)
                - reg_lambda: L2 regularization (default: 1.0)
                - scale_pos_weight: Balance for multiclass
        """
        super().__init__("xgboost", hyperparams or {})
        self.calibrate = calibrate
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> TreeModel:
        """Fit XGBoost with optional multiclass calibration.
        
        Args:
            X: Feature matrix (N, features)
            y: Target labels (N,)
            
        Returns:
            self
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError(
                "XGBoost not installed. Install with: pip install xgboost"
            )
        
        if "date" in X.columns:
            X_sorted = X.sort_values("date").reset_index(drop=True)
            y_sorted = y.iloc[X.sort_values("date").index].reset_index(drop=True)
        else:
            X_sorted = X.reset_index(drop=True)
            y_sorted = y.reset_index(drop=True)
        
        self.feature_names = [col for col in X.columns if col != "date"]
        
        # Default hyperparameters optimized for multiclass calibration
        default_params = {
            "max_depth": 5,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": C.__dict__.get("RANDOM_STATE", 7),
            "eval_metric": "mlogloss",
            "objective": "multi:softprob",
            "num_class": 3,  # Home, Draw, Away
        }
        
        # Merge user hyperparams
        params = {**default_params, **self.hyperparams}
        
        if not self.calibrate or len(X_sorted) < 400:
            # No calibration: fit on all data
            base = xgb.XGBClassifier(**params)
            base.fit(X_sorted[self.feature_names], y_sorted)
            self.model = base
        else:
            # Isotonic/sigmoid calibration on temporal tail (better for tree models)
            cut = int(len(X_sorted) * 0.85)
            X_fit, X_cal = X_sorted.iloc[:cut], X_sorted.iloc[cut:]
            y_fit, y_cal = y_sorted.iloc[:cut], y_sorted.iloc[cut:]
            
            base = xgb.XGBClassifier(**params)
            base.fit(X_fit[self.feature_names], y_fit)
            
            # Sigmoid calibration is more robust for multiclass than isotonic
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
        
        # For tree models, also compute calibration error
        calibration_error = np.mean(np.abs(
            np.max(proba, axis=1) - np.eye(3)[y].max(axis=1)
        ))
        
        return ModelMetrics(
            log_loss=ev.log_loss(proba, y),
            brier=ev.brier_multiclass(proba, y),
            accuracy=ev.accuracy(proba, y),
            calibration_error=calibration_error,
        )

    def feature_importance(self) -> pd.DataFrame:
        """Get feature importance scores (XGBoost only).
        
        Returns:
            DataFrame with features and importance scores
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before getting feature importance")
        
        # Extract base model if calibrated
        base_model = self.model.base_estimator if hasattr(self.model, 'base_estimator') else self.model
        
        importance = base_model.get_booster().get_score(importance_type='weight')
        return pd.DataFrame([
            {"feature": k.replace('f', ''), "importance": v}
            for k, v in sorted(importance.items(), key=lambda x: -x[1])
        ])
