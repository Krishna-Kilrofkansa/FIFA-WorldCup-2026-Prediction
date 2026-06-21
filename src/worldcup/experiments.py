"""Lightweight experiment tracking for model training and evaluation.

Supports both local CSV logging and optional MLflow integration.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""
    model_name: str
    model_hyperparams: dict[str, Any]
    features: list[str]
    tournament: str  # World Cup, Copa America, AFCON, etc.
    year: int
    calibrate: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Results from an experiment run."""
    config: ExperimentConfig
    log_loss: float
    brier: float
    accuracy: float
    calibration_error: float | None = None
    rps: float | None = None
    train_size: int | None = None
    test_size: int | None = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    artifacts: dict[str, Any] = field(default_factory=dict)  # Predictions, etc.

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        d = asdict(self)
        # Flatten config
        config = d.pop("config")
        d.update(
            model_name=config["model_name"],
            model_hyperparams=json.dumps(config["model_hyperparams"]),
            features=json.dumps(config["features"]),
            tournament=config["tournament"],
            year=config["year"],
            calibrate=config["calibrate"],
        )
        d["artifacts"] = json.dumps(d["artifacts"])
        return d


class ExperimentTracker:
    """Simple CSV-based experiment logger with optional MLflow support."""

    def __init__(self, log_dir: Path | str = "experiments"):
        """Initialize experiment tracker.
        
        Args:
            log_dir: Directory to store experiment logs (CSV)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "experiments.csv"
        self.mlflow_available = False
        
        try:
            import mlflow
            self.mlflow = mlflow
            self.mlflow_available = True
        except ImportError:
            logger.info("MLflow not installed. Install with: pip install mlflow")

    def log_experiment(self, result: ExperimentResult, verbose: bool = True) -> None:
        """Log experiment result to CSV and optionally MLflow.
        
        Args:
            result: ExperimentResult to log
            verbose: Print summary to console
        """
        # Log to CSV
        result_dict = result.to_dict()
        df = pd.DataFrame([result_dict])
        
        if self.log_file.exists():
            existing = pd.read_csv(self.log_file)
            df = pd.concat([existing, df], ignore_index=True)
        
        df.to_csv(self.log_file, index=False)
        
        if verbose:
            self._print_result(result)

    def _print_result(self, result: ExperimentResult) -> None:
        """Pretty-print experiment result."""
        cfg = result.config
        print(f"\n{'='*70}")
        print(f"Experiment: {cfg.model_name} on {cfg.tournament} {cfg.year}")
        print(f"{'='*70}")
        print(f"Calibrated:        {cfg.calibrate}")
        print(f"Train size:        {result.train_size}")
        print(f"Test size:         {result.test_size}")
        print(f"\nMetrics:")
        print(f"  Log-loss:        {result.log_loss:.4f}")
        print(f"  Brier score:     {result.brier:.4f}")
        print(f"  Accuracy:        {result.accuracy:.4f}")
        if result.calibration_error is not None:
            print(f"  Calibration err: {result.calibration_error:.4f}")
        if result.rps is not None:
            print(f"  RPS:             {result.rps:.4f}")
        print(f"{'='*70}\n")

    def get_best_model(self, tournament: str | None = None, metric: str = "log_loss") -> pd.Series | None:
        """Get best performing model.
        
        Args:
            tournament: Filter by tournament (e.g., 'World Cup'), or None for all
            metric: Metric to sort by (log_loss, brier, accuracy)
            
        Returns:
            Best experiment row as Series, or None if no experiments
        """
        if not self.log_file.exists():
            return None
        
        df = pd.read_csv(self.log_file)
        if tournament:
            df = df[df["tournament"] == tournament]
        
        if df.empty:
            return None
        
        return df.nsmallest(1, metric).iloc[0]

    def summary(self) -> pd.DataFrame | None:
        """Get summary of all experiments."""
        if not self.log_file.exists():
            return None
        return pd.read_csv(self.log_file)


def create_tracker(log_dir: str = "_processed_outputs/experiments") -> ExperimentTracker:
    """Factory function to create a tracker."""
    return ExperimentTracker(log_dir)
