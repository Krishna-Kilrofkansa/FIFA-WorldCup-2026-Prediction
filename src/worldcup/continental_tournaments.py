"""Extended backtesting on continental tournaments for validation confidence.

Includes Copa América, African Cup of Nations, UEFA Euro, Gold Cup, AFC Asian Cup.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from . import config as C
from .data import load_intl_results
from .features import FEATURES, build_features_for_matches
from .models import get_model


# Continental tournament configurations
CONTINENTAL_TOURNAMENTS = {
    "Copa América": {
        "name": "Copa América",
        "trophy_winners": {
            2024: "Argentina",
        },
        "backtest_years": [2024],  # Most recent completed edition
        "era_drift_check": [2015, 2016, 2021],  # Older editions for temporal drift analysis
    },
    "African Cup of Nations": {
        "name": "African Cup of Nations",
        "trophy_winners": {
            2023: "Senegal",
        },
        "backtest_years": [2023],  # Most recent completed edition
        "era_drift_check": [2019, 2021],  # Older editions for temporal drift analysis
    },
    "UEFA Euro": {
        "name": "UEFA Euro",
        "trophy_winners": {
            2024: "Spain",
        },
        "backtest_years": [2024],  # Most recent completed edition (2020 has less coverage)
        "era_drift_check": [2016],  # Older edition for temporal drift analysis
    },
    "Gold Cup": {
        "name": "Gold Cup",
        "trophy_winners": {
            2025: "Mexico",
            2023: "Mexico",
        },
        "backtest_years": [2024, 2023],  # Most recent completed editions (2025 if available)
        "era_drift_check": [2019, 2021],  # Older editions for temporal drift analysis
    },
}


def get_tournament_matches(
    tournament_name: str,
    year: int,
    days_before: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get matches for a continental tournament split into train/test.
    
    Args:
        tournament_name: Name of tournament (e.g., "Copa América")
        year: Tournament year
        days_before: Days of data to use for training (before tournament start)
        
    Returns:
        Tuple of (train_matches, test_matches) DataFrames
        
    Raises:
        ValueError: If tournament not found or no test data available
    """
    intl = load_intl_results()
    
    # Filter to tournament matches
    tournament_matches = intl[intl["tournament"] == tournament_name].copy()
    tournament_matches["year"] = tournament_matches["date"].dt.year
    
    year_matches = tournament_matches[tournament_matches["year"] == year]
    if year_matches.empty:
        raise ValueError(f"No matches found for {tournament_name} {year}")
    
    # Split by date
    tournament_start = year_matches["date"].min()
    cutoff = tournament_start - pd.Timedelta(days=days_before)
    
    train = intl[(intl["date"] < cutoff)]
    test = year_matches
    
    if test.empty:
        raise ValueError(f"No test matches found for {tournament_name} {year}")
    
    return train, test


def backtest_tournament(
    model_name: str,
    tournament_name: str,
    year: int,
    calibrate: bool = True,
    hyperparams: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Backtest a model on a continental tournament.
    
    Args:
        model_name: Name of model ('linear', 'xgboost')
        tournament_name: Name of tournament
        year: Tournament year
        calibrate: Whether to calibrate model
        hyperparams: Optional hyperparameters
        
    Returns:
        Dictionary with results, metrics, and model
    """
    from .analysis import evaluation as ev
    
    # Get tournament data
    train_intl, test_intl = get_tournament_matches(tournament_name, year)
    
    # Build features
    train_features = build_features_for_matches(train_intl)
    test_features = build_features_for_matches(test_intl)
    
    # Train model
    model = get_model(model_name, calibrate=calibrate, hyperparams=hyperparams)
    model.fit(train_features[FEATURES], train_features["y"])
    
    # Evaluate
    proba = model.predict_proba(test_features)
    y_true = test_features["y"].to_numpy()
    
    results = {
        "model": model,
        "test": test_features.copy(),
        "test": test_features.copy(),
    }
    results["test"][["p_team1", "p_draw", "p_team2"]] = proba
    
    metrics = {
        "tournament": tournament_name,
        "year": year,
        "model_name": model_name,
        "log_loss": ev.log_loss(proba, y_true),
        "brier": ev.brier_multiclass(proba, y_true),
        "accuracy": ev.accuracy(proba, y_true),
        "train_size": len(train_features),
        "test_size": len(test_features),
    }
    
    return {**results, **metrics}


def backtest_all_continental(
    model_name: str = "linear",
    calibrate: bool = True,
    hyperparams: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Run backtests across all major continental tournaments.
    
    Args:
        model_name: Model name
        calibrate: Whether to calibrate
        hyperparams: Optional hyperparameters
        
    Returns:
        DataFrame with results from all tournaments
    """
    all_results = []
    
    for tournament_name, config in CONTINENTAL_TOURNAMENTS.items():
        for year in config["backtest_years"]:
            try:
                result = backtest_tournament(
                    model_name=model_name,
                    tournament_name=tournament_name,
                    year=year,
                    calibrate=calibrate,
                    hyperparams=hyperparams,
                )
                all_results.append({
                    "tournament": tournament_name,
                    "year": year,
                    "model": model_name,
                    "log_loss": result["log_loss"],
                    "brier": result["brier"],
                    "accuracy": result["accuracy"],
                    "train_size": result["train_size"],
                    "test_size": result["test_size"],
                })
                print(f"✓ {tournament_name} {year}: LL={result['log_loss']:.4f}")
            except Exception as e:
                print(f"✗ {tournament_name} {year}: {e}")
    
    return pd.DataFrame(all_results)
