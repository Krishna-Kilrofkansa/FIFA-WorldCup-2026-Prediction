"""Refactored World Cup pipeline with model registry and experiment tracking."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import config as C
from .experiments import ExperimentConfig, ExperimentResult, create_tracker
from .features import FEATURES, build_dataset
from .models import get_model, list_models
from .simulate import simulate


def run_world_cup(
    year: int,
    model_name: str = "linear",
    n_sims: int = 20000,
    calibrate: bool = True,
    hyperparams: dict | None = None,
    track_experiment: bool = True,
) -> dict:
    """Run World Cup backtest with specified model.
    
    Args:
        year: World Cup year (2018 or 2022)
        model_name: Model type ('linear' or 'xgboost')
        n_sims: Number of Monte Carlo simulations
        calibrate: Whether to apply calibration
        hyperparams: Optional model hyperparameters
        track_experiment: Whether to log experiment
        
    Returns:
        Dictionary with results, metrics, and model
    """
    print(f"\n{'='*70}")
    print(f"World Cup {year} | Model: {model_name} | Calibrated: {calibrate}")
    print(f"{'='*70}")
    
    # Build dataset
    data = build_dataset(year)
    train, test = data["train"], data["test"]
    
    # Train model
    model = get_model(model_name, calibrate=calibrate, hyperparams=hyperparams or {})
    model.fit(train[FEATURES], train["y"])
    
    # Evaluate
    proba = model.predict_proba(test)
    y_true = test["y"].to_numpy()
    
    # Get metrics
    metrics = model.evaluate(test, y_true)
    
    # Prepare test output
    test_out = test.copy()
    test_out[["p_team1", "p_draw", "p_team2"]] = proba
    
    # Print metrics
    print(f"\nTraining matches: {len(train)}")
    print(f"Test matches:     {len(test)}")
    print(f"\nHeld-out tournament metrics (lower is better):")
    print(f"  Log-loss:        {metrics.log_loss:.4f}")
    print(f"  Brier score:     {metrics.brier:.4f}")
    print(f"  Accuracy:        {metrics.accuracy:.4f}")
    if metrics.calibration_error is not None:
        print(f"  Calibration err: {metrics.calibration_error:.4f}")
    
    # Save predictions
    cols = ["date", "team1", "team2", "stage", "p_team1", "p_draw", "p_team2", "result", "y"]
    test_out["result"] = test_out["y"].map({0: "H", 1: "D", 2: "A"})
    test_out[[c for c in cols if c in test_out.columns]].to_csv(
        C.OUT / f"predictions_{year}_{model_name}.csv", index=False
    )
    
    # Run simulation
    sim = simulate(year, model, n_sims=n_sims)
    print(f"\nTitle probabilities (top 8, {n_sims} sims):")
    print(sim.head(8).to_string(index=False))
    
    # Check actual winner
    actual = {2018: "France", 2022: "Argentina"}.get(year)
    if actual is not None:
        row = sim[sim["team"] == actual]
        if not row.empty:
            print(f"\nActual winner {actual}: "
                  f"modelled title prob = {row.iloc[0]['Champion']:.3f}, "
                  f"reach final = {row.iloc[0]['Final']:.3f}")
    
    sim.to_csv(C.OUT / f"simulation_{year}_{model_name}.csv", index=False)
    
    result = {
        "model": model,
        "test": test_out,
        "simulation": sim,
        "metrics": metrics,
        "data": data,
    }
    
    # Track experiment
    if track_experiment:
        tracker = create_tracker()
        exp_result = ExperimentResult(
            config=ExperimentConfig(
                model_name=model_name,
                model_hyperparams=hyperparams or {},
                features=FEATURES,
                tournament="FIFA World Cup",
                year=year,
                calibrate=calibrate,
            ),
            log_loss=metrics.log_loss,
            brier=metrics.brier,
            accuracy=metrics.accuracy,
            calibration_error=metrics.calibration_error,
            train_size=len(train),
            test_size=len(test),
        )
        tracker.log_experiment(exp_result, verbose=False)
    
    return result


def compare_models(
    year: int,
    models: list[str] | None = None,
    n_sims: int = 5000,
) -> pd.DataFrame:
    """Compare multiple models on a World Cup.
    
    Args:
        year: World Cup year
        models: List of model names, or None for all
        n_sims: Number of simulations per model
        
    Returns:
        Comparison DataFrame
    """
    if models is None:
        models = list_models()
    
    results = []
    for model_name in models:
        try:
            result = run_world_cup(
                year=year,
                model_name=model_name,
                n_sims=n_sims,
                track_experiment=True,
            )
            results.append({
                "model": model_name,
                "log_loss": result["metrics"].log_loss,
                "brier": result["metrics"].brier,
                "accuracy": result["metrics"].accuracy,
                "calibration_error": result["metrics"].calibration_error,
            })
        except Exception as e:
            print(f"Error running {model_name}: {e}")
    
    comparison = pd.DataFrame(results)
    comparison.to_csv(C.OUT / f"model_comparison_{year}.csv", index=False)
    
    print(f"\n{'='*70}")
    print(f"Model Comparison - World Cup {year}")
    print(f"{'='*70}")
    print(comparison.to_string(index=False))
    
    return comparison


def main():
    """CLI entrypoint."""
    ap = argparse.ArgumentParser(description="World Cup prediction with pluggable models")
    ap.add_argument("--year", type=int, choices=[2018, 2022], help="World Cup year")
    ap.add_argument("--model", type=str, default="linear", help=f"Model type ({', '.join(list_models())})")
    ap.add_argument("--sims", type=int, default=20000, help="Number of Monte Carlo sims")
    ap.add_argument("--no-calibrate", action="store_true", help="Disable calibration")
    ap.add_argument("--compare", action="store_true", help="Compare all models")
    ap.add_argument("--continental", action="store_true", help="Run continental tournament backtests")
    args = ap.parse_args()
    
    years = [args.year] if args.year else [2018, 2022]
    
    if args.continental:
        from .continental_tournaments import backtest_all_continental
        print("\n" + "="*70)
        print("Continental Tournament Backtests")
        print("="*70)
        for model in ["linear", "xgboost"]:
            try:
                results = backtest_all_continental(model, calibrate=not args.no_calibrate)
                results.to_csv(C.OUT / f"continental_{model}.csv", index=False)
                print(f"\n{model.upper()} Results:")
                print(results.to_string())
            except Exception as e:
                print(f"Skipping {model}: {e}")
    
    elif args.compare:
        for year in years:
            compare_models(year, n_sims=args.sims)
    
    else:
        for year in years:
            run_world_cup(
                year=year,
                model_name=args.model,
                n_sims=args.sims,
                calibrate=not args.no_calibrate,
            )
    
    print(f"\nOutputs written to {C.OUT}")


if __name__ == "__main__":
    main()
