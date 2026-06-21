"""Model comparison with baseline (Elo-only, class-prior) for fairness validation.

Phase 4: Ensure comparison includes floor baseline models for context.
"""

from __future__ import annotations

import pandas as pd

from . import config as C
try:
    from src.analysis import evaluation as ev
except ImportError:
    from ..analysis import evaluation as ev
from .features import FEATURES, build_dataset
from .models import get_model

# Elo-only baseline features
ELO_ONLY = ["d_elo", "home_field"]


def run_baseline_models(year: int) -> dict[str, dict]:
    """Run baseline models (Elo-only, class-prior) for sanity-checking.
    
    Args:
        year: World Cup year
        
    Returns:
        Dictionary with baseline results
    """
    data = build_dataset(year)
    train, test = data["train"], data["test"]
    y_true = test["y"].to_numpy()
    
    results = {}
    
    # Baseline 1: Elo-only (minimal features)
    print(f"\n{'='*70}")
    print(f"Baseline 1: Elo-only (minimal features)")
    print(f"{'='*70}")
    elo_model = get_model("linear", calibrate=True)
    elo_model.fit(train[ELO_ONLY], train["y"])
    proba_elo = elo_model.predict_proba(test)
    metrics_elo = elo_model.evaluate(test, y_true)
    
    print(f"Log-loss:        {metrics_elo.log_loss:.4f}")
    print(f"Brier score:     {metrics_elo.brier:.4f}")
    print(f"Accuracy:        {metrics_elo.accuracy:.4f}")
    
    results["elo_only"] = {
        "model": elo_model,
        "proba": proba_elo,
        "metrics": metrics_elo,
    }
    
    # Baseline 2: Class prior (no features, just historical distribution)
    print(f"\n{'='*70}")
    print(f"Baseline 2: Class Prior (historical distribution)")
    print(f"{'='*70}")
    proba_prior = ev.class_prior_proba(train["y"].to_numpy(), len(test))
    
    log_loss_prior = ev.log_loss(proba_prior, y_true)
    brier_prior = ev.brier_multiclass(proba_prior, y_true)
    accuracy_prior = ev.accuracy(proba_prior, y_true)
    
    print(f"Log-loss:        {log_loss_prior:.4f}")
    print(f"Brier score:     {brier_prior:.4f}")
    print(f"Accuracy:        {accuracy_prior:.4f}")
    print(f"(Class distribution: H={train['y'].value_counts()[0]/len(train):.1%}, "
          f"D={train['y'].value_counts()[1]/len(train):.1%}, "
          f"A={train['y'].value_counts()[2]/len(train):.1%})")
    
    results["class_prior"] = {
        "proba": proba_prior,
        "metrics": {
            "log_loss": log_loss_prior,
            "brier": brier_prior,
            "accuracy": accuracy_prior,
        }
    }
    
    return results


def compare_all_models_with_baselines(
    year: int,
    models: list[str] | None = None,
    n_sims: int = 5000,
) -> pd.DataFrame:
    """Compare models (linear, xgboost) against baselines (Elo-only, class-prior).
    
    **Phase 4 Validation**: Ensures floor baseline is included so deltas are meaningful.
    
    Args:
        year: World Cup year
        models: List of model names (default: all registered models)
        n_sims: Number of simulations per model
        
    Returns:
        Comparison DataFrame with baselines + main models
    """
    from .models import list_models as get_registered_models
    from .run_v2 import run_world_cup
    
    if models is None:
        models = get_registered_models()
    
    results = []
    
    # Run baselines first
    print(f"\n{'#'*70}")
    print(f"# BASELINES (sanity-check floor)")
    print(f"{'#'*70}")
    baseline_results = run_baseline_models(year)
    
    results.append({
        "model": "class-prior",
        "log_loss": baseline_results["class_prior"]["metrics"]["log_loss"],
        "brier": baseline_results["class_prior"]["metrics"]["brier"],
        "accuracy": baseline_results["class_prior"]["metrics"]["accuracy"],
        "delta_vs_prior": 0.0,
        "type": "baseline",
    })
    
    results.append({
        "model": "elo-only",
        "log_loss": baseline_results["elo_only"]["metrics"].log_loss,
        "brier": baseline_results["elo_only"]["metrics"].brier,
        "accuracy": baseline_results["elo_only"]["metrics"].accuracy,
        "delta_vs_prior": baseline_results["elo_only"]["metrics"].accuracy - baseline_results["class_prior"]["metrics"]["accuracy"],
        "type": "baseline",
    })
    
    baseline_accuracy = baseline_results["class_prior"]["metrics"]["accuracy"]
    
    # Run main models
    print(f"\n{'#'*70}")
    print(f"# MAIN MODELS (vs. class-prior baseline)")
    print(f"{'#'*70}")
    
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
                "delta_vs_prior": result["metrics"].accuracy - baseline_accuracy,
                "type": "main",
            })
        except Exception as e:
            print(f"Error running {model_name}: {e}")
    
    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values("accuracy", ascending=False)
    comparison.to_csv(C.OUT / f"model_comparison_with_baselines_{year}.csv", index=False)
    
    print(f"\n{'='*70}")
    print(f"Model Comparison - World Cup {year} (With Baselines)")
    print(f"{'='*70}")
    print(comparison.to_string(index=False))
    
    # Highlight improvements
    print(f"\n{'='*70}")
    print(f"Improvement Analysis")
    print(f"{'='*70}")
    baseline_ll = results[0]["log_loss"]  # class-prior
    for row in results:
        if row["type"] == "main":
            ll_improvement = (baseline_ll - row["log_loss"]) / baseline_ll * 100
            print(f"{row['model']:15s}: "
                  f"LL={row['log_loss']:.4f} ({ll_improvement:+.1f}% vs baseline), "
                  f"Acc={row['accuracy']:.4f} ({row['delta_vs_prior']:+.1%} vs baseline)")
    
    return comparison


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Compare models with baseline sanity checks")
    ap.add_argument("--year", type=int, default=2022, choices=[2018, 2022])
    ap.add_argument("--sims", type=int, default=5000)
    args = ap.parse_args()
    
    compare_all_models_with_baselines(args.year, n_sims=args.sims)
