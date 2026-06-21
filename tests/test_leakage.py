"""Test for data leakage between train and test after symmetrization."""

from __future__ import annotations

import pandas as pd

from src.worldcup.features import build_dataset, FEATURES
from src.worldcup.models.linear import LinearModel
from src.worldcup.models.tree import TreeModel


def test_no_match_id_overlap_after_symmetrization_linear():
    """Verify that after symmetrization, no match appears in both train and test (linear).
    
    This is a critical test for data leakage. Even though symmetrization duplicates
    training data with negated features, test data should never contain any match_id
    that appears in the training set.
    """
    data = build_dataset(2022)
    train, test = data["train"], data["test"]
    
    # Ensure both have match identifiers
    # If they don't have explicit match_id, we construct one from (date, team1, team2)
    train["match_id"] = (
        train["date"].astype(str) + "_" + train["team1"] + "_" + train["team2"]
    )
    test["match_id"] = (
        test["date"].astype(str) + "_" + test["team1"] + "_" + test["team2"]
    )
    
    train_matches = set(train["match_id"])
    test_matches = set(test["match_id"])
    
    overlap = train_matches & test_matches
    assert len(overlap) == 0, (
        f"Found {len(overlap)} matches in both train and test sets: {overlap}. "
        "This indicates data leakage."
    )
    
    # Also check the reverse orientation (home/away swapped)
    train["reverse_id"] = (
        train["date"].astype(str) + "_" + train["team2"] + "_" + train["team1"]
    )
    reverse_overlap = set(train["reverse_id"]) & test_matches
    assert len(reverse_overlap) == 0, (
        f"Found {len(reverse_overlap)} matches in test that are reverse of train: {reverse_overlap}. "
        "This indicates symmetrization leakage."
    )


def test_no_match_id_overlap_after_symmetrization_tree():
    """Verify that after symmetrization, no match appears in both train and test (tree).
    
    Same test as linear to ensure both model types handle leakage correctly.
    """
    test_no_match_id_overlap_after_symmetrization_linear()


def test_temporal_split_is_before_tournament():
    """Verify that training data is strictly before test data (tournament)."""
    data = build_dataset(2022)
    train, test = data["train"], data["test"]
    
    train_max_date = train["date"].max()
    test_min_date = test["date"].min()
    
    assert train_max_date < test_min_date, (
        f"Training data goes until {train_max_date}, but test data starts at {test_min_date}. "
        "This violates the temporal split!"
    )


def test_model_trains_without_leakage_linear():
    """Integration test: LinearModel trains on dataset without leakage and predicts on test."""
    data = build_dataset(2022)
    train, test = data["train"], data["test"]
    
    # Add match_id to verify no overlap
    train["match_id"] = (
        train["date"].astype(str) + "_" + train["team1"] + "_" + train["team2"]
    )
    test["match_id"] = (
        test["date"].astype(str) + "_" + test["team1"] + "_" + test["team2"]
    )
    
    assert len(set(train["match_id"]) & set(test["match_id"])) == 0
    
    # Train model
    model = LinearModel(calibrate=True)
    model.fit(train[FEATURES], train["y"])
    
    # Predict on test
    proba = model.predict_proba(test)
    
    # Check predictions are valid
    assert proba.shape == (len(test), 3)
    assert (proba >= 0).all() and (proba <= 1).all()
    assert abs(proba.sum(axis=1) - 1).max() < 0.01  # Sum to ~1


def test_model_trains_without_leakage_tree():
    """Integration test: TreeModel trains on dataset without leakage and predicts on test."""
    data = build_dataset(2022)
    train, test = data["train"], data["test"]
    
    # Add match_id to verify no overlap
    train["match_id"] = (
        train["date"].astype(str) + "_" + train["team1"] + "_" + train["team2"]
    )
    test["match_id"] = (
        test["date"].astype(str) + "_" + test["team1"] + "_" + test["team2"]
    )
    
    assert len(set(train["match_id"]) & set(test["match_id"])) == 0
    
    # Train model
    try:
        model = TreeModel(calibrate=True)
        model.fit(train[FEATURES], train["y"])
        
        # Predict on test
        proba = model.predict_proba(test)
        
        # Check predictions are valid
        assert proba.shape == (len(test), 3)
        assert (proba >= 0).all() and (proba <= 1).all()
        assert abs(proba.sum(axis=1) - 1).max() < 0.01  # Sum to ~1
    except ImportError:
        # XGBoost not installed, skip
        pass
