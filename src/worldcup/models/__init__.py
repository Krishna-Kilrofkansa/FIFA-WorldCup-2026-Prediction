"""Model registry for World Cup predictions.

Pluggable models with a common interface for easy comparison and experimentation.
"""

from .registry import get_model, list_models

__all__ = ["get_model", "list_models"]
