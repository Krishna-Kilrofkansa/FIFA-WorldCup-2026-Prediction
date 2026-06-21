"""Model registry and factory for World Cup predictions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseModel

_REGISTRY: dict[str, type] = {}


def register(name: str):
    """Decorator to register a model class."""
    def decorator(cls: type) -> type:
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs) -> BaseModel:
    """Get a model instance by name.
    
    Args:
        name: Model name (e.g., 'linear', 'xgboost')
        **kwargs: Arguments passed to model constructor
        
    Returns:
        Instantiated model
        
    Raises:
        ValueError: If model name not registered
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](**kwargs)


def list_models() -> list[str]:
    """List all registered model names."""
    return list(_REGISTRY.keys())


# Import model implementations to register them
from .linear import LinearModel as _LinearModel
from .tree import TreeModel as _TreeModel

register("linear")(_LinearModel)
register("xgboost")(_TreeModel)

__all__ = ["get_model", "list_models", "register"]
