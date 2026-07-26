from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import ForecastModel

ModelFactory = Callable[..., ForecastModel]
_MODEL_REGISTRY: dict[str, ModelFactory] = {}


def register_model(name: str) -> Callable[[ModelFactory], ModelFactory]:
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Model registry name cannot be empty.")

    def decorator(factory: ModelFactory) -> ModelFactory:
        if normalized_name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{normalized_name}' is already registered.")
        _MODEL_REGISTRY[normalized_name] = factory
        return factory

    return decorator


def build_model(name: str, *, input_size: int, **params: Any) -> ForecastModel:
    normalized_name = name.strip().lower()
    if normalized_name not in _MODEL_REGISTRY:
        choices = ", ".join(available_models()) or "<none>"
        raise KeyError(f"Unknown model '{name}'. Available models: {choices}.")
    return _MODEL_REGISTRY[normalized_name](input_size=input_size, **params)


def available_models() -> tuple[str, ...]:
    return tuple(sorted(_MODEL_REGISTRY))
