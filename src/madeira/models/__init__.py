"""Registro de modelos por ``kind``; importações pesadas são adiadas."""

from __future__ import annotations

import importlib

REGISTRY = {
    "persistence": ("baselines", "Persistence"),
    "seasonal_naive": ("baselines", "SeasonalNaive"),
    "sarima": ("sarima", "SeasonalARIMA"),
    "lstm": ("lstm", "LSTMForecaster"),
    "timesfm": ("foundation", "TimesFM"),
    "chronos": ("foundation", "Chronos"),
    "moirai": ("foundation", "Moirai"),
}


def model_class(kind: str):
    if kind not in REGISTRY:
        raise KeyError(f"Tipo de modelo desconhecido: {kind}")
    module, name = REGISTRY[kind]
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
