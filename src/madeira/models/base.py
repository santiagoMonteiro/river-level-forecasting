"""Interface comum dos modelos.

Cada modelo é construído com ``(candidate, seed, settings, quantiles, max_horizon)``
e implementa:

- ``fit(train, validation=None, fixed_epochs=None)``: ``train`` termina no
  fim do período de ajuste; ``validation`` é um ``ForecastTask`` usado só para
  parada antecipada (LSTM). Modelos pré-treinados não ajustam pesos.
- ``predict(histories) -> Forecast``: históricos terminam na origem.
- ``metadata``: dicionário serializável registrado no manifest.
- ``save(path)`` opcional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Forecast:
    point: np.ndarray                      # (n_origens, H)
    quantiles: np.ndarray | None = None    # (n_origens, H, Q) ou None

    def check(self, n: int, horizon: int, levels: tuple[float, ...]) -> "Forecast":
        if self.point.shape != (n, horizon) or not np.isfinite(self.point).all():
            raise ValueError(f"Previsão pontual inválida: {self.point.shape}")
        if levels:
            if self.quantiles is None or self.quantiles.shape != (n, horizon, len(levels)):
                raise ValueError("Quantis ausentes ou com formato inválido")
            if not np.isfinite(self.quantiles).all():
                raise ValueError("Quantis não finitos")
            # Quantis monotônicos (cruzamentos são reordenados e registrados pelo modelo).
            if (np.diff(self.quantiles, axis=-1) < -1e-6).any():
                raise ValueError("Quantis não monotônicos")
        return self


class ForecastModel:
    name = "base"

    def __init__(self, candidate: dict, seed: int, settings: dict, quantiles: tuple[float, ...],
                 max_horizon: int):
        self.candidate = dict(candidate)
        self.seed = seed
        self.settings = dict(settings)
        self.levels = tuple(quantiles)
        self.horizon = max_horizon
        self.metadata: dict = {"candidate": self.candidate, "seed": seed}

    def fit(self, train: np.ndarray, validation=None, fixed_epochs=None) -> None:
        pass

    def predict(self, histories: list[np.ndarray]) -> Forecast:
        raise NotImplementedError

    def context(self) -> int | None:
        return self.candidate.get("context_length")

    def _check_context(self, histories: list[np.ndarray]) -> int:
        context = self.context()
        if context is not None and any(len(h) < context for h in histories):
            raise ValueError(f"{self.name}: histórico menor que o contexto {context}")
        return context


def select_levels(available: list[float], wanted: tuple[float, ...]) -> list[int]:
    """Índices dos quantis desejados dentre os oferecidos nativamente pelo modelo."""
    indices = []
    for level in wanted:
        matches = [i for i, a in enumerate(available) if abs(a - level) < 1e-9]
        if not matches:
            raise ValueError(f"Quantil {level} não é oferecido nativamente: {available}")
        indices.append(matches[0])
    return indices
