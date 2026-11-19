"""Baselines ingênuos com quantis empíricos dos resíduos do período de ajuste.

- Persistência: ŷ[t+h] = y[t].
- Sazonal ingênuo: ŷ[t+h] = y[t+h-365] (defasagem fixa de 365 dias; h <= 365).

Previsão pontual = valor ingênuo. Os quantis somam ao valor ingênuo os quantis
empíricos, por horizonte, dos resíduos y[t+h] - ŷ[t+h] calculados somente no
período de ajuste (não condicionais à estação do ano).
"""

from __future__ import annotations

import numpy as np

from .base import Forecast, ForecastModel

SEASONAL_LAG = 365


class _Naive(ForecastModel):
    def _point(self, history: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _residuals(self, train: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(self, train, validation=None, fixed_epochs=None):
        if self.levels:
            residuals = self._residuals(np.asarray(train, dtype=float))   # (n, H)
            self.offsets = np.quantile(residuals, self.levels, axis=0).T  # (H, Q)
            self.metadata["residual_samples"] = int(residuals.shape[0])

    def predict(self, histories):
        point = np.stack([self._point(np.asarray(h, dtype=float)) for h in histories])
        quantiles = None
        if self.levels:
            quantiles = np.sort(point[:, :, None] + self.offsets[None], axis=-1)
        return Forecast(point, quantiles)


class Persistence(_Naive):
    name = "persistence"

    def _point(self, history):
        return np.repeat(history[-1], self.horizon)

    def _residuals(self, train):
        h = self.horizon
        n = len(train) - h
        windows = np.lib.stride_tricks.sliding_window_view(train[1:], h)[:n]
        return windows - train[:n, None]


class SeasonalNaive(_Naive):
    name = "seasonal_naive"

    def _point(self, history):
        if self.horizon > SEASONAL_LAG:
            raise ValueError("Sazonal ingênuo exige H <= 365")
        start = len(history) - SEASONAL_LAG
        return history[start:start + self.horizon].copy()

    def _residuals(self, train):
        h = self.horizon
        origins = np.arange(SEASONAL_LAG - 1, len(train) - h)
        offsets = np.arange(1, h + 1)
        target = train[origins[:, None] + offsets]
        naive = train[origins[:, None] + offsets - SEASONAL_LAG]
        return target - naive
