"""SARIMA anual restrito (p,d,q)(0,1,0)[365] com parâmetros fixos na avaliação.

A diferença anual z[t] = y[t] - y[t-365] é calculada explicitamente e um
ARIMA(p,d,q) é ajustado a z/escala. A previsão volta à escala original somando
as defasagens anuais observadas (H <= 365). Quantis: normais a partir da
variância de previsão do espaço de estados, deslocados pelas mesmas
defasagens (que são valores conhecidos na origem).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..io import write_json
from ..progress import progress, status
from .base import Forecast, ForecastModel


class SeasonalARIMA(ForecastModel):
    name = "sarima"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.period = int(self.settings.get("seasonal_period", 365))
        self.order = tuple(self.candidate["order"])
        self.metadata.update(order=self.order, seasonal_order=[0, 1, 0, self.period], trend="none")

    def fit(self, train, validation=None, fixed_epochs=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        if len(train) <= self.period + 10:
            raise ValueError("Poucas observações para a diferença anual")
        self.consumed = len(train)
        differences = train[self.period:] - train[:-self.period]
        self.scale = max(float(np.std(differences)), 1.0)
        model = SARIMAX(differences / self.scale, order=self.order, trend="n",
                        enforce_stationarity=True, enforce_invertibility=True)
        attempts, start_params = [], None
        max_iterations = int(self.settings.get("max_iterations", 300))
        for optimizer in self.settings.get("optimizers", ["lbfgs", "powell"]):
            status(f"  SARIMA {self.order}: otimizador={optimizer}")
            with progress(desc=f"SARIMA {optimizer}", unit="iteração", leave=False) as bar:
                self.result = model.fit(disp=False, maxiter=max_iterations, cov_type="none",
                                        method=optimizer, start_params=start_params,
                                        callback=lambda _: bar.update(1))
            converged = bool(self.result.mle_retvals.get("converged", False))
            attempts.append({"optimizer": optimizer, "converged": converged})
            if converged and np.isfinite(self.result.params).all():
                break
            if np.isfinite(self.result.params).all():
                start_params = self.result.params
        else:
            raise ValueError(f"SARIMA {self.order} não convergiu")
        self.metadata.update(scale=self.scale, parameters=self.result.params.tolist(),
                             converged=True, optimization_attempts=attempts)

    def predict(self, histories):
        h = self.horizon
        if h > self.period:
            raise ValueError("A inversão sazonal exige H <= período sazonal")
        points, quantiles = [], []
        z = norm.ppf(self.levels) if self.levels else None
        for history in progress(histories, desc="SARIMA previsões", unit="origem", leave=False):
            if len(history) < self.consumed:
                raise ValueError("Origens do SARIMA devem ser cronológicas e posteriores ao ajuste")
            if len(history) > self.consumed:
                new = history[self.consumed:] - history[self.consumed - self.period:-self.period]
                self.result = self.result.extend(new / self.scale)
                self.consumed = len(history)
            lags = history[len(history) - self.period: len(history) - self.period + h]
            if z is None:
                points.append(np.asarray(self.result.forecast(h)) * self.scale + lags)
                continue
            fc = self.result.get_forecast(h)
            mean = np.asarray(fc.predicted_mean) * self.scale
            sd = np.sqrt(np.asarray(fc.var_pred_mean)) * self.scale
            points.append(mean + lags)
            quantiles.append(mean[:, None] + lags[:, None] + sd[:, None] * z[None, :])
        return Forecast(np.asarray(points), np.asarray(quantiles) if z is not None else None)

    def save(self, path):
        write_json(path.with_suffix(".json"), self.metadata)
