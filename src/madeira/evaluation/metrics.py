"""Métricas pontuais e probabilísticas.

Pontuais: MAE, RMSE, viés (previsto - observado), NSE e skill de MAE contra
persistência e contra o sazonal ingênuo. ``point`` usa exatamente o dia h;
``trajectory`` agrega os dias 1..h.

Probabilísticas (a partir de quantis): perda quantílica média (pinball),
CRPS aproximado = 2 x média das perdas quantílicas sobre os níveis, WQL
(Weighted Quantile Loss, normalizada por sum|y|), cobertura e largura do
intervalo central de 80% (q0,1-q0,9) e cobertura empírica por nível.
"""

from __future__ import annotations

import numpy as np


def pinball(y: np.ndarray, q: np.ndarray, levels) -> np.ndarray:
    """y: (n,), q: (n, Q) -> perda (n, Q)."""
    levels = np.asarray(levels, dtype=float)
    error = y[:, None] - q
    return np.maximum(levels * error, (levels - 1) * error)


def crps_from_quantiles(y: np.ndarray, q: np.ndarray, levels) -> np.ndarray:
    return 2.0 * pinball(y, q, levels).mean(axis=1)


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    error = yhat - y
    denominator = float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "bias": float(error.mean()),
            "nse": 1 - float(np.sum(error ** 2)) / denominator if denominator else np.nan}


def probabilistic_metrics(y: np.ndarray, q: np.ndarray, levels) -> dict:
    levels = list(levels)
    loss = pinball(y, q, levels)
    lo, hi = levels.index(0.1), levels.index(0.9)
    result = {"crps": float(2.0 * loss.mean()),
              "wql": float(2.0 * loss.sum(axis=0).mean() / np.abs(y).sum()),
              "coverage80": float(np.mean((y >= q[:, lo]) & (y <= q[:, hi]))),
              "width80": float(np.mean(q[:, hi] - q[:, lo]))}
    for j, level in enumerate(levels):
        result[f"cov_q{level:g}"] = float(np.mean(y <= q[:, j]))
    return result
