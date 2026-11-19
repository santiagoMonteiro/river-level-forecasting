"""Estratificação descritiva dos erros por fase climatológica e extremos.

Referência: período até ``selection.end`` (anterior a todo o teste).
- Fase: climatologia por dia do ano (29/02 excluído e mapeado para 28/02),
  suavizada por média móvel cíclica de 31 dias. Dias no quartil inferior da
  climatologia = ``seca``; no superior = ``cheia``; demais = ``enchente`` (derivada
  >= 0) ou ``vazante``.
- Extremo: alvo observado <= q10 (``extremo_baixo``) ou >= q90 (``extremo_alto``)
  da série diária de referência. Classifica alvos retrospectivamente; não é alerta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _day_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    days = np.where((dates.month == 2) & (dates.day == 29), 28, dates.day)
    mapped = pd.to_datetime({"year": np.full(len(dates), 2001), "month": dates.month, "day": days})
    return mapped.dt.dayofyear.to_numpy()


def climatology_rules(dates: pd.DatetimeIndex, values: np.ndarray, reference_end) -> dict:
    mask = dates <= pd.Timestamp(reference_end)
    ref_dates, ref_values = dates[mask], values[mask]
    keep = ~((ref_dates.month == 2) & (ref_dates.day == 29))
    doy = _day_of_year(ref_dates[keep])
    clim = pd.Series(ref_values[keep]).groupby(doy).mean().reindex(range(1, 366)).to_numpy()
    smooth = np.mean([np.roll(clim, s) for s in range(-15, 16)], axis=0)
    low, high = np.quantile(smooth, [0.25, 0.75])
    slope = np.roll(smooth, -1) - np.roll(smooth, 1)
    phase = np.where(smooth <= low, "seca", np.where(smooth >= high, "cheia",
                     np.where(slope >= 0, "enchente", "vazante")))
    q10, q90 = np.quantile(ref_values, [0.10, 0.90])
    return {"phase": phase, "q10": float(q10), "q90": float(q90)}


def classify(frame: pd.DataFrame, rules: dict) -> pd.DataFrame:
    result = frame.copy()
    dates = pd.DatetimeIndex(result.target_date)
    result["phase"] = rules["phase"][_day_of_year(dates) - 1]
    result["extreme"] = np.where(result.y_true <= rules["q10"], "extremo_baixo",
                                 np.where(result.y_true >= rules["q90"], "extremo_alto", "intermediario"))
    result["year"] = dates.year
    return result
