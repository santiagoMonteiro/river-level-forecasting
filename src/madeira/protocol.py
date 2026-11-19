"""Divisões temporais, origens de previsão e controle de informação.

Definições:
- Origem t: última data observada disponível. O modelo recebe y[..t] e prevê
  y[t+1..t+H]. Nenhuma previsão consome observações posteriores à sua origem.
- Seleção: candidatos ajustados com dados até ``selection.fit_end``; origens
  semanais cujos H alvos terminam até ``selection.end``.
- Teste: origens semanais contínuas a partir de ``test.fit_ends[0]`` com todos
  os H alvos até ``test.end``. Cada origem pertence à janela do maior
  ``fit_end <= origem``; os modelos locais são reajustados com dados até esse
  ``fit_end`` (reajuste anual no v2; único no v1).
- Alvos não observados (doadora/interpolação) são mascarados na seleção e
  proibidos no teste.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .io import digest, digest_text


@dataclass
class StationSeries:
    name: str
    code: str
    dates: pd.DatetimeIndex
    values: np.ndarray
    observed: np.ndarray

    def position(self, date) -> int:
        position = self.dates.get_loc(pd.Timestamp(date))
        if not isinstance(position, (int, np.integer)):
            raise ValueError(f"Data ambígua: {date}")
        return int(position)

    def until(self, date) -> np.ndarray:
        return self.values[: self.position(date) + 1].copy()


@dataclass
class ForecastTask:
    """Origens de um bloco de avaliação com históricos e alvos alinhados."""
    origins: pd.DatetimeIndex
    histories: list[np.ndarray]
    targets: np.ndarray
    observed: np.ndarray


class Protocol:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.series: dict[str, StationSeries] = {}
        hashes = {}
        calendar = pd.date_range(cfg.data_start, cfg.data_end, freq="D", name="date")
        for station, code in cfg.stations.items():
            path = cfg.processed_dir / f"{station}.csv"
            if not path.exists():
                raise FileNotFoundError(f"{path} não existe. Execute: madeira prepare-data")
            frame = pd.read_csv(path, parse_dates=["date"])
            if frame["date"].duplicated().any():
                raise ValueError(f"{station}: datas duplicadas")
            frame = frame.set_index("date").reindex(calendar)
            values = pd.to_numeric(frame["river_stage"], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"{station}: a série deve cobrir todos os dias de {calendar[0].date()} "
                                 f"a {calendar[-1].date()}")
            observed = (frame["source"] == "observed").to_numpy()
            self.series[station] = StationSeries(station, code, calendar, values, observed)
            hashes[station] = digest(path)
        self.input_sha256 = hashes
        self._check_test_targets_observed()

    # ------------------------------------------------------------------ ids
    @property
    def description(self) -> dict:
        cfg = self.cfg
        return {"experiment": cfg.raw["experiment"], "selection": cfg.raw["selection"],
                "test": cfg.raw["test"], "input_sha256": self.input_sha256,
                "protocol_code_sha256": digest(__file__)}

    @property
    def protocol_id(self) -> str:
        return digest_text(json.dumps(self.description, sort_keys=True, default=str))

    # -------------------------------------------------------------- origins
    def _origins(self, first, end) -> pd.DatetimeIndex:
        last = pd.Timestamp(end) - pd.Timedelta(days=self.cfg.max_horizon)
        origins = pd.date_range(first, last, freq=f"{self.cfg.origin_step_days}D")
        if origins.empty:
            raise ValueError(f"Nenhuma trajetória completa de {self.cfg.max_horizon} dias até {end}")
        return origins

    def selection_origins(self) -> pd.DatetimeIndex:
        return self._origins(self.cfg.selection_fit_end, self.cfg.selection_end)

    def test_origins(self) -> pd.DatetimeIndex:
        return self._origins(self.cfg.test_fit_ends[0], self.cfg.test_end)

    def test_windows(self) -> list[tuple[int, pd.Timestamp, pd.DatetimeIndex]]:
        """[(índice, fit_end, origens)] — cada origem usa o último fit_end <= origem."""
        origins = self.test_origins()
        fit_ends = pd.DatetimeIndex(self.cfg.test_fit_ends)
        window = fit_ends.searchsorted(origins, side="right") - 1
        if (window < 0).any():
            raise ValueError("Origem de teste anterior ao primeiro fit_end")
        return [(i, fit_ends[i], origins[window == i]) for i in range(len(fit_ends)) if (window == i).any()]

    # ---------------------------------------------------------------- tasks
    def task(self, station: str, origins: pd.DatetimeIndex) -> ForecastTask:
        series = self.series[station]
        h = self.cfg.max_horizon
        positions = series.dates.get_indexer(origins)
        if (positions < 0).any() or (positions + h >= len(series.values)).any():
            raise ValueError("Origens ou alvos fora da série")
        histories = [series.values[: p + 1].copy() for p in positions]
        targets = np.stack([series.values[p + 1: p + 1 + h] for p in positions])
        observed = np.stack([series.observed[p + 1: p + 1 + h] for p in positions])
        return ForecastTask(origins, histories, targets, observed)

    def _check_test_targets_observed(self) -> None:
        start = pd.Timestamp(self.cfg.test_fit_ends[0]) + pd.Timedelta(days=1)
        for station, series in self.series.items():
            window = (series.dates >= start) & (series.dates <= self.cfg.test_end)
            if not series.observed[window].all():
                raise ValueError(f"{station}: o teste contém valores reconstruídos; redesenhe as datas")


def horizon_mae(cfg: ExperimentConfig, task: ForecastTask, point: np.ndarray) -> float:
    """MAE médio nos horizontes principais, ignorando alvos não observados."""
    idx = np.asarray(cfg.horizons) - 1
    errors = np.abs(task.targets[:, idx] - point[:, idx])
    mask = task.observed[:, idx]
    if not mask.any():
        raise ValueError("Nenhum alvo observado para pontuar")
    return float(errors[mask].mean())
