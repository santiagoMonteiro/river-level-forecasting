"""Carrega e valida um arquivo TOML de experimento (configs/*.toml)."""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .io import PROJECT_DIR, digest


@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    name: str
    results_dir: Path
    processed_dir: Path
    stations: dict[str, str]
    data_start: pd.Timestamp
    data_end: pd.Timestamp
    horizons: tuple[int, ...]
    max_horizon: int
    origin_step_days: int
    quantiles: tuple[float, ...]
    selection_fit_end: pd.Timestamp
    selection_end: pd.Timestamp
    test_fit_ends: tuple[pd.Timestamp, ...]
    test_end: pd.Timestamp
    models: dict[str, dict] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return digest(self.path)

    def model(self, name: str) -> dict:
        if name not in self.models:
            raise KeyError(f"Modelo '{name}' não está definido em {self.path.name}")
        return copy.deepcopy(self.models[name])


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_DIR / candidate


def load_config(path: str | Path) -> ExperimentConfig:
    path = _resolve(str(path))
    raw = tomllib.loads(path.read_text())
    exp, sel, test = raw["experiment"], raw["selection"], raw["test"]
    cfg = ExperimentConfig(
        path=path, name=exp["name"], results_dir=_resolve(exp["results_dir"]),
        processed_dir=_resolve(exp.get("processed_dir", "data/processed")),
        stations=dict(exp["stations"]),
        data_start=pd.Timestamp(exp["data_start"]), data_end=pd.Timestamp(exp["data_end"]),
        horizons=tuple(exp["horizons"]), max_horizon=int(exp["max_horizon"]),
        origin_step_days=int(exp["origin_step_days"]),
        quantiles=tuple(float(q) for q in exp.get("quantiles", [])),
        selection_fit_end=pd.Timestamp(sel["fit_end"]), selection_end=pd.Timestamp(sel["end"]),
        test_fit_ends=tuple(pd.Timestamp(d) for d in test["fit_ends"]),
        test_end=pd.Timestamp(test["end"]), models=raw.get("models", {}), raw=raw,
    )
    _validate(cfg)
    return cfg


def _validate(cfg: ExperimentConfig) -> None:
    if not cfg.data_start < cfg.selection_fit_end < cfg.selection_end <= cfg.data_end:
        raise ValueError("Esperado data_start < selection.fit_end < selection.end <= data_end")
    fit_ends = list(cfg.test_fit_ends)
    if not fit_ends or fit_ends != sorted(set(fit_ends)):
        raise ValueError("test.fit_ends deve ser não vazio, crescente e sem repetições")
    # O teste começa somente após o período de seleção (sem sobreposição de alvos).
    if fit_ends[0] < cfg.selection_end or cfg.test_end > cfg.data_end:
        raise ValueError("Janelas de teste inconsistentes com a seleção ou com data_end")
    if cfg.origin_step_days < 1 or min(cfg.horizons) < 1 or max(cfg.horizons) > cfg.max_horizon:
        raise ValueError("Horizontes ou passo de origem inválidos")
    if cfg.quantiles and (0.5 not in cfg.quantiles or list(cfg.quantiles) != sorted(cfg.quantiles)):
        raise ValueError("quantiles deve ser crescente e conter 0.5")
    for name, model in cfg.models.items():
        if "kind" not in model:
            raise ValueError(f"models.{name}: campo 'kind' obrigatório")
