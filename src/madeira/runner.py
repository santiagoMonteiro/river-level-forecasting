"""Seleção na validação e avaliação no teste para um modelo do experimento.

Fluxo por estação:
1. Para cada candidato e semente: ajuste até ``selection.fit_end`` (a LSTM usa
   a validação apenas para parada antecipada) e previsão das origens de seleção.
2. Seleção do candidato com menor MAE médio (horizontes principais, alvos
   observados, média entre sementes). O teste nunca participa.
3. Para cada janela de teste: reajuste com dados até o ``fit_end`` da janela
   (LSTM com as épocas escolhidas na validação para cada semente) e previsão
   das origens daquela janela, com históricos atualizados até cada origem.

Cada estação concluída é salva e reaproveitada se o protocolo, a
especificação do modelo e o código não mudarem (retomada após falhas).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .io import digest, digest_text, environment, read_json, write_csv, write_json
from .models import REGISTRY, model_class
from .protocol import ForecastTask, Protocol, horizon_mae

QUANTILE_PREFIX = "q"


def quantile_columns(levels) -> list[str]:
    return [f"{QUANTILE_PREFIX}{level:g}" for level in levels]


def prediction_frame(meta: dict, task: ForecastTask, forecast, levels, horizon: int) -> pd.DataFrame:
    n = len(task.origins)
    horizons = np.tile(np.arange(1, horizon + 1), n)
    origins = np.repeat(task.origins.to_numpy(), horizon)
    frame = pd.DataFrame({**meta, "origin": origins, "horizon": horizons,
                          "target_date": pd.to_datetime(origins) + pd.to_timedelta(horizons, unit="D"),
                          "y_true": task.targets.ravel(), "observed": task.observed.ravel(),
                          "y_pred": forecast.point.ravel()})
    if levels:
        values = forecast.quantiles.reshape(n * horizon, len(levels))
        for column, j in zip(quantile_columns(levels), range(len(levels))):
            frame[column] = values[:, j]
    return frame


def _model_code_hash(kind: str) -> str:
    from . import models
    from pathlib import Path
    module = REGISTRY[kind][0]
    files = [Path(models.__file__).with_name(f"{module}.py"), Path(models.__file__).with_name("base.py"),
             Path(__file__)]
    return digest_text("".join(digest(f) for f in files))


def run_model(cfg: ExperimentConfig, name: str, stations: list[str] | None = None) -> None:
    spec = cfg.model(name)
    kind = spec.pop("kind")
    candidates = spec.pop("candidates", [{}])
    seeds = spec.pop("seeds", [0])
    settings = {**spec, "horizons": list(cfg.horizons)}
    cls = model_class(kind)
    protocol = Protocol(cfg)
    protocol_id = protocol.protocol_id
    run_key = digest_text(json.dumps({"protocol_id": protocol_id, "model": cfg.models[name],
                                      "code": _model_code_hash(kind)}, sort_keys=True, default=str))
    directory = cfg.results_dir / name
    station_dir = directory / "stations"
    station_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {"status": "running", "model": name, "kind": kind, "protocol_id": protocol_id,
                "run_key": run_key, "config_file": str(cfg.path.name), "config_sha256": cfg.sha256,
                "protocol": protocol.description, "model_spec": cfg.models[name],
                "environment": environment(), "selected": {},
                "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(manifest_path, manifest)

    def build(candidate, seed):
        return cls(candidate, seed, settings, cfg.quantiles, cfg.max_horizon)

    try:
        for station in stations or list(cfg.stations):
            state_path = station_dir / f"{station}.json"
            if state_path.exists() and read_json(state_path).get("run_key") == run_key:
                print(f"{name} | {station} | já concluída; reaproveitando", flush=True)
                manifest["selected"][station] = read_json(state_path)["selected"]
                continue
            state = _run_station(cfg, protocol, name, station, candidates, seeds, build, protocol_id, station_dir)
            state["run_key"] = run_key
            write_json(state_path, state)
            manifest["selected"][station] = state["selected"]
            write_json(manifest_path, manifest)
        if set(stations or cfg.stations) != set(cfg.stations):
            manifest.update(status="partial", finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(manifest_path, manifest)
            print(f"Execução parcial ({', '.join(stations)}); arquivos por estação em {station_dir}", flush=True)
            return
        _collect(cfg, directory, manifest)
        manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                        predictions_sha256=digest(directory / "test_predictions.csv.gz"))
        write_json(manifest_path, manifest)
        print(f"Concluído: {name}. Resultados em {directory}", flush=True)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(manifest_path, manifest)
        raise


def _run_station(cfg, protocol, name, station, candidates, seeds, build, protocol_id, station_dir) -> dict:
    series = protocol.series[station]
    train = series.until(cfg.selection_fit_end)
    validation = protocol.task(station, protocol.selection_origins())
    search, timings = [], []
    best = (float("inf"), None, None, None)
    for cid, candidate in enumerate(candidates):
        forecasts, details, scores = {}, {}, []
        for seed in seeds:
            print(f"{name} | {station} | seleção | candidato {cid} {candidate} | semente {seed}", flush=True)
            model = build(candidate, seed)
            start = time.perf_counter()
            model.fit(train.copy(), validation=validation)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            forecast = model.predict(validation.histories).check(len(validation.origins), cfg.max_horizon, cfg.quantiles)
            predict_seconds = time.perf_counter() - start
            score = horizon_mae(cfg, validation, forecast.point)
            forecasts[seed], details[seed] = forecast, dict(model.metadata)
            scores.append(score)
            search.append({"station": station, "candidate_id": cid, "seed": seed, "validation_mae": score,
                           "configuration": json.dumps(candidate), "epochs": model.metadata.get("epochs", 0)})
            timings.append({"station": station, "phase": "selection", "window": -1, "candidate_id": cid,
                            "seed": seed, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                            "n_origins": len(validation.origins)})
        if float(np.mean(scores)) < best[0]:
            best = (float(np.mean(scores)), dict(candidate), forecasts, details)
    score, selected, val_forecasts, val_details = best
    if selected is None:
        raise ValueError("Nenhum candidato avaliado")
    frames = [prediction_frame({"protocol_id": protocol_id, "station": station, "model": name, "seed": seed,
                                "split": "validation", "window": -1}, validation, val_forecasts[seed],
                               cfg.quantiles, cfg.max_horizon) for seed in seeds]
    write_csv(station_dir / f"{station}_validation.csv.gz", pd.concat(frames, ignore_index=True))

    test_frames, test_details = [], {}
    for window, fit_end, origins in protocol.test_windows():
        task = protocol.task(station, origins)
        fit_data = series.until(fit_end)
        for seed in seeds:
            print(f"{name} | {station} | teste janela {window} (ajuste até {fit_end.date()}) | semente {seed}",
                  flush=True)
            model = build(selected, seed)
            start = time.perf_counter()
            model.fit(fit_data.copy(), fixed_epochs=val_details[seed].get("epochs"))
            fit_seconds = time.perf_counter() - start
            if hasattr(model, "save"):
                model.save(station_dir / f"{station}_w{window}_seed{seed}")
            start = time.perf_counter()
            forecast = model.predict(task.histories).check(len(origins), cfg.max_horizon, cfg.quantiles)
            predict_seconds = time.perf_counter() - start
            test_frames.append(prediction_frame({"protocol_id": protocol_id, "station": station, "model": name,
                                                 "seed": seed, "split": "test", "window": window},
                                                task, forecast, cfg.quantiles, cfg.max_horizon))
            timings.append({"station": station, "phase": "test", "window": window, "candidate_id": "selected",
                            "seed": seed, "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                            "n_origins": len(origins)})
            test_details[f"w{window}_seed{seed}"] = dict(model.metadata)
    write_csv(station_dir / f"{station}_test.csv.gz", pd.concat(test_frames, ignore_index=True))
    write_csv(station_dir / f"{station}_search.csv", pd.DataFrame(search))
    write_csv(station_dir / f"{station}_timings.csv", pd.DataFrame(timings))
    return {"selected": {"configuration": selected, "validation_mae": score,
                         "validation_models": val_details, "test_models": test_details}}


def _collect(cfg, directory, manifest) -> None:
    for suffix, target in (("_validation.csv.gz", "validation_predictions.csv.gz"),
                           ("_test.csv.gz", "test_predictions.csv.gz"),
                           ("_search.csv", "validation_search.csv"), ("_timings.csv", "timings.csv")):
        frames = [pd.read_csv(directory / "stations" / f"{s}{suffix}") for s in cfg.stations]
        write_csv(directory / target, pd.concat(frames, ignore_index=True))
