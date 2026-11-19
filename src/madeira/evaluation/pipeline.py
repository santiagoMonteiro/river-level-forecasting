"""Avaliação completa de um experimento a partir das previsões salvas.

Saídas em ``<results_dir>/evaluation/``:
- ``point_metrics.csv``: MAE/RMSE/viés/NSE/skill por estação, modelo, horizonte e
  escopo (point/trajectory), média e desvio entre sementes.
- ``point_metrics_by_window.csv``: idem por janela de teste (ano).
- ``probabilistic_metrics.csv``: CRPS, WQL, cobertura/largura 80% e cobertura por nível.
- ``origin_losses.csv``: perdas por origem (média entre sementes) — base dos testes.
- ``dm_tests.csv``: Diebold-Mariano-HLN + Holm para a família de contrastes,
  com IC bootstrap da diferença média e sensibilidade ao tamanho do bloco.
- ``mcs.csv``: Model Confidence Set por estação e horizonte (MAE e CRPS).
- ``friedman.json``: ranks médios, Friedman e CD de Nemenyi.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..io import digest, read_json, write_csv, write_json
from ..protocol import Protocol
from ..runner import quantile_columns
from .metrics import crps_from_quantiles, point_metrics, probabilistic_metrics
from .stats import (block_bootstrap_ci, diebold_mariano, friedman_nemenyi, holm, model_confidence_set,
                    overlap_lag, ratio_bootstrap_ci)

DEFAULTS = {"alpha": 0.05, "mcs_alpha": 0.10, "block_lengths": [7, 13, 26], "primary_block": 13,
            "replicates": 10000, "seed": 2026, "references": ["persistence", "seasonal_naive"],
            "contrasts": []}


def load_predictions(cfg: ExperimentConfig, models: list[str] | None) -> tuple[pd.DataFrame, dict]:
    protocol = Protocol(cfg)
    models = models or [m for m in cfg.models if (cfg.results_dir / m / "manifest.json").exists()]
    frames, manifests = [], {}
    expected = None
    for model in models:
        directory = cfg.results_dir / model
        manifest = read_json(directory / "manifest.json")
        if manifest["status"] != "complete" or manifest["protocol_id"] != protocol.protocol_id:
            raise ValueError(f"{model}: execução incompleta ou de outro protocolo")
        path = directory / "test_predictions.csv.gz"
        if digest(path) != manifest["predictions_sha256"]:
            raise ValueError(f"{model}: previsões alteradas após a execução")
        frame = pd.read_csv(path, parse_dates=["origin", "target_date"])
        keys = frame.loc[frame.seed == frame.seed.min(), ["station", "origin", "horizon", "y_true"]]
        keys = keys.sort_values(["station", "origin", "horizon"]).reset_index(drop=True)
        if expected is None:
            expected = keys
        elif not keys.equals(expected):
            raise ValueError(f"{model}: cobertura de origens/alvos difere dos demais modelos")
        if frame.groupby("seed").size().nunique() != 1 or not frame["observed"].all():
            raise ValueError(f"{model}: sementes incompletas ou alvos não observados no teste")
        frames.append(frame)
        manifests[model] = manifest
    return pd.concat(frames, ignore_index=True), manifests


def _point_table(frame: pd.DataFrame, cfg: ExperimentConfig, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, run in frame.groupby(["station", "model", "seed", *by]):
        for horizon in cfg.horizons:
            for scope in ("point", "trajectory"):
                sub = run[run.horizon == horizon] if scope == "point" else run[run.horizon <= horizon]
                row = dict(zip(["station", "model", "seed", *by], key))
                row.update(horizon=horizon, scope=scope, n_origins=sub.origin.nunique(),
                           **point_metrics(sub.y_true.to_numpy(), sub.y_pred.to_numpy()))
                rows.append(row)
    per_seed = pd.DataFrame(rows)
    group = ["station", "model", *by, "horizon", "scope"]
    summary = per_seed.groupby(group).agg(
        n_seeds=("seed", "size"), n_origins=("n_origins", "first"),
        **{f"{m}": (m, "mean") for m in ("mae", "rmse", "bias", "nse")},
        mae_seed_std=("mae", "std")).reset_index()
    for reference in ("persistence", "seasonal_naive"):
        if reference in set(summary.model):
            base = summary[summary.model == reference].set_index(["station", *by, "horizon", "scope"])["mae"]
            ref = summary.set_index(["station", *by, "horizon", "scope"]).index.map(base)
            summary[f"skill_vs_{reference}"] = 1 - summary["mae"].to_numpy() / np.asarray(ref, dtype=float)
    return summary


def _probabilistic_table(frame: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    columns = quantile_columns(cfg.quantiles)
    if not cfg.quantiles or not set(columns).issubset(frame.columns):
        return pd.DataFrame()
    rows = []
    for (station, model, seed), run in frame.dropna(subset=columns).groupby(["station", "model", "seed"]):
        for horizon in cfg.horizons:
            sub = run[run.horizon == horizon]
            rows.append({"station": station, "model": model, "seed": seed, "horizon": horizon,
                         **probabilistic_metrics(sub.y_true.to_numpy(), sub[columns].to_numpy(), cfg.quantiles)})
    per_seed = pd.DataFrame(rows)
    return per_seed.drop(columns="seed").groupby(["station", "model", "horizon"]).mean().reset_index()


def origin_losses(frame: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    point = frame[frame.horizon.isin(cfg.horizons)].copy()
    point["abs_error"] = np.abs(point.y_pred - point.y_true)
    columns = quantile_columns(cfg.quantiles)
    if cfg.quantiles and set(columns).issubset(point.columns):
        has_q = point[columns].notna().all(axis=1)
        point["crps"] = np.nan
        point.loc[has_q, "crps"] = crps_from_quantiles(point.loc[has_q, "y_true"].to_numpy(),
                                                       point.loc[has_q, columns].to_numpy(), cfg.quantiles)
    values = [c for c in ("abs_error", "crps") if c in point]
    return point.groupby(["station", "horizon", "window", "origin", "model"], as_index=False)[values].mean()


def _wide(losses, station, horizon, metric):
    sub = losses[(losses.station == station) & (losses.horizon == horizon)]
    return sub.pivot(index="origin", columns="model", values=metric).sort_index()


def _contrasts(models: list[str], settings: dict) -> list[tuple[str, str]]:
    pairs = [tuple(p) for p in settings["contrasts"] if p[0] in models and p[1] in models]
    return pairs or list(itertools.combinations(models, 2))


def dm_table(losses, cfg, models, settings) -> pd.DataFrame:
    rows = []
    metrics = [m for m in ("abs_error", "crps") if m in losses and losses[m].notna().any()]
    for metric in metrics:
        for station, horizon in itertools.product(cfg.stations, cfg.horizons):
            wide = _wide(losses, station, horizon, metric)
            # Sobreposição de alvos ou regra de Newey-West (4(n/100)^(2/9)), o que for maior:
            # erros hidrológicos são autocorrelacionados mesmo sem sobreposição.
            lag = max(overlap_lag(horizon, cfg.origin_step_days), int(4 * (len(wide) / 100) ** (2 / 9)))
            for a, b in _contrasts(models, settings):
                if wide[[a, b]].isna().any().any():
                    continue
                la, lb = wide[a].to_numpy(), wide[b].to_numpy()
                row = {"metric": metric, "station": station, "horizon": horizon, "model_a": a, "model_b": b,
                       **diebold_mariano(la, lb, lag), "relative_diff": 1 - la.mean() / lb.mean()}
                for block in settings["block_lengths"]:
                    lo, hi = block_bootstrap_ci(la - lb, block, settings["replicates"], settings["seed"],
                                                settings["alpha"])
                    row[f"ci_low_b{block}"], row[f"ci_high_b{block}"] = lo, hi
                lo, hi = ratio_bootstrap_ci(la, lb, settings["primary_block"], settings["replicates"],
                                            settings["seed"], settings["alpha"])
                row.update(rel_ci_low=lo, rel_ci_high=hi)
                rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = np.nan
        for metric, group in table.groupby("metric"):
            table.loc[group.index, "p_holm"] = holm(group.p_value.to_numpy())
        table["significant_holm"] = table.p_holm < settings["alpha"]
    return table


def mcs_table(losses, cfg, models, settings) -> pd.DataFrame:
    rows = []
    for metric in [m for m in ("abs_error", "crps") if m in losses and losses[m].notna().any()]:
        for station, horizon in itertools.product(cfg.stations, cfg.horizons):
            wide = _wide(losses, station, horizon, metric).dropna(axis=1)
            names = [m for m in models if m in wide]
            p = model_confidence_set(wide[names].to_numpy(), names, settings["primary_block"],
                                     settings["mcs_alpha"], min(settings["replicates"], 5000), settings["seed"])
            for name in names:
                rows.append({"metric": metric, "station": station, "horizon": horizon, "model": name,
                             "mcs_p": p[name], "in_mcs": p[name] >= settings["mcs_alpha"],
                             "mean_loss": float(wide[name].mean())})
    return pd.DataFrame(rows)


def friedman_summary(by_window: pd.DataFrame, models: list[str]) -> dict:
    point = by_window[(by_window.scope == "point") & by_window.model.isin(models)]
    wide = point.pivot_table(index=["station", "window", "horizon"], columns="model", values="mae").dropna()
    return friedman_nemenyi(wide[models].to_numpy(), models) if len(wide) else {}


def stratified_table(frame: pd.DataFrame, cfg: ExperimentConfig) -> tuple[pd.DataFrame, dict]:
    from .strata import classify, climatology_rules

    protocol = Protocol(cfg)
    point = frame[frame.horizon.isin(cfg.horizons)]
    parts, rules_out = [], {}
    for station, run in point.groupby("station"):
        series = protocol.series[station]
        rules = climatology_rules(series.dates, series.values, cfg.selection_end)
        rules_out[station] = {"q10_cm": rules["q10"], "q90_cm": rules["q90"],
                              "phase_days": {k: int((rules["phase"] == k).sum()) for k in
                                             ("seca", "enchente", "cheia", "vazante")}}
        parts.append(classify(run, rules))
    classified = pd.concat(parts)
    classified["abs_error"] = np.abs(classified.y_pred - classified.y_true)
    classified["sq_error"] = (classified.y_pred - classified.y_true) ** 2
    rows = []
    for kind in ("year", "phase", "extreme"):
        per_seed = classified.groupby(["station", "horizon", kind, "model", "seed"]).agg(
            mae=("abs_error", "mean"), mse=("sq_error", "mean"), n=("abs_error", "size")).reset_index()
        per_seed["rmse"] = np.sqrt(per_seed.mse)
        summary = per_seed.groupby(["station", "horizon", kind, "model"]).agg(
            mae=("mae", "mean"), rmse=("rmse", "mean"), n=("n", "first")).reset_index()
        rows.append(summary.rename(columns={kind: "group"}).assign(group_type=kind))
    table = pd.concat(rows, ignore_index=True)
    table["group"] = table["group"].astype(str)
    return table, rules_out


def evaluate_experiment(cfg: ExperimentConfig, models: list[str] | None = None) -> None:
    settings = {**DEFAULTS, **cfg.raw.get("evaluation", {})}
    frame, manifests = load_predictions(cfg, models)
    models = list(manifests)
    destination = cfg.results_dir / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    overall = _point_table(frame, cfg, [])
    by_window = _point_table(frame, cfg, ["window"])
    probabilistic = _probabilistic_table(frame, cfg)
    losses = origin_losses(frame, cfg)
    dm = dm_table(losses, cfg, models, settings)
    mcs = mcs_table(losses, cfg, models, settings)
    friedman = friedman_summary(by_window, models)
    strata, strata_rules = stratified_table(frame, cfg)
    write_csv(destination / "stratified_metrics.csv", strata)
    write_json(destination / "strata_rules.json", strata_rules)
    write_csv(destination / "point_metrics.csv", overall)
    write_csv(destination / "point_metrics_by_window.csv", by_window)
    if not probabilistic.empty:
        write_csv(destination / "probabilistic_metrics.csv", probabilistic)
    write_csv(destination / "origin_losses.csv", losses)
    write_csv(destination / "dm_tests.csv", dm)
    write_csv(destination / "mcs.csv", mcs)
    write_json(destination / "friedman.json", friedman)
    write_json(destination / "evaluation_manifest.json", {
        "config": cfg.path.name, "models": {m: manifests[m]["predictions_sha256"] for m in models},
        "protocol_id": next(iter(manifests.values()))["protocol_id"], "settings": settings})
    view = overall[overall.scope == "point"].pivot_table(index=["station", "horizon"], columns="model", values="mae")
    print(view.round(1).to_string())
    if not dm.empty:
        print(f"\nContrastes significativos (Holm, α={settings['alpha']}): "
              f"{int(dm.significant_holm.sum())}/{len(dm)}")
    print(f"Avaliação salva em {destination}")
