"""Teste de regressão: previsões do código novo (configs/v1.toml) vs. v1 original."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .io import PROJECT_DIR

KEYS = ["station", "seed", "origin", "horizon"]


def compare_with_legacy(cfg: ExperimentConfig, models: list[str], legacy_dir: str) -> None:
    legacy_root = PROJECT_DIR / legacy_dir
    failures = []
    for model in models:
        old = pd.read_csv(legacy_root / model / "test_predictions.csv", parse_dates=["origin"])
        new = pd.read_csv(cfg.results_dir / model / "test_predictions.csv.gz", parse_dates=["origin"])
        new = new[new.station.isin(old.station.unique())]
        merged = old.merge(new, on=KEYS, suffixes=("_old", "_new"), how="outer", indicator=True)
        missing = int((merged["_merge"] != "both").sum())
        both = merged[merged["_merge"] == "both"]
        y_true = float(np.max(np.abs(both.y_true_old - both.y_true_new))) if len(both) else np.nan
        diff = np.abs(both.y_pred_old - both.y_pred_new)
        mae_old = both.groupby(["station", "horizon"]).apply(
            lambda g: np.abs(g.y_pred_old - g.y_true_old).mean(), include_groups=False)
        mae_new = both.groupby(["station", "horizon"]).apply(
            lambda g: np.abs(g.y_pred_new - g.y_true_new).mean(), include_groups=False)
        print(f"{model}: linhas={len(both)} sem par={missing} | máx |Δy_true|={y_true:.3g} | "
              f"máx |Δy_pred|={diff.max():.3g} | média |Δy_pred|={diff.mean():.3g} | "
              f"máx |ΔMAE| por estação/horizonte={np.max(np.abs(mae_old - mae_new)):.3g} cm")
        if missing or y_true > 1e-9 or diff.max() > 1e-3:
            failures.append(model)
    if failures:
        print(f"Diferenças acima da tolerância (1e-3 cm): {', '.join(failures)}")
    else:
        print("Reprodução exata (tolerância 1e-3 cm).")
