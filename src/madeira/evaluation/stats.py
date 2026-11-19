"""Testes estatísticos para comparação de previsões com dependência temporal.

Todas as funções recebem perdas por origem (uma linha por origem, em ordem
cronológica). Para modelos com várias sementes, as perdas devem ser médias
entre sementes por origem antes daqui: sementes não são datas independentes.

- ``diebold_mariano``: DM com variância de longo prazo HAC (Bartlett/Newey-West)
  e correção de pequenas amostras de Harvey, Leybourne e Newbold (1997).
- ``holm``: ajuste de Holm-Bonferroni para uma família de p-valores.
- ``block_bootstrap_ci``: IC percentil por bootstrap circular de blocos móveis.
- ``model_confidence_set``: MCS de Hansen, Lunde e Nason (2011), estatística T_max.
- ``friedman_nemenyi``: Friedman + diferença crítica de Nemenyi (Demšar, 2006).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def overlap_lag(horizon_days: int, step_days: int) -> int:
    """Número de origens vizinhas cujos alvos se sobrepõem: ceil(h/passo) - 1."""
    return max(math.ceil(horizon_days / step_days) - 1, 0)


def long_run_variance(d: np.ndarray, lag: int) -> float:
    d = np.asarray(d, dtype=float) - np.mean(d)
    n = len(d)
    variance = float(d @ d) / n
    for k in range(1, min(lag, n - 1) + 1):
        weight = 1.0 - k / (lag + 1.0)
        variance += 2.0 * weight * float(d[k:] @ d[:-k]) / n
    return variance


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int) -> dict:
    """H0: E[L_a - L_b] = 0. Estatística negativa favorece ``a``."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 10:
        raise ValueError("Amostra curta demais para o teste DM")
    lrv = long_run_variance(d, lag)
    mean = float(d.mean())
    if lrv <= 0:
        return {"mean_diff": mean, "dm_stat": np.nan, "p_value": np.nan, "lag": lag, "n": n}
    dm = mean / math.sqrt(lrv / n)
    h = lag + 1
    correction = math.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    statistic = dm * correction
    p_value = 2 * stats.t.sf(abs(statistic), df=n - 1)
    return {"mean_diff": mean, "dm_stat": statistic, "p_value": float(p_value), "lag": lag, "n": n}


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def bootstrap_indices(n: int, block: int, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    starts = rng.integers(0, n, size=(replicates, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(replicates, -1)[:, :n]


def block_bootstrap_ci(values: np.ndarray, block: int, replicates: int = 10000, seed: int = 2026,
                       alpha: float = 0.05, statistic=np.mean) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    draws = statistic(values[bootstrap_indices(len(values), block, replicates, seed)], axis=1)
    return tuple(np.quantile(draws, [alpha / 2, 1 - alpha / 2]))


def ratio_bootstrap_ci(numerator: np.ndarray, denominator: np.ndarray, block: int, replicates: int = 10000,
                       seed: int = 2026, alpha: float = 0.05) -> tuple[float, float]:
    """IC para 1 - mean(num)/mean(den) (skill), reamostrando origens pareadas."""
    idx = bootstrap_indices(len(numerator), block, replicates, seed)
    num, den = np.asarray(numerator)[idx].mean(axis=1), np.asarray(denominator)[idx].mean(axis=1)
    valid = den > 0
    return tuple(np.quantile(1 - num[valid] / den[valid], [alpha / 2, 1 - alpha / 2]))


def model_confidence_set(losses: np.ndarray, names: list[str], block: int, alpha: float = 0.10,
                         replicates: int = 5000, seed: int = 2026) -> dict[str, float]:
    """MCS (T_max). ``losses``: (n_origens, k). Retorna p-valor MCS por modelo;
    modelos com p >= alpha pertencem ao conjunto de confiança de nível 1 - alpha."""
    losses = np.asarray(losses, dtype=float)
    n, _ = losses.shape
    idx = bootstrap_indices(n, block, replicates, seed)
    boot_means = losses[idx].mean(axis=1)               # (B, k)
    sample_means = losses.mean(axis=0)                  # (k,)
    alive = list(range(losses.shape[1]))
    p_values, running = {}, 0.0
    while len(alive) > 1:
        sub, boot = sample_means[alive], boot_means[:, alive]
        d_i = sub - sub.mean()                          # desempenho relativo à média do conjunto
        d_boot = boot - boot.mean(axis=1, keepdims=True)
        se = np.sqrt(np.mean((d_boot - d_i) ** 2, axis=0))
        se = np.where(se > 0, se, np.inf)
        t = d_i / se
        t_boot = np.max((d_boot - d_i) / se, axis=1)
        p = float(np.mean(t_boot >= t.max()))
        running = max(running, p)
        worst = alive[int(np.argmax(t))]
        if p >= alpha:
            break
        p_values[names[worst]] = running
        alive.remove(worst)
    for i in alive:
        p_values[names[i]] = 1.0 if len(alive) == 1 else max(running, p_values.get(names[i], 0.0))
    return p_values


def friedman_nemenyi(scores: np.ndarray, names: list[str]) -> dict:
    """``scores``: (n_blocos, k), menor é melhor. Ranks médios, Friedman e CD (α=0,05)."""
    scores = np.asarray(scores, dtype=float)
    n, k = scores.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, scores)
    statistic, p_value = stats.friedmanchisquare(*scores.T) if k >= 3 else (np.nan, np.nan)
    cd = NEMENYI_Q05.get(k, np.nan) * math.sqrt(k * (k + 1) / (6.0 * n))
    return {"mean_rank": dict(zip(names, ranks.mean(axis=0).tolist())), "friedman_stat": float(statistic),
            "friedman_p": float(p_value), "nemenyi_cd": float(cd), "n_blocks": n, "k": k}
