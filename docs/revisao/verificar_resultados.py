#!/usr/bin/env python3
"""Confere as alegações do artigo contra paper/evidence.json (somente leitura).

Responde aos itens 4.3, 5.4, 5.5, 5.6, 5.9, 5.10, 6.1 e 6.2 do checklist.
Itens que exigem os CSVs de results/ (largura dos intervalos, estratos, caso de
2023, MAE por ano) são listados como pendentes.

Uso:  python3 docs/revisao/verificar_resultados.py
Saída: docs/revisao/achados_resultados.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EVIDENCE = json.loads((PROJECT / "paper" / "evidence.json").read_text())

ESTACOES = ("porto_velho", "humaita", "manicore")
HORIZONTES = ("7", "15", "30", "60", "90")
FUNDACIONAIS = ("timesfm", "chronos", "moirai")
TABELA3_HORIZONTES = ("7", "30", "90")       # horizontes efetivamente impressos na Tabela 3


def media(valores):
    return float(np.mean(valores))


# ------------------------------------------------------------------------- 6.1
def pior_que_sazonal_ingenuo():
    """Quais modelos têm MAE maior que o do sazonal ingênuo, por horizonte."""
    resultado = {}
    for h in HORIZONTES:
        piores = {}
        for estacao in ESTACOES:
            ref = EVIDENCE["mae"][estacao][h]["seasonal_naive"]
            piores[estacao] = sorted(m for m, v in EVIDENCE["mae"][estacao][h].items()
                                     if m != "seasonal_naive" and v > ref)
        resultado[h] = piores
    return resultado


# ------------------------------------------------------------------------- 4.3
def cobertura_media():
    """Cobertura média do intervalo de 80%: nas 15 combinações e só nas 9 da Tabela 3."""
    linhas = {}
    modelos = sorted(EVIDENCE["coverage80"]["humaita"]["30"])
    for modelo in modelos:
        todas = [EVIDENCE["coverage80"][e][h][modelo] for e in ESTACOES for h in HORIZONTES]
        tabela = [EVIDENCE["coverage80"][e][h][modelo] for e in ESTACOES for h in TABELA3_HORIZONTES]
        linhas[modelo] = {"media_15_combinacoes": round(media(todas), 3),
                          "media_9_celulas_tabela3": round(media(tabela), 3),
                          "min": round(min(todas), 3), "max": round(max(todas), 3)}
    return linhas


# --------------------------------------------------------------------- 5.4/5.5
def contrastes_contra_lstm():
    """Ganho relativo, IC e p de Holm de cada fundacional contra a LSTM."""
    detalhe, resumo = [], {}
    for modelo in FUNDACIONAIS:
        bloco = EVIDENCE["relative_vs_lstm"][modelo]
        superiores, ic_com_zero, acima_de_7 = 0, [], 0
        for estacao in ESTACOES:
            for h in HORIZONTES:
                item = bloco[estacao][h]
                ci_baixo, ci_alto = item["ci"]
                inclui_zero = bool(ci_baixo <= 0 <= ci_alto)
                detalhe.append({"modelo": modelo, "estacao": estacao, "horizonte": int(h),
                                "ganho": item["gain"], "ci": item["ci"], "p_holm": item["p_holm"],
                                "superior": item["superior"], "ic_inclui_zero": inclui_zero})
                superiores += int(item["superior"])
                if h != "7":
                    acima_de_7 += 1
                    if inclui_zero:
                        ic_com_zero.append(f"{estacao} h{h}")
        resumo[modelo] = {"n_superior_de_15": superiores,
                          "n_combinacoes_acima_de_7_dias": acima_de_7,
                          "ic_inclui_zero_acima_de_7_dias": ic_com_zero,
                          "menor_p_holm": round(min(d["p_holm"] for d in detalhe
                                                    if d["modelo"] == modelo), 4),
                          "maior_p_holm": round(max(d["p_holm"] for d in detalhe
                                                    if d["modelo"] == modelo), 4)}
    return resumo, detalhe


def lstm_em_horizontes_longos(detalhe):
    """Item 5.4: onde o IC exclui zero mas Holm não confirma."""
    discordantes = [d for d in detalhe
                    if not d["ic_inclui_zero"] and not d["superior"]]
    return {"n_ic_exclui_zero_mas_holm_nao_confirma": len(discordantes),
            "casos": [{k: d[k] for k in ("modelo", "estacao", "horizonte", "ganho", "ci", "p_holm")}
                      for d in sorted(discordantes, key=lambda d: d["p_holm"])[:12]]}


# ------------------------------------------------------------------------- 5.6
def contagens_de_superioridade():
    """Item 5.6: contagens 'A superior a B' e vitórias de MAE, lado a lado."""
    contagens = EVIDENCE["superior_counts"]
    pares = [("timesfm", "sarima"), ("chronos", "sarima"), ("timesfm", "chronos"),
             ("timesfm", "lstm"), ("chronos", "lstm"), ("timesfm", "moirai")]
    saida = {}
    for a, b in pares:
        vitorias_mae = sum(EVIDENCE["mae"][e][h][a] < EVIDENCE["mae"][e][h][b]
                           for e in ESTACOES for h in HORIZONTES)
        faltantes = [f"{e} h{h}" for e in ESTACOES for h in HORIZONTES
                     if not EVIDENCE["mae"][e][h][a] < EVIDENCE["mae"][e][h][b]]
        saida[f"{a}_vs_{b}"] = {
            "superior_dm_holm_ic": contagens.get(f"abs_error:{a}>{b}"),
            "inverso": contagens.get(f"abs_error:{b}>{a}"),
            "vitorias_de_mae_de_15": vitorias_mae,
            "combinacoes_sem_vitoria_de_mae": faltantes}
    return saida


# ------------------------------------------------------------------------- 5.9
def conferir_friedman():
    f = EVIDENCE["friedman"]
    ranks = f["mean_rank"]
    return {"ranks": {k: round(v, 3) for k, v in ranks.items()},
            "soma_dos_ranks": round(sum(ranks.values()), 3),
            "soma_esperada_k7": 7 * 8 / 2,
            "friedman_stat": round(f["friedman_stat"], 2), "friedman_p": f["friedman_p"],
            "cd_nemenyi": round(f["nemenyi_cd"], 3), "n_blocos": f["n_blocks"], "k": f["k"],
            "cd_com_24_blocos": round(f["nemenyi_cd"] * np.sqrt(f["n_blocks"] / 24), 3),
            "cd_com_8_blocos": round(f["nemenyi_cd"] * np.sqrt(f["n_blocks"] / 8), 3),
            "diferenca_timesfm_chronos": round(ranks["chronos"] - ranks["timesfm"], 3)}


def main():
    resumo_lstm, detalhe = contrastes_contra_lstm()
    achados = {
        "6.1_modelos_piores_que_o_sazonal_ingenuo": pior_que_sazonal_ingenuo(),
        "6.2_tabela3": {"horizontes_impressos": list(TABELA3_HORIZONTES),
                        "horizontes_do_protocolo": list(HORIZONTES),
                        "sazonal_ingenuo_na_tabela": False},
        "4.3_cobertura_media": cobertura_media(),
        "5.4_5.5_contra_lstm": resumo_lstm,
        "5.4_discordancia_ic_vs_holm": lstm_em_horizontes_longos(detalhe),
        "5.6_contagens": contagens_de_superioridade(),
        "5.9_friedman": conferir_friedman(),
        "5.10_mcs": EVIDENCE["mcs_counts"],
        "5.3_familia": {"n_contrastes_total": EVIDENCE["n_contrasts"],
                        "significativos_holm": EVIDENCE["significant_holm"],
                        "por_metrica": EVIDENCE["n_contrasts"] // 2},
        "pendentes_exigem_results": [
            "4.4 largura dos intervalos (width80) — está em evaluation/probabilistic_metrics.csv",
            "4.5 cobertura por nível (cov_q*) — mesma tabela, já calculada pelo pipeline",
            "6.3 n por estrato e regras P10/P90 — evaluation/stratified_metrics.csv e strata_rules.json",
            "6.4 limites do intervalo no caso de 2023 — test_predictions.csv.gz do Manicoré",
            "6.7 MAE por ano — evaluation/point_metrics_by_window.csv",
            "7.1 custo por modelo — <modelo>/timings.csv",
        ],
    }
    (OUT / "achados_resultados.json").write_text(json.dumps(achados, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(achados, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
