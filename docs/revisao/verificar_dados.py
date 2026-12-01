#!/usr/bin/env python3
"""Verificações de dados e protocolo para a revisão do artigo (somente leitura).

Responde aos itens 1.1-1.9 e 2.1-2.2 do checklist a partir dos arquivos brutos
da ANA versionados em data/raw/ e da configuração em configs/v2.toml, e gera as
figuras de apoio em docs/revisao/figuras/.

Uso:  python3 docs/revisao/verificar_dados.py
Saídas: docs/revisao/achados_dados.json e docs/revisao/figuras/*.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from madeira.config import load_config
from madeira.data import find_stage_file, load_ana_stage

OUT = Path(__file__).resolve().parent
FIG = OUT / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

HUMAITA, DONOR = "15630000", "15629000"
COR = {"humaita": "#1f77b4", "manicore": "#2ca02c", "porto_velho": "#d62728", "doadora": "#ff7f0e"}
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


def cm_para_m(valores):
    return np.asarray(valores, dtype=float) / 100.0


# --------------------------------------------------------------------- 1.1/1.2
def cobertura_por_nivel(cfg):
    """Cobertura anual por nível de consistência em cada estação (itens 1.1 e 1.2)."""
    achados = {}
    for station, code in cfg.stations.items():
        caminho = find_stage_file(code)
        n2 = load_ana_stage(caminho, consistency="2")
        n1 = load_ana_stage(caminho, consistency="1")
        achados[station] = {
            "codigo": code,
            "nivel2_inicio": str(n2.index.min().date()), "nivel2_fim": str(n2.index.max().date()),
            "nivel1_inicio": str(n1.index.min().date()) if len(n1) else None,
            "nivel1_fim": str(n1.index.max().date()) if len(n1) else None,
            "nivel1_dias_pos_2023": int((n1.index > pd.Timestamp("2023-12-31")).sum()),
            "nivel2_dias_pos_2023": int((n2.index > pd.Timestamp("2023-12-31")).sum()),
            "nivel2_dias_2022": int(((n2.index >= "2022-01-01") & (n2.index <= "2022-12-31")).sum()),
            "nivel2_dias_2023": int(((n2.index >= "2023-01-01") & (n2.index <= "2023-12-31")).sum()),
            "nivel1_sobrepoe_nivel2": int(len(n1.index.intersection(n2.index))),
        }
    return achados


def figura_cobertura(cfg, achados):
    """Disponibilidade anual de nível 2 e de nível 1 por estação."""
    anos = range(1991, 2027)
    fig, eixos = plt.subplots(len(cfg.stations), 1, figsize=(10, 5.5), sharex=True)
    for eixo, (station, code) in zip(eixos, cfg.stations.items()):
        caminho = find_stage_file(code)
        n2, n1 = load_ana_stage(caminho, "2"), load_ana_stage(caminho, "1")
        dias = lambda s, a: ((s.index.year == a).sum())
        c2 = [dias(n2, a) for a in anos]
        c1 = [dias(n1, a) for a in anos]
        eixo.bar(list(anos), c2, color=COR[station], label="nível 2 (consistido)")
        eixo.bar(list(anos), c1, bottom=c2, color="#bbbbbb", label="nível 1 (bruto)")
        eixo.axvline(2023.5, color="k", ls="--", lw=1)
        eixo.set_ylabel(f"{station}\ndias/ano")
        eixo.set_ylim(0, 420)
    eixos[0].legend(loc="upper left", ncol=2, fontsize=8)
    eixos[0].set_title("Disponibilidade por nível de consistência — tracejado = fim do período do estudo (2023)")
    eixos[-1].set_xlabel("ano")
    fig.tight_layout()
    fig.savefig(FIG / "01_cobertura_consistencia.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------- 1.4
def equivalencia_doadora(cfg):
    """Sobreposição Humaitá x Santo Antônio: o que justifica (ou não) a cópia bruta."""
    calendario = pd.date_range(cfg.data_start, cfg.data_end, freq="D")
    alvo = load_ana_stage(find_stage_file(HUMAITA)).reindex(calendario)
    doadora = load_ana_stage(find_stage_file(DONOR)).reindex(calendario)
    juntos = pd.concat([alvo, doadora], axis=1, keys=["humaita", "doadora"]).dropna()
    diferenca = juntos["humaita"] - juntos["doadora"]

    # Correlação cruzada das variações: pico em 0 indica medidores co-locados.
    defasagens = range(-7, 8)
    cruzada = {int(k): float(alvo.diff().corr(doadora.diff().shift(k))) for k in defasagens}

    # Janela usada de fato para preencher: abril/maio de 2014.
    janela_2014 = slice("2014-01-01", "2014-12-31")
    dif_2014 = (alvo[janela_2014] - doadora[janela_2014]).dropna()

    # Diferença só com dados anteriores à lacuna (o que um ajuste honesto usaria).
    antes = diferenca[diferenca.index < "2014-04-15"]
    return {
        "dias_sobrepostos": int(len(juntos)),
        "inicio_sobreposicao": str(juntos.index.min().date()),
        "fim_sobreposicao": str(juntos.index.max().date()),
        "pearson_nivel": float(juntos["humaita"].corr(juntos["doadora"])),
        "pearson_variacao": float(alvo.diff().corr(doadora.diff())),
        "dif_media_cm": float(diferenca.mean()), "dif_desvio_cm": float(diferenca.std()),
        "dif_mediana_cm": float(diferenca.median()),
        "dif_p05_cm": float(diferenca.quantile(0.05)), "dif_p95_cm": float(diferenca.quantile(0.95)),
        "dif_abs_media_cm": float(diferenca.abs().mean()),
        "dif_media_antes_da_lacuna_cm": float(antes.mean()) if len(antes) else None,
        "dias_antes_da_lacuna": int(len(antes)),
        "dif_media_2014_cm": float(dif_2014.mean()) if len(dif_2014) else None,
        "dias_sobrepostos_2014": int(len(dif_2014)),
        "correlacao_cruzada_variacao": cruzada,
        "melhor_defasagem": int(max(cruzada, key=cruzada.get)),
    }, juntos, diferenca, alvo, doadora


def figura_equivalencia(juntos, diferenca, achados):
    """Quatro painéis: sobreposição, dispersão, diferença no tempo, histograma."""
    fig = plt.figure(figsize=(11, 7))
    grade = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)

    # (a) um ano de sobreposição, para enxergar as duas curvas separadas
    eixo = fig.add_subplot(grade[0, 0])
    recorte = juntos.loc["2014-01-01":"2014-12-31"]
    eixo.plot(recorte.index, cm_para_m(recorte["humaita"]), color=COR["humaita"], lw=1.6, label="Humaitá (15630000)")
    eixo.plot(recorte.index, cm_para_m(recorte["doadora"]), color=COR["doadora"], lw=1.1, ls="--",
              label="Santo Antônio (15629000)")
    eixo.axvspan(pd.Timestamp("2014-04-15"), pd.Timestamp("2014-04-30"), color="red", alpha=0.18)
    eixo.axvspan(pd.Timestamp("2014-05-12"), pd.Timestamp("2014-05-16"), color="red", alpha=0.18)
    eixo.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    eixo.set(title="(a) 2014: as duas séries e as lacunas preenchidas (faixas)", ylabel="cota (m)")
    eixo.legend(fontsize=8)

    # (b) dispersão com a identidade
    eixo = fig.add_subplot(grade[0, 1])
    eixo.scatter(cm_para_m(juntos["doadora"]), cm_para_m(juntos["humaita"]), s=2, alpha=0.25,
                 color=COR["humaita"], rasterized=True)
    limite = [cm_para_m(juntos.min().min()), cm_para_m(juntos.max().max())]
    eixo.plot(limite, limite, "r--", lw=1, label="identidade (y = x)")
    eixo.set(title=f"(b) dispersão diária (r = {achados['pearson_nivel']:.5f}, n = {achados['dias_sobrepostos']})",
             xlabel="Santo Antônio (m)", ylabel="Humaitá (m)")
    eixo.legend(fontsize=8)

    # (c) diferença ao longo do tempo: procura deriva ou degrau
    eixo = fig.add_subplot(grade[1, 0])
    eixo.plot(diferenca.index, diferenca.values, lw=0.6, color="#555555")
    eixo.axhline(0, color="k", lw=0.8)
    eixo.axhline(achados["dif_media_cm"], color="red", ls="--", lw=1.2,
                 label=f"média = {achados['dif_media_cm']:.1f} cm")
    eixo.fill_between(diferenca.index, achados["dif_p05_cm"], achados["dif_p95_cm"],
                      color="red", alpha=0.10, label="P5–P95")
    eixo.set(title="(c) Humaitá − Santo Antônio ao longo do tempo", ylabel="diferença (cm)")
    eixo.legend(fontsize=8)

    # (d) histograma da diferença
    eixo = fig.add_subplot(grade[1, 1])
    eixo.hist(diferenca.values, bins=60, color=COR["doadora"], alpha=0.85)
    eixo.axvline(0, color="k", lw=1)
    eixo.axvline(achados["dif_media_cm"], color="red", ls="--", lw=1.2)
    eixo.set(title=f"(d) distribuição da diferença (desvio = {achados['dif_desvio_cm']:.1f} cm)",
             xlabel="diferença (cm)", ylabel="dias")
    fig.suptitle("Equivalência entre a estação alvo e a doadora — base para a transferência sem ajuste de referência",
                 fontsize=11, y=0.98)
    fig.savefig(FIG / "02_equivalencia_doadora.png", bbox_inches="tight")
    plt.close(fig)


def figura_correlacao_cruzada(achados):
    """A doadora antecipa Humaitá? Pico simétrico em zero = mesmo sinal."""
    cruzada = achados["correlacao_cruzada_variacao"]
    chaves = sorted(int(k) for k in cruzada)
    fig, eixo = plt.subplots(figsize=(6, 3.2))
    eixo.bar(chaves, [cruzada[k] for k in chaves], color=COR["doadora"], alpha=0.85)
    eixo.axvline(0, color="k", lw=0.8)
    eixo.set(title="Correlação cruzada das variações diárias (Humaitá × Santo Antônio)",
             xlabel="defasagem aplicada à doadora (dias)", ylabel="r")
    fig.tight_layout()
    fig.savefig(FIG / "03_correlacao_cruzada.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- 1.6/1.7
def alcance_do_contexto(cfg, contexto_max=2920):
    """Até qual origem de teste a janela de entrada ainda contém abril de 2014."""
    origens = pd.date_range(cfg.test_fit_ends[0], pd.Timestamp(cfg.test_end) - pd.Timedelta(days=cfg.max_horizon),
                            freq=f"{cfg.origin_step_days}D")
    limite_lacuna = pd.Timestamp("2014-05-16")
    inicio_janela = origens - pd.Timedelta(days=contexto_max - 1)
    contem = inicio_janela <= limite_lacuna
    ultima = origens[contem].max() if contem.any() else None
    return {"contexto_max": contexto_max, "n_origens_teste": int(len(origens)),
            "primeira_origem": str(origens.min().date()), "ultima_origem": str(origens.max().date()),
            "origens_com_2014_no_contexto": int(contem.sum()),
            "ultima_origem_com_2014": str(ultima.date()) if ultima is not None else None,
            "fracao_origens_afetadas": round(float(contem.mean()), 3)}


def saltos_de_referencia(cfg, limite_cm=150):
    """Variações diárias extremas, que poderiam indicar mudança de régua (item 1.7)."""
    achados = {}
    for station, code in cfg.stations.items():
        serie = load_ana_stage(find_stage_file(code)).reindex(
            pd.date_range(cfg.data_start, cfg.data_end, freq="D"))
        variacao = serie.diff()
        grandes = variacao[variacao.abs() > limite_cm].dropna()
        achados[station] = {
            "limite_cm": limite_cm, "n_variacoes_acima": int(len(grandes)),
            "maior_variacao_cm": float(variacao.abs().max()),
            "data_maior_variacao": str(variacao.abs().idxmax().date()),
            "exemplos": [{"data": str(d.date()), "delta_cm": round(float(v), 1)}
                         for d, v in grandes.head(5).items()],
            "amplitude_anual_mediana_m": float(
                (serie.groupby(serie.index.year).max() - serie.groupby(serie.index.year).min()).median() / 100),
            "minimo_m": float(serie.min() / 100), "maximo_m": float(serie.max() / 100),
            "media_m": float(serie.mean() / 100),
        }
    return achados


def figura_amplitude(cfg, achados_saltos):
    """Escala dos erros: amplitude anual por estação (item 1.9)."""
    fig, eixos = plt.subplots(1, 2, figsize=(11, 3.8))
    calendario = pd.date_range(cfg.data_start, cfg.data_end, freq="D")
    amplitudes = {}
    for station, code in cfg.stations.items():
        serie = load_ana_stage(find_stage_file(code)).reindex(calendario)
        por_ano = serie.groupby(serie.index.year)
        amplitudes[station] = ((por_ano.max() - por_ano.min()) / 100).dropna()
        eixos[0].plot(amplitudes[station].index, amplitudes[station].values, marker="o", ms=3,
                      color=COR[station], label=station)
    eixos[0].set(title="Amplitude anual da cota", xlabel="ano", ylabel="máx − mín (m)")
    eixos[0].legend(fontsize=8)
    eixos[1].boxplot([amplitudes[s].values for s in cfg.stations], tick_labels=list(cfg.stations))
    for i, s in enumerate(cfg.stations, start=1):
        eixos[1].annotate(f"mediana {amplitudes[s].median():.1f} m", (i, amplitudes[s].median()),
                          textcoords="offset points", xytext=(8, 0), fontsize=8)
    eixos[1].set(title="Distribuição da amplitude anual (1991–2023)", ylabel="m")
    fig.tight_layout()
    fig.savefig(FIG / "04_amplitude_anual.png", bbox_inches="tight")
    plt.close(fig)
    return {s: {"mediana_m": round(float(v.median()), 2), "min_m": round(float(v.min()), 2),
                "max_m": round(float(v.max()), 2)} for s, v in amplitudes.items()}


# ------------------------------------------------------------------------- 1.8
def deriva_bissexto(cfg):
    """Erro de calendário de uma defasagem fixa de 365 linhas (item 1.8)."""
    origens = pd.date_range(cfg.test_fit_ends[0], pd.Timestamp(cfg.test_end) - pd.Timedelta(days=cfg.max_horizon),
                            freq=f"{cfg.origin_step_days}D")
    # Para cada origem e horizonte, a defasagem de 365 dias aponta para esta data:
    linhas = []
    for h in cfg.horizons:
        alvo = origens + pd.Timedelta(days=h)
        apontado = alvo - pd.Timedelta(days=365)
        # Mesma data do calendário no ano anterior (quando existe):
        desejado = pd.to_datetime(
            {"year": alvo.year - 1, "month": alvo.month,
             "day": np.where((alvo.month == 2) & (alvo.day == 29), 28, alvo.day)})
        erro = (pd.DatetimeIndex(apontado) - pd.DatetimeIndex(desejado)).days.to_numpy()
        linhas.append({"horizonte": int(h), "erro_medio_dias": float(np.mean(erro)),
                       "erro_min_dias": int(np.min(erro)), "erro_max_dias": int(np.max(erro)),
                       "fracao_desalinhada": round(float(np.mean(erro != 0)), 3)})
    return linhas


def figura_lacuna_2014(cfg):
    """Zoom nas duas lacunas: o que veio da doadora e o que veio de interpolação."""
    processado = pd.read_csv(cfg.processed_dir / "humaita.csv", parse_dates=["date"]).set_index("date")
    recorte = processado.loc["2014-03-20":"2014-06-15"]
    doadora = load_ana_stage(find_stage_file(DONOR)).reindex(recorte.index)
    fig, eixo = plt.subplots(figsize=(10, 4))
    cores = {"observed": "#1f77b4", "donor": "#ff7f0e", "interpolated": "#d62728"}
    eixo.plot(recorte.index, cm_para_m(recorte["river_stage"]), color="#333333", lw=1, zorder=1,
              label="série final de Humaitá")
    for origem, cor in cores.items():
        marca = recorte[recorte["source"] == origem]
        if len(marca):
            eixo.scatter(marca.index, cm_para_m(marca["river_stage"]), s=26, color=cor, zorder=3,
                         label=f"{origem} (n={len(marca)})")
    eixo.plot(doadora.index, cm_para_m(doadora), color=COR["doadora"], lw=1, ls=":", zorder=2,
              label="Santo Antônio (doadora)")
    eixo.set(title="Preenchimento das lacunas de 2014 em Humaitá", ylabel="cota (m)")
    eixo.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "05_lacunas_2014.png", bbox_inches="tight")
    plt.close(fig)
    return {str(k): int(v) for k, v in processado["source"].value_counts().items()}


def main():
    cfg = load_config(PROJECT / "configs" / "v2.toml")
    achados = {}

    achados["1.1_1.2_cobertura_consistencia"] = cobertura_por_nivel(cfg)
    figura_cobertura(cfg, achados["1.1_1.2_cobertura_consistencia"])

    equiv, juntos, diferenca, _, _ = equivalencia_doadora(cfg)
    achados["1.4_equivalencia_doadora"] = equiv
    figura_equivalencia(juntos, diferenca, equiv)
    figura_correlacao_cruzada(equiv)

    achados["1.3_fontes_da_serie_final"] = figura_lacuna_2014(cfg)
    achados["1.6_alcance_do_contexto"] = alcance_do_contexto(cfg)
    achados["1.7_saltos_de_referencia"] = saltos_de_referencia(cfg)
    achados["1.9_amplitude_anual"] = figura_amplitude(cfg, achados["1.7_saltos_de_referencia"])
    achados["1.8_deriva_bissexto"] = deriva_bissexto(cfg)

    origens_teste = pd.date_range(cfg.test_fit_ends[0],
                                  pd.Timestamp(cfg.test_end) - pd.Timedelta(days=cfg.max_horizon),
                                  freq=f"{cfg.origin_step_days}D")
    origens_sel = pd.date_range(cfg.selection_fit_end,
                                pd.Timestamp(cfg.selection_end) - pd.Timedelta(days=cfg.max_horizon),
                                freq=f"{cfg.origin_step_days}D")
    fit_ends = pd.DatetimeIndex(cfg.test_fit_ends)
    janela = fit_ends.searchsorted(origens_teste, side="right") - 1
    achados["2.1_2.2_origens"] = {
        "n_origens_teste": int(len(origens_teste)),
        "primeira_origem_teste": str(origens_teste.min().date()),
        "ultima_origem_teste": str(origens_teste.max().date()),
        "n_origens_selecao": int(len(origens_sel)),
        "primeira_origem_selecao": str(origens_sel.min().date()),
        "ultima_origem_selecao": str(origens_sel.max().date()),
        "primeiro_alvo_selecao": str((origens_sel.min() + pd.Timedelta(days=1)).date()),
        "ultimo_alvo_selecao": str((origens_sel.max() + pd.Timedelta(days=cfg.max_horizon)).date()),
        "janela_da_primeira_origem": {"indice": int(janela[0]),
                                      "fit_end": str(fit_ends[janela[0]].date())},
        "origens_por_janela": {str(fit_ends[i].date()): int((janela == i).sum())
                               for i in range(len(fit_ends))},
    }

    (OUT / "achados_dados.json").write_text(json.dumps(achados, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(achados, indent=2, ensure_ascii=False))
    print(f"\nFiguras em {FIG}")


if __name__ == "__main__":
    main()
