#!/usr/bin/env python3
"""Figuras de apoio à revisão, a partir de paper/evidence.json (somente leitura).

- 06: MAE por horizonte com o sazonal ingênuo destacado (item 6.1).
- 07: ganho relativo de cada fundacional sobre a LSTM, com IC e marca de Holm
      (itens 5.4 e 5.5).

Uso: python3 docs/revisao/figuras_resultados.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
FIG = Path(__file__).resolve().parent / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
EVIDENCE = json.loads((PROJECT / "paper" / "evidence.json").read_text())

ESTACOES = {"porto_velho": "Porto Velho", "humaita": "Humaitá", "manicore": "Manicoré"}
HORIZONTES = [7, 15, 30, 60, 90]
CORES = {"timesfm": "#1f77b4", "chronos": "#2ca02c", "moirai": "#9467bd", "lstm": "#d62728",
         "sarima": "#ff7f0e", "seasonal_naive": "#8c564b", "persistence": "#7f7f7f"}
ROTULOS = {"timesfm": "TimesFM 3.0", "chronos": "Chronos-2", "moirai": "Moirai 2.0", "lstm": "LSTM",
           "sarima": "SARIMA", "seasonal_naive": "Sazonal ingênuo", "persistence": "Persistência"}
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


def figura_mae_por_horizonte():
    """O sazonal ingênuo é uma referência plana que a persistência cruza antes de 30 dias."""
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for eixo, (chave, titulo) in zip(eixos, ESTACOES.items()):
        for modelo in ROTULOS:
            valores = [EVIDENCE["mae"][chave][str(h)][modelo] for h in HORIZONTES]
            destaque = modelo in ("seasonal_naive", "persistence")
            eixo.plot(HORIZONTES, valores, marker="o", ms=4, color=CORES[modelo],
                      lw=2.4 if destaque else 1.3, ls="--" if destaque else "-",
                      label=ROTULOS[modelo], zorder=3 if destaque else 2)
        # Onde a persistência cruza o sazonal ingênuo
        saz = np.array([EVIDENCE["mae"][chave][str(h)]["seasonal_naive"] for h in HORIZONTES])
        per = np.array([EVIDENCE["mae"][chave][str(h)]["persistence"] for h in HORIZONTES])
        cruza = [h for h, s, p in zip(HORIZONTES, saz, per) if p > s]
        if cruza:
            eixo.axvspan(min(cruza), 90, color="red", alpha=0.07)
            eixo.annotate(f"persistência pior que\no sazonal ingênuo\n(a partir de {min(cruza)} dias)",
                          xy=(min(cruza), max(per) * 0.55), fontsize=7.5, color="#aa0000")
        eixo.set(title=titulo, xlabel="horizonte (dias)", xticks=HORIZONTES)
    eixos[0].set_ylabel("MAE (cm)")
    eixos[0].legend(fontsize=7, ncol=2, loc="upper left")
    fig.suptitle("MAE por horizonte — a afirmação da Seção 5.1 sobre o sazonal ingênuo não se sustenta",
                 fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "06_mae_por_horizonte.png", bbox_inches="tight")
    plt.close(fig)


def figura_ganhos_vs_lstm():
    """Ganho relativo com IC bootstrap; cheio = confirmado por Holm + IC."""
    fundacionais = ["timesfm", "chronos", "moirai"]
    fig, eixos = plt.subplots(1, 3, figsize=(12.5, 4.4), sharex=True)
    for eixo, modelo in zip(eixos, fundacionais):
        rotulos, posicao = [], 0
        for chave, titulo in ESTACOES.items():
            for h in HORIZONTES:
                item = EVIDENCE["relative_vs_lstm"][modelo][chave][str(h)]
                baixo, alto = item["ci"]
                confirmado = item["superior"]
                eixo.plot([baixo, alto], [posicao, posicao], color=CORES[modelo], lw=2, alpha=0.85)
                eixo.plot(item["gain"], posicao, "o", ms=6, color=CORES[modelo],
                          markerfacecolor=CORES[modelo] if confirmado else "white", zorder=3)
                rotulos.append(f"{titulo[:3]} h{h}")
                posicao += 1
            posicao += 0.6
        eixo.axvline(0, color="k", lw=1)
        eixo.set_yticks(range(len(rotulos)) if posicao == len(rotulos) else
                        [i + 0.6 * (i // 5) for i in range(len(rotulos))])
        eixo.set_yticklabels(rotulos, fontsize=7)
        eixo.invert_yaxis()
        eixo.set(title=ROTULOS[modelo], xlabel="ganho relativo de MAE sobre a LSTM")
        eixo.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    eixos[0].plot([], [], "o", color="k", label="confirmado (Holm + IC)")
    eixos[0].plot([], [], "o", color="k", markerfacecolor="white", label="não confirmado")
    eixos[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Ganho sobre a LSTM: o IC exclui zero em quase tudo, mas Holm confirma pouco",
                 fontsize=10.5, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "07_ganhos_vs_lstm.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figura_mae_por_horizonte()
    figura_ganhos_vs_lstm()
    print(f"Figuras em {FIG}")
