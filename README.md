# Previsão univariada de cota — Bacia do Rio Madeira

Comparação de modelos fundacionais de séries temporais (TimesFM 3.0, Chronos-2,
Moirai 2.0) com modelos ajustados localmente (LSTM, SARIMA) e referências
ingênuas, na previsão da cota diária de Porto Velho, Humaitá e Manicoré, com
horizontes de 7 a 90 dias. O projeto alimenta um artigo para o ENIAC (template SBC).

## Estrutura

```
configs/            protocolo executável (v2.toml: backtest anual)
data/raw/           arquivos originais da ANA (Hidroweb)
data/processed/     séries diárias preparadas (com origem de cada valor)
docs/               pré-registro do protocolo
src/madeira/
  data.py           leitura ANA e reconstrução de Humaitá
  config.py         carga/validação dos TOML
  protocol.py       divisões temporais, origens, janelas e máscaras
  runner.py         seleção na validação + teste com reajuste por janela
  models/           persistência, sazonal ingênuo, SARIMA, LSTM, TimesFM, Chronos, Moirai
  evaluation/       métricas pontuais/probabilísticas, DM-HLN, Holm, MCS, Friedman
  reporting/        figuras (PDF) e tabelas (LaTeX) do artigo
tests/              testes com dados sintéticos
notebooks/          exploração inicial (histórico)
paper/              artigo ENIAC (template SBC oficial 2024); figures/ e tables/ são gerados
results/            saídas (não versionadas)
```

## Ambientes

O Moirai (`uni2ts`) exige `torch<2.5` e `numpy~=1.26`, por isso usa um ambiente
separado. Todos os modelos gravam previsões no mesmo formato, então a avaliação
roda no ambiente principal.

```bash
brew install uv
uv venv .venv --python 3.14
uv pip install --python .venv -e ".[lstm,timesfm,chronos,report,dev]"
uv venv .venv-moirai --python 3.11
uv pip install --python .venv-moirai -e ".[moirai]"
```

## Uso

```bash
source .venv/bin/activate
madeira prepare-data --config configs/v2.toml
madeira run --config configs/v2.toml --model persistence seasonal_naive sarima timesfm chronos lstm
.venv-moirai/bin/madeira run --config configs/v2.toml --model moirai
madeira evaluate --config configs/v2.toml
madeira report --config configs/v2.toml      # gera paper/figures, paper/tables, paper/evidence.json
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
pytest
```

As execuções são retomáveis: cada estação concluída é reaproveitada se o
protocolo, a especificação do modelo e o código não mudarem. Defina
`MADEIRA_PROGRESS=0` para logs sem barras de progresso.

## Reprodutibilidade

- Cada execução grava `manifest.json` com hashes das entradas, da configuração e
  do código, o `protocol_id`, as versões dos pacotes e os checkpoints resolvidos.
