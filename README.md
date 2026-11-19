# Previsão univariada de cota — Bacia do Rio Madeira

Comparação de modelos fundacionais de séries temporais (TimesFM 3.0, Chronos-2,
Moirai 2.0) com modelos ajustados localmente (LSTM, SARIMA) e referências
ingênuas, na previsão da cota diária de Porto Velho, Humaitá e Manicoré, com
horizontes de 7 a 90 dias. O projeto alimenta um artigo para o ENIAC (template SBC).

## Estrutura

```
configs/            protocolos executáveis (v1 = reprodução, v2 = backtest anual)
data/raw/           arquivos originais da ANA (Hidroweb)
data/processed/     séries diárias preparadas (com origem de cada valor)
docs/               protocolo v1 (histórico) e pré-registro do v2
src/madeira/
  data.py           leitura ANA e reconstrução de Humaitá
  config.py         carga/validação dos TOML
  protocol.py       divisões temporais, origens, janelas e máscaras
  runner.py         seleção na validação + teste com reajuste por janela
  models/           persistência, sazonal ingênuo, SARIMA, LSTM, TimesFM, Chronos, Moirai
  evaluation/       métricas pontuais/probabilísticas, DM-HLN, Holm, MCS, Friedman
  legacy.py         teste de regressão contra o v1 original
tests/              testes com dados sintéticos
notebooks/          exploração inicial (histórico)
article/            rascunho do artigo v1 (será substituído por paper/)
results/            saídas (não versionadas); results/legacy_v1 = v1 original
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
pytest
```

As execuções são retomáveis: cada estação concluída é reaproveitada se o
protocolo, a especificação do modelo e o código não mudarem. Defina
`MADEIRA_PROGRESS=0` para logs sem barras de progresso.

## Reprodutibilidade

- Cada execução grava `manifest.json` com hashes das entradas, da configuração e
  do código, o `protocol_id`, as versões dos pacotes e os checkpoints resolvidos.
- `madeira compare-legacy --model persistence sarima timesfm` confirma que o
  código novo reproduz exatamente as previsões do v1 (tag git `v1-final`).
