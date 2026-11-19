# Protocolo v2 — pré-registro

**Status:** aprovado em 2026-11-19, antes de qualquer execução de teste do v2.
O commit que contém esta linha é o registro; `configs/v2.toml` não deve ser
alterado depois dele. O holdout prospectivo da seção 8 não faz parte da análise
principal e fica pendente de decisão.
Configuração executável: [`configs/v2.toml`](../configs/v2.toml).

## 1. Pergunta e hipóteses

**Pergunta.** Modelos fundacionais de séries temporais pré-treinados, usados sem
ajuste local de pesos (TimesFM 3.0, Chronos-2, Moirai 2.0), superam modelos
ajustados localmente (LSTM, SARIMA) e referências ingênuas na previsão
univariada da cota diária de três estações do rio Madeira, para 7 a 90 dias?

- **H1 (pontual).** Para cada estação e horizonte, o MAE no dia exato dos
  fundacionais é menor que o da LSTM e o do SARIMA.
- **H2 (probabilística).** O CRPS dos fundacionais é menor que o da LSTM
  quantílica e o do SARIMA, com cobertura do intervalo de 80% próxima da nominal.
- **H3 (heterogeneidade).** A ordem dos modelos varia entre anos hidrológicos
  (análise descritiva, sem teste confirmatório).

## 2. Dados

- ANA/Hidroweb, cota diária em cm, consistência 2, 1991-01-01 a 2023-12-31.
- Estações-alvo: Porto Velho (15400000), Humaitá (15630000), Manicoré (15700000).
- Humaitá, abril–maio de 2014: 16 dias preenchidos com Santo Antônio (15629000)
  e 5 dias interpolados. Esses valores podem aparecer como **entrada**, mas são
  **mascarados como alvo** na seleção (270 pares origem-horizonte). O teste
  recusa automaticamente qualquer alvo reconstruído.
- Os dados processados são idênticos aos do v1 (verificado: diferença 0).

## 3. Desenho temporal

| Etapa | Período | Uso |
|---|---|---|
| Ajuste para seleção | 1991–2010 | ajustar candidatos (LSTM, SARIMA) |
| Seleção | alvos 2011–2015, 249 origens | escolher configuração e épocas |
| Teste | alvos 2016–2023, 405 origens | avaliação, sem reajuste de hiperparâmetros |

- As origens são semanais e contínuas, de 31/12/2015 a 28/09/2023. Cada origem
  tem todos os 90 alvos até 31/12/2023.
- **Reajuste anual.** As origens do ano Y usam LSTM e SARIMA reajustados com
  dados até 31/12 de Y−1. São 8 janelas (2016–2023; 2023 tem 39 origens).
- A LSTM é reajustada com o número de épocas escolhido na seleção para cada
  semente. O SARIMA reestima coeficientes a cada janela e, dentro dela, só
  atualiza o estado.
- Os fundacionais não ajustam pesos. O único hiperparâmetro selecionado é o
  contexto, entre 365, 730, 1460 e 2920 dias.
- Em toda origem, o modelo recebe somente y[..t].

## 4. Modelos e grids (fixos)

| Modelo | Configuração | Seleção |
|---|---|---|
| Persistência | ŷ = y[t]; quantis empíricos dos resíduos de ajuste por horizonte | — |
| Sazonal ingênuo | ŷ = y[t+h−365]; quantis empíricos idem | — |
| SARIMA | (p,d,q)(0,1,0)[365], 6 ordens; quantis gaussianos do espaço de estados | MAE de seleção |
| LSTM | 1 camada, {32,64} unidades, contexto {90,365,730}; saída direta 90×9, perda pinball; sementes 17, 42, 123 | MAE médio entre sementes; parada antecipada (paciência 8, máx. 60 épocas) |
| TimesFM 3.0 | `google/timesfm-3.0-pytorch@43046b8` | contexto |
| Chronos-2 | `amazon/chronos-2@29ec376` | contexto |
| Moirai 2.0 | `Salesforce/moirai-2.0-R-small@30f43ff` (ambiente `.venv-moirai`) | contexto |

- A previsão pontual de todos os modelos probabilísticos é o quantil 0,5. Nos
  ingênuos, é o próprio valor ingênuo.
- **Mudança em relação ao v1:** a LSTM passa de perda MAE para perda pinball, o
  que permite a avaliação probabilística. A mediana continua sendo um
  estimador de mínimo MAE.

## 5. Métricas

- **Primária:** MAE no dia exato h ∈ {7, 15, 30, 60, 90}, por estação.
- **Secundárias pontuais:** RMSE, viés, NSE, MAE da trajetória 1..h e skill de
  MAE contra persistência e contra o sazonal ingênuo.
- **Probabilísticas:** CRPS (aproximado por 2 × perda quantílica média em
  9 níveis), WQL, cobertura e largura do intervalo de 80% e cobertura por nível.
- Para a LSTM, as métricas são calculadas por semente e reportadas como média
  ± desvio. Nos testes, a perda por origem é a média entre sementes. Não se
  forma um ensemble de previsões.

## 6. Plano estatístico

1. **Diebold–Mariano** com correção HLN. A variância HAC usa núcleo de
   Bartlett com defasagem igual ao maior valor entre a sobreposição de alvos,
   ceil(h/7) − 1, e a regra de Newey–West, 4(n/100)^(2/9). O teste é bilateral.
2. **Família primária:** 12 contrastes × 3 estações × 5 horizontes = 180
   testes por métrica (MAE e CRPS). Os contrastes são cada fundacional contra
   LSTM, SARIMA e sazonal ingênuo, mais os fundacionais entre si. A correção é
   de **Holm**, α = 0,05, separadamente para MAE e CRPS.
3. **IC 95% da diferença média e da diferença relativa**, por bootstrap
   circular de blocos de 13 origens (cerca de 3 meses). A sensibilidade é
   avaliada com blocos de 7 e 26 origens.
4. **Model Confidence Set** (Hansen et al., 2011; T_max, nível 90%, blocos de
   13 origens), por estação e horizonte, para MAE e CRPS.
5. **Friedman + Nemenyi** sobre o MAE em 120 blocos (estação × ano × horizonte),
   com diagrama de diferença crítica. É uma análise de apoio, porque os blocos
   não são independentes.
6. **Análises descritivas (H3):** métricas por ano de teste, por fase da
   climatologia (cheia, vazante, seca, enchente; climatologia 1991–2015) e
   para extremos (alvos ≤ q10 ou ≥ q90 do período 1991–2015).

Um resultado só é chamado de "superior" quando o DM-HLN é significativo após
Holm **e** o IC bootstrap primário exclui zero.

## 7. Ameaças à validade (a declarar)

- Os anos de 2016 a 2023 já foram vistos no v1 (2016–2020 como validação,
  2021–2023 como teste). As configurações do v2 são escolhidas em 2011–2015,
  mas a decisão de desenho não é cega a esses anos.
- **Sobreposição com o pré-treinamento:** é preciso verificar se os corpora de
  TimesFM, Chronos-2 e Moirai (LOTSA/GIFT-Eval) incluem séries da ANA ou
  hidrológicas brasileiras. Sem essa verificação, não se afirma que os dados
  são inéditos para esses modelos.
- Os dados consistidos são publicados com atraso; a avaliação é retrospectiva.
- Santo Antônio é transferida diretamente para Humaitá, sem correção de datum.
  Isso afeta só entradas de 2014.

## 8. Análise secundária proposta (pendente de decisão)

Existem dados **brutos (consistência 1)** de 2024 a meados de 2026, nunca
inspecionados. Proposta: um holdout prospectivo, com modelos ajustados até
31/12/2023 e origens de 2024 a 2026, reportado separadamente como evidência
fora da amostra com dados não consistidos. Não altera o plano primário.

## 9. Execução

```bash
madeira prepare-data --config configs/v2.toml
madeira run --config configs/v2.toml --model persistence seasonal_naive sarima timesfm chronos lstm
.venv-moirai/bin/madeira run --config configs/v2.toml --model moirai
madeira evaluate --config configs/v2.toml
```
