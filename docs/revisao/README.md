# Conferência do checklist no código — protocolo v2

Resposta aos 74 itens do checklist, com a evidência no código, os números
recomputados e o que ficou pendente. Base: branch `v2`, commit `065c0cc`.

**Legenda:** ✅ confere · ⚠️ confere com ressalva · ❌ precisa corrigir ·
⏳ depende de `results/v2/`, que não é versionado.

Reprodução:

```bash
python3 docs/revisao/verificar_dados.py       # seções 1 e 2 + figuras 01-05
python3 docs/revisao/verificar_resultados.py  # seções 4 a 6 a partir de paper/evidence.json
python3 docs/revisao/figuras_resultados.py    # figuras 06 e 07
```

Saídas: `achados_dados.json`, `achados_resultados.json` e `figuras/`.

---

## Resumo do que exige ação

| # | O quê | Gravidade |
|---|---|---|
| 6.1 | Afirmação sobre o sazonal ingênuo está **errada** (fig. 06) | alta |
| 5.10 | "O MCS converge para o mesmo quadro" contradiz os números | alta |
| 7.2 | O paper descreve o corpus do TimesFM **2.5**, não do 3.0 | alta |
| 1.4 | Transferência sem ajuste de datum: justificada, mas não quantificada (fig. 02) | média |
| 1.6 | 82% das origens de teste têm 2014 reconstruído no contexto | média |
| 3.3 | Todos os fundacionais escolheram o contexto na **borda** da grade | média |
| 6.2 | Tabela 3 omite o sazonal ingênuo e os horizontes 15 e 60 | média |
| 1.8 | Defasagem de 365 linhas desalinha o calendário em 26% dos casos | baixa |
| 3.4 | Quantis do TimesFM não passam por ordenação, ao contrário dos demais | baixa |
| 7.3 | Falta o link anonimizado do código e das previsões | bloqueia submissão |

---

## 1. Dados

### ✅ 1.1 Por que os dados terminam em 2023

O corte é **determinado pelo dado**, não por filtro arbitrário. O nível 2
termina exatamente em `2023-12-31` nas três estações; o nível 1 vai até
junho de 2026:

| Estação | Nível 2 (fim) | Nível 1 (fim) | Dias de nível 1 após 2023 |
|---|---|---|---|
| Humaitá | 2023-12-31 | 2026-06-24 | 882 |
| Manicoré | 2023-12-31 | 2026-06-30 | 912 |
| Porto Velho | 2023-12-31 | 2026-06-30 | 903 |

Filtro em `src/madeira/data.py:49` (`consistency="2"`); `data_end` em
`configs/v2.toml`. Os dados brutos de 2024–2026 **estão no repositório** e o
`docs/protocolo_v2.md` §8 já propõe o holdout prospectivo. Figura `01`.

### ✅ 1.2 2022 e 2023 são nível 2

365 dias de nível 2 em 2022 e 365 em 2023, nas três estações. Não há mistura:
o filtro só admite nível 2 e o `preparation_report.json` registra 0 dias
faltantes em Manicoré e Porto Velho.

### ✅ 1.3 Tratamento das lacunas de Humaitá

21 dias, exatamente como o checklist supunha: **16 pela doadora e 5 por
interpolação linear**, nas duas janelas de 2014 (15–30/04 e 12–16/05).
Série final: 12 032 `observed` + 16 `donor` + 5 `interpolated` = 12 053.
`data.py:71-80`, `data/processed/preparation_report.json`. Figura `05`.

### ⚠️ 1.4 Como a cota da doadora foi transferida

**Cópia direta, sem regressão e sem deslocamento** (`data.py:74`,
`series.fillna(donor)`; a docstring diz "sem correção de referência de nível").

A justificativa existe e é forte, mas **não aparece no paper**. Recomputada
sobre os 3 210 dias de sobreposição (2011-02-26 a 2019-12-31):

| Medida | Valor |
|---|---|
| Pearson (nível) | 0,99971 |
| Pearson (variação diária) | 0,9561 |
| Diferença **mediana** | **0,0 cm** |
| Diferença média | −0,36 cm |
| Diferença média usando só dados anteriores à lacuna (n = 1 144) | +0,64 cm |
| Diferença média em 2014 (n = 344) | −0,60 cm |
| Desvio-padrão da diferença | 11,2 cm |
| P5–P95 | [−18, +12] cm |
| Melhor defasagem (correlação cruzada das variações) | **0 dias**, simétrica |

Ou seja: um ajuste de datum deslocaria menos de 1 cm, abaixo da resolução de
leitura da régua (1 cm), e a correlação cruzada tem pico em zero e é simétrica
(0,796 em −1 contra 0,801 em +1) — padrão de **medidores co-locados**, não de
estações vizinhas com propagação de onda. O inventário da ANA confirma: as duas
ficam a ~350 m uma da outra e têm a mesma área de drenagem (1 090 000 km²).

A ressalva real não é o viés, é a **dispersão**: cada dia transferido carrega
±11 cm de ruído. Como são 16 dias de entrada e nenhum alvo, o efeito é
desprezível, mas convém dizê-lo com número.

→ **Ação:** incluir a figura `02_equivalencia_doadora.png` (ou só a mediana de
0,0 cm e o r = 0,99971) na seção de dados.

### ✅ 1.5 Os valores reconstruídos nunca são alvo de avaliação

Ambas as proteções existem:

- **Seleção:** `protocol.py:134-141` (`horizon_mae`) aplica a máscara
  `task.observed`; `lstm.py:143-144` idem na parada antecipada. O protocolo
  registra 270 pares origem–horizonte mascarados.
- **Teste:** `protocol.py:126-131` (`_check_test_targets_observed`) levanta erro
  se qualquer alvo de teste for reconstruído; `pipeline.py:56-57` recusa
  previsões cujo `observed` não seja todo verdadeiro.

### ⚠️ 1.6 Os reconstruídos entram no contexto das previsões de teste

Sim, e em mais casos do que a estimativa do checklist. Com o contexto
selecionado de 2 920 dias:

- **333 das 405 origens de teste (82,2%)** ainda contêm abril/maio de 2014 na
  janela de entrada;
- a última origem afetada é **2022-05-12** (a estimativa era "início de 2022").

São 21 dias em 2 920 (0,7% da janela) e apenas em Humaitá. O `protocolo_v2.md`
§7 já declara o ponto; falta a magnitude.

→ **Ação:** trocar "afeta só entradas de 2014" por "afeta a entrada de 82% das
origens de teste de Humaitá, 21 dias em 2 920".

### ✅ 1.7 Mudança de régua entre 1991 e 2023

Não há sinal de degrau. Variações diárias acima de 150 cm:

| Estação | Nº | Maior | Data |
|---|---|---|---|
| Humaitá | 1 | 156 cm | 1992-08-28 |
| Manicoré | 0 | 101 cm | 1992-08-01 |
| Porto Velho | 3 | 176 cm | 2015-12-06 |

Todas em início de enchente, fisicamente plausíveis, sem persistência de nível
depois do salto. Não há correção de datum no código — o que é consistente com
a ausência de saltos.

### ⚠️ 1.8 Ano bissexto na defasagem de 365 dias

**Deslocamento fixo de 365 linhas**, não alinhamento por calendário:

- sazonal ingênuo: `baselines.py:60` (`start = len(history) - SEASONAL_LAG`);
- SARIMA: `sarima.py` (`train[period:] - train[:-period]`).

Efeito recomputado sobre as 405 origens de teste: a data apontada erra em
**1 dia em ~26% dos pares origem–horizonte** (fração desalinhada entre 0,247 e
0,259 conforme o horizonte); nunca mais de 1 dia. Em uma série com amplitude
anual de 13 m, 1 dia de desalinhamento é ruído pequeno, mas é uma escolha de
implementação que deve ser declarada.

### ✅ 1.9 Amplitude anual (escala dos erros)

| Estação | Amplitude anual mediana | Mín–Máx da série |
|---|---|---|
| Humaitá | 13,06 m | 8,94–25,63 m |
| Manicoré | 13,36 m | 10,37–28,87 m |
| Porto Velho | 13,33 m | 1,12–19,69 m |

Referência útil para o texto: **MAE de 100 cm ≈ 7,5% da amplitude anual**.
Figura `04`.

---

## 2. Protocolo temporal

### ✅ 2.1 Quantidade e datas das origens

Confere exatamente:

- **Teste:** 405 origens, de **2015-12-31** a **2023-09-28**;
- **Seleção:** 249 origens, de 2010-12-31 a 2015-10-02, com alvos de
  **2011-01-01 a 2015-12-31**.

Origens por janela: 53, 52, 52, 52, 52, 53, 52, 39 (a última trunca em
setembro para manter os 90 alvos dentro de 2023).

### ✅ 2.2 A primeira origem pertence à janela de 2016

Sim. `protocol.py:109` usa `searchsorted(..., side="right") - 1`, então a
origem 2015-12-31 cai no índice 0, cujo `fit_end` é 2015-12-31 — isto é, o
modelo ajustado até o fim de 2015, que é a janela de 2016. Correto.

### ✅ 2.3 Reajuste anual sem vazamento

`runner.py:150-158`: para cada janela, `fit_data = series.until(fit_end)` e o
modelo é reconstruído do zero (`build(selected, seed)`). A normalização da LSTM
é calculada dentro do `fit`, a partir desse recorte (`lstm.py:76-77`), portanto
nunca vê o futuro da janela. O SARIMA reestima os coeficientes por janela e só
atualiza o estado dentro dela.

### ✅ 2.4 Pré-registro anterior às previsões de teste

| Commit | Data | Conteúdo |
|---|---|---|
| `115f9c1` | 2026-11-19 12:33 | prepara o protocolo v2 |
| `4cf52c2` | 2026-11-19 16:05 | **registra a aprovação do protocolo** |
| `065c0cc` | 2026-12-01 07:54 | `full experiment` (previsões de teste) |

A ordem está correta. A ressalva de que 2016–2023 já foi visto no v1 está
declarada em `protocolo_v2.md` §7 — manter essa declaração no paper.

---

## 3. Modelos

### ✅ 3.1 Versões e checkpoints

Revisões fixadas por hash em `configs/v2.toml` e a revisão resolvida é gravada
no manifesto (`foundation.py:45`):

| Modelo | Checkpoint | Revisão |
|---|---|---|
| TimesFM 3.0 | `google/timesfm-3.0-pytorch` | `43046b85…` |
| Chronos-2 | `amazon/chronos-2` | `29ec3766…` |
| Moirai 2.0-R-small | `Salesforce/moirai-2.0-R-small` | `30f43ff0…` |

⚠️ O **número de parâmetros não é registrado**. Acrescentar ao manifesto (uma
linha somando `numel()` dos pesos carregados) evita depender do model card.

### ✅ 3.2 TimesFM em modo univariado

Sim, por construção: `foundation.py:61` monta cada contexto como vetor 1-D.
É coerente com a pergunta do artigo (previsão univariada). Vale uma frase nas
limitações: o TimesFM 3.0 aceita `past_only_covariates` e
`past_future_covariates`, de modo que o uso univariado é escolha de desenho,
não limitação do modelo.

### ⚠️ 3.3 Grade de contexto na borda

Grade `{365, 730, 1460, 2920}` e **todos os fundacionais escolheram 2 920**, o
maior valor. Escolher na borda é o alvo mais fácil de um revisor: não se sabe
se o desempenho ainda melhoraria com contexto maior.

→ **Ação:** acrescentar ao menos um valor acima (5 840 ≈ 16 anos) para mostrar
onde a curva satura, ou declarar explicitamente o limite de contexto suportado
por cada modelo e que 2 920 é esse limite prático.

### ⚠️ 3.4 Quantis dos fundacionais

- TimesFM e Moirai: quantis **nativos**, selecionados por `select_levels`
  (`foundation.py:88-89`, `145-148`). ✅
- Chronos: `predict_quantiles(quantile_levels=levels)` (`foundation.py:107`) —
  a biblioteca pode **interpolar** internamente. Convém verificar e declarar.
- Previsão pontual = mediana em todos. ✅
- ⚠️ **Inconsistência:** Chronos (`:112`), Moirai (`:144`), LSTM
  (`lstm.py:161`) e os ingênuos (`baselines.py:37`) passam por `np.sort`;
  **o TimesFM não**. Se ele devolver quantis cruzados, isso entra direto no
  CRPS. Acrescentar o `np.sort` por simetria.

### ⚠️ 3.5 Instabilidade de treino da LSTM

Não há dropout, weight decay nem agendamento de taxa. Só há parada antecipada
(paciência 8, máx. 60 épocas) e recorte de gradiente em 1,0 (`lstm.py:114`).
A variação de épocas entre sementes (27/6/12) é esperada nesse desenho.

→ **Ação mínima:** reportar as épocas escolhidas por semente e janela (já estão
em `validation_search.csv` e nos manifestos) e dizer que a variação é
consequência da parada antecipada, não de instabilidade numérica.

### ✅ 3.6 Média das métricas, não ensemble

Confirmado e coerente: as métricas são por semente e agregadas depois
(`pipeline.py:75-78`); **as perdas por origem usadas no DM são a média entre
sementes** (`pipeline.py:111`), como a docstring de `stats.py` exige. Não se
forma ensemble, e isso está declarado em `protocolo_v2.md` §5.

⚠️ Observação metodológica: um ensemble das 3 sementes seria uma base **mais
forte** e é o que um revisor pediria, já que os fundacionais são determinísticos
e a LSTM não. Vale uma frase explicando a escolha.

### ✅ 3.7 Cruzamento de quantis na LSTM

`lstm.py:161` aplica `np.sort` no eixo dos quantis. Sem cruzamento.

### ✅ 3.8 As seis ordens do SARIMA

`(1,0,0)`, `(2,0,0)`, `(1,0,1)`, `(1,1,0)`, `(2,1,0)`, `(1,1,1)`.
"(1,0,1)" na Tabela 1 é a **parte não sazonal ajustada sobre a diferença
anual** z[t] = y[t] − y[t−365], ou seja, SARIMA(1,0,1)(0,1,0)[365]. Está
explicado na docstring de `sarima.py`, mas convém repetir na legenda da tabela.

### ✅ 3.9 Persistência e sazonal ingênuo

- Persistência: ŷ[t+h] = y[t] (`baselines.py:45`).
- Sazonal ingênuo: ŷ[t+h] = y[t+h−365] (`baselines.py:57-61`).
- Quantis: quantis empíricos dos resíduos **por horizonte**, calculados só no
  período de ajuste e **não condicionais à estação do ano**
  (`baselines.py:29-31`) — exatamente como o checklist descreve.

### ⚠️ 3.10 Faltam climatologia e persistência de anomalia

Confirmado: não existem no `configs/v2.toml` nem em `models/`. São baratas
(fecham em segundos) e encaixam no contrato `ForecastModel`
(`fit`/`predict`/`metadata`).

Por que importam aqui: o sazonal ingênuo usa **um único ano** como referência,
enquanto a climatologia usa a média de todos os anos de ajuste — é uma
referência sazonal muito mais forte, e é a primeira coisa que um revisor de
hidrologia vai rodar. A persistência de anomalia (climatologia + desvio atual)
costuma ser ainda melhor em horizonte médio.

→ **Ação:** acrescentar as duas como referências descritivas. Não alteram a
família pré-registrada de contrastes se entrarem apenas como linhas adicionais
nas tabelas de MAE.

---

## 4. Métricas

### ✅ 4.1 MAE só sobre alvos observados

Na seleção, a máscara é explícita (`protocol.py:134-141`). No teste, não há
alvo reconstruído por construção (`protocol.py:126-131`), então T = 405 origens
por estação e horizonte. Vale definir T na fórmula do paper como "origens com
alvo observado", que é o caso geral.

### ✅ 4.2 Fator do CRPS

`metrics.py:26`: `crps = 2.0 * mean(pinball)` sobre os 9 níveis — algebricamente
idêntico a `(2/9) × soma`. O fator está correto.

### ✅ 4.3 Cobertura do intervalo de 80%

`coverage80` = fração de alvos em [q0,1 ; q0,9] (`metrics.py:43`). Recomputando
as médias a partir do `evidence.json`:

| Modelo | Média nas 15 combinações | Média nas 9 células da Tabela 3 | Mín | Máx |
|---|---|---|---|---|
| TimesFM | 0,775 | 0,769 | 0,731 | 0,815 |
| Chronos-2 | 0,767 | 0,761 | 0,709 | 0,805 |
| Sazonal ingênuo | 0,755 | 0,755 | 0,733 | 0,783 |
| Persistência | 0,753 | 0,749 | 0,689 | 0,805 |
| Moirai | **0,747** | **0,721** | 0,627 | 0,832 |
| LSTM | 0,709 | 0,709 | 0,573 | 0,774 |
| SARIMA | 0,688 | 0,679 | 0,519 | 0,780 |

A suspeita do checklist estava certa: o **0,75 do texto é a média das 15
combinações**, enquanto as 9 células impressas dão 0,72. LSTM (0,71) e SARIMA
(0,69) conferem.

→ **Ação:** dizer no texto qual média está sendo reportada.

### ⏳ 4.4 Largura dos intervalos

`width80` é calculada pelo pipeline (`metrics.py:44`) mas **não está no
`evidence.json`**, e `results/` não é versionado — não dá para conferir os
~2,5 m aqui. É uma linha a acrescentar no gerador de evidências.

### ✅ 4.5 PIT / cobertura em vários níveis

Já está pronto: `metrics.py:45-46` grava `cov_q0.1` … `cov_q0.9` por estação,
modelo e horizonte. Um diagrama de confiabilidade sai direto de
`probabilistic_metrics.csv`, sem código novo.

---

## 5. Avaliação estatística

### ✅ 5.1 Defasagem do Newey-West

`pipeline.py:132`:

```python
lag = max(overlap_lag(horizon, cfg.origin_step_days), int(4 * (len(wide) / 100) ** (2 / 9)))
```

Com n = 405, a regra de Newey-West dá `int(5,43) = 5`; a sobreposição dá
`ceil(h/7) − 1`, isto é, 0, 1, 4, 8 e 12. Resultado: **5 para h = 7, 15 e 30;
8 para h = 60; 12 para h = 90** — a faixa de 5 a 12 do checklist.

### ✅ 5.2 Correção HLN e distribuição t

`stats.py:51-54`: `h = lag + 1`, fator
`sqrt((n + 1 − 2h + h(h−1)/n)/n)` e p bilateral em `t(n−1)`.

### ✅ 5.3 Família de Holm

`pipeline.py:150-151` aplica Holm **por métrica** sobre toda a tabela:
12 contrastes × 3 estações × 5 horizontes = **180 por métrica**, MAE e CRPS
separados. Total 360 contrastes, 186 significativos.

### ✅ 5.4 p ajustado da LSTM em horizontes longos

O menor p ajustado entre os casos **não confirmados** é **0,1015**, no
TimesFM × LSTM em Porto Velho a 60 dias, com ganho de 22,7% e IC
[9,7%; 34,1%] — exatamente os números do checklist. Há **18 casos** em que o IC
exclui zero mas Holm não confirma; esse é o primeiro deles na ordenação.

### ✅ 5.5 Os 3 casos acima de 7 dias com IC incluindo zero

Para o TimesFM, são **Manicoré a 30, 60 e 90 dias** — a suspeita estava certa.
Para o Chronos-2 são 8 casos; para o Moirai, 7. Figura `07`.

### ✅ 5.6 Por que o Chronos supera o SARIMA mais vezes

| Contraste | Superior (DM+Holm+IC) | Vitórias de MAE |
|---|---|---|
| TimesFM × SARIMA | 12 | 15/15 |
| Chronos-2 × SARIMA | **14** | 15/15 |
| TimesFM × Chronos-2 | **0** | 13/15 |

Os dois vencem o SARIMA em todas as 15 combinações de MAE. A diferença está na
**variância da diferença de perdas** entre origens, não na média: o DM divide
pela variância de longo prazo, e a vantagem do Chronos sobre o SARIMA é mais
estável ao longo das origens, ainda que menor em média. Soma-se a isso a
ordenação de Holm, que é global na família de 180.

As combinações em que o TimesFM **não** tem MAE menor que o Chronos são
Manicoré a 60 e 90 dias. E o contraste direto entre os dois **não é
significativo em nenhuma das 15 combinações, nos dois sentidos**.

→ **Ação:** o texto não deve sugerir que o TimesFM é superior ao Chronos-2;
pelos critérios pré-registrados, eles são indistinguíveis.

### ✅ 5.7 Bootstrap em blocos

Circular (`stats.py:75`, com `% n`), 10 000 reamostragens, blocos de 7, 13 e 26
com 13 como primário — tudo em `configs/v2.toml`. ⏳ O bloco de 52 (sazonalidade
anual) não foi testado; é mudar uma lista na configuração e reavaliar.

### ✅ 5.8 Friedman-Nemenyi: pseudorreplicação

Os 120 blocos são **estação × janela × horizonte** (`pipeline.py:173`) — 3 × 8 × 5.
Não são independentes: a mesma origem entra em 5 horizontes.

Recomputando a diferença crítica:

| Blocos | CD |
|---|---|
| 120 (atual) | 0,822 |
| 24 (estação × ano) | 1,839 |
| 8 (anos) | 3,185 |

Batem com o esperado no checklist. **Ponto importante:** a diferença de postos
entre TimesFM (1,70) e Chronos-2 (2,09) é **0,392**, já abaixo da CD mesmo com
os 120 blocos inflados. O teste não separa os dois em nenhuma contagem de
blocos — coerente com o item 5.6.

### ✅ 5.9 Postos médios e χ²

Todos conferem: persistência 6,508; sazonal ingênuo 5,775; SARIMA 4,592;
Moirai 4,150; LSTM 3,183; Chronos-2 2,092; TimesFM 1,700. **Soma = 28,0**, igual
a k(k+1)/2 = 28 ✓. χ² = 499,21, p ≈ 1,2 × 10⁻¹⁰⁴.

### ⚠️ 5.10 MCS e coerência com o DM

Contagens confirmadas (MAE): TimesFM 15, Chronos-2 11, LSTM 5, Moirai 1,
SARIMA e ingênuos 0. Em CRPS: 15, 10, 4, 1.

A frase do paper precisa de revisão. O MCS exclui a LSTM em **10 de 15**
combinações, enquanto o DM+Holm confirma superioridade sobre a LSTM em apenas
**3 de 15**. Não é contradição — são critérios diferentes (o MCS pergunta
"pertence ao conjunto dos melhores?", o DM+Holm pergunta "A é melhor que B,
corrigindo 180 comparações?") — mas dizer que "converge para o mesmo quadro"
apaga justamente a informação interessante.

→ **Ação:** trocar por algo como "o MCS é mais permissivo que o critério
pré-registrado e exclui a LSTM em 10 das 15 combinações, enquanto o DM com Holm
confirma superioridade em 3; a divergência vem da correção de multiplicidade".

---

## 6. Resultados, tabelas e figuras

### ❌ 6.1 Frase incorreta sobre o sazonal ingênuo

O paper (linhas 240–242 de `paper/main.tex`) diz que o sazonal ingênuo "é
superado por todos os demais modelos até 60 dias; a 90 dias, só o Moirai fica
acima dele". Recomputando do `evidence.json`:

| Horizonte | Modelos com MAE **maior** que o sazonal ingênuo |
|---|---|
| 7, 15 | nenhum |
| **30** | **persistência** (nas 3 estações) |
| **60** | **persistência** (nas 3 estações) |
| **90** | **Moirai e persistência** (3 estações) + **SARIMA** (Manicoré) |

Dois erros: a persistência já é pior que o sazonal ingênuo a partir de 30 dias,
e a 90 dias não é "só o Moirai". Figura `06`.

### ⚠️ 6.2 Tabela 3 incompleta

Confirmado: imprime apenas h = 7, 30 e 90 e omite o sazonal ingênuo, embora o
protocolo defina 5 horizontes. Os dados completos saem de
`evaluation/probabilistic_metrics.csv` sem reprocessamento.

### ⏳ 6.3 Estratos por fase e por P10/P90

O que dá para confirmar no código:

- P10/P90 calculados **só com dados até `selection.end` = 2015-12-31**
  (`strata.py:25` e `:35`) ✅;
- classificação pelo **valor do alvo** (`strata.py:43-44`) ✅;
- fase por climatologia do dia do ano, média móvel cíclica de 31 dias,
  quartis (`strata.py:29-34`); 29/02 mapeado para 28/02 (`:19`) ✅.

Os **n por grupo** (311, 290, 317, 297; extremos 198 e 135) estão em
`evaluation/stratified_metrics.csv` e `strata_rules.json`, não versionados.

### ⏳ 6.4 Caso da seca de 2023

`evidence.json` confirma estação `manicore` e origem `2023-08-17`. A **regra**
que escolhe a origem não está no `evidence.json` — está no código de geração de
figuras, que não foi versionado nesta branch. Os limites do intervalo de 80% de
cada modelo saem de `test_predictions.csv.gz`.

→ Pergunta em aberto e relevante: o SARIMA cobriu por ter mediana mais baixa,
por ter faixa mais larga, ou os dois? A Tabela 3 mostra que o SARIMA tem a
**menor cobertura média** (0,688) — então, se ele cobriu neste caso, muito
provavelmente foi pela mediana, não pela largura. Vale confirmar com os dados.

### ⚠️ 6.5 Figura 5 sem o SARIMA

Procede. Se o SARIMA foi o único a cobrir o observado, omiti-lo da figura do
caso enfraquece a própria discussão. Incluir.

### ⚠️ 6.6 Legenda da Figura 3

Procede. "Cheio = superior" não descreve um marcador que também sinaliza
inferioridade (Moirai em Manicoré a 90 dias). Trocar por "significativo pelo
critério pré-registrado", com o sinal indicado por outro meio.

### ⏳ 6.7 Heterogeneidade entre anos

Depende de `evaluation/point_metrics_by_window.csv`. O `evidence.json` só traz
os agregados do período inteiro.

---

## 7. Custo e reprodutibilidade

### ⏳ 7.1 Custo

Os tempos estão em `<modelo>/timings.csv`, por fase (`selection`/`test`),
janela, candidato e semente (`runner.py:136-137`, `:168-169`) — portanto dá
para separar o que a "≈3 h" da LSTM inclui. Não versionado.

Pelo desenho, o total da LSTM deve somar: 6 candidatos × 3 sementes (seleção) +
8 janelas × 3 sementes (reajuste), **por estação**. O hardware está no manifesto
(`environment`), também não versionado.

### ⚠️ 7.2 Contaminação no pré-treinamento

`protocolo_v2.md` §7 já declara a ameaça e diz que **falta verificar**. O paper,
porém, descreve o corpus do **TimesFM 2.5**, não do 3.0 — isso precisa ser
corrigido antes de submeter.

→ **Ação:** registrar no README o corpus declarado de cada modelo, com a fonte
(model card oficial, não espelho) e a data de corte. Para o TimesFM 3.0, o card
lista GiftEvalPretrain, Wikipedia Pageviews (até nov/2023), Google Trends (até
2022) e dados sintéticos — justamente o período do teste, o que torna a
declaração obrigatória.

### ⚠️ 7.3 Link anonimizado

Não há link no `README.md`. É contribuição (iv) do paper e bloqueia a submissão.

### ✅ 7.4 Sementes e versões

- Sementes fixas: LSTM 17/42/123 e bootstrap 2026, em `configs/v2.toml` ✅
- `torch.use_deterministic_algorithms(True)` em `lstm.py:75` ✅
- Fixados por versão exata: `timesfm[torch]==3.0.2`,
  `chronos-forecasting==2.3.2`, `uni2ts` por SHA de commit ✅
- ⚠️ `numpy`, `pandas`, `scipy`, `statsmodels` e `torch` têm apenas limite
  inferior (`>=`). O manifesto grava as versões efetivas, mas um *lockfile*
  (`uv.lock` ou `requirements.txt` congelado) fecharia a lacuna.

---

## Figuras

| Arquivo | Sustenta |
|---|---|
| `01_cobertura_consistencia.png` | 1.1, 1.2 — nível 2 termina em 2023; nível 1 vai a 2026 |
| `02_equivalencia_doadora.png` | **1.4** — por que a cópia sem ajuste é defensável |
| `03_correlacao_cruzada.png` | 1.4 — pico em zero e simétrico: medidores co-locados |
| `04_amplitude_anual.png` | 1.9 — escala para interpretar o MAE |
| `05_lacunas_2014.png` | 1.3 — os 16 dias da doadora e os 5 interpolados |
| `06_mae_por_horizonte.png` | **6.1** — a afirmação sobre o sazonal ingênuo |
| `07_ganhos_vs_lstm.png` | 5.4, 5.5 — IC exclui zero, Holm não confirma |
