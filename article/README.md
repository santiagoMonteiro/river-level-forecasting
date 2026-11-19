# Artigo SBC: previsão de cota na Bacia do Rio Madeira

Versão anônima, em português, com abstract em inglês conforme o modelo SBC.
O PDF atual tem **12 páginas, incluindo referências**, duas tabelas, 20 referências citadas e três
figuras vetoriais. As análises adicionais usam as previsões salvas; não houve novo treinamento.

## Arquivos

- `main.tex`: texto principal.
- `REVIEW.md`: avaliação de clareza, ajustes editoriais e pendências para submissão.
- `references.bib`: referências científicas e institucionais verificadas.
- `sbc-template.sty` e `sbc.bst`: arquivos de formatação SBC.
- `titlesec.sty`: dependência do modelo, instalada localmente.
- `figures/`: figuras em PDF vetorial e PNG; `overall_horizon_mae` mostra os
  três painéis gerais, `annual_horizon_mae` mostra nove painéis anuais com os
  cinco horizontes, e `paired` mostra a comparação pareada.
- `tables/`: tabelas geradas a partir dos resultados existentes.
- `generate_assets.py`: regeneração das tabelas e figuras a partir do projeto.
- `build.sh`: compilação com pdfLaTeX e BibTeX.
- `evidence.json`: hashes dos resultados usados e verificações numéricas.

No projeto, execute:

```bash
bash article/build.sh
```

O documento compilado será salvo em `output/pdf/madeira_forecasting_sbc.pdf`.
Para regenerar figuras e tabelas antes de compilar:

```bash
python3 analyze_forecast_robustness.py
python3 article/generate_assets.py
bash article/build.sh
```

O arquivo `output/madeira_sbc_source.zip` é autocontido para compilar o artigo:
contém texto, bibliografia, estilos, tabelas e figuras. Não é necessário possuir
os CSVs ou executar o script Python para compilar os materiais já gerados.
Pode ser importado em um projeto LaTeX/Overleaf, selecionando `main.tex` como
arquivo principal. O script de regeneração dos dados, porém, precisa da estrutura
original do projeto, incluindo `experiments/river_stage_v1/`.

## Formatação e dependências

Mantiveram-se as margens do estilo SBC (superior 3,5 cm, inferior 2,5 cm e
laterais 3 cm), o corpo Times de 12 pontos, coluna única e ausência de numeração
de páginas. As fontes auxiliares monoespaçada e sem serifa utilizam Latin Modern,
disponível na instalação local. O modelo padrão não exige `hyperref`; ele não é
utilizado devido à incompatibilidade do gancho bibliográfico do estilo SBC de
2017 com a versão local do pacote. DOI e referências permanecem legíveis.

A instalação existente de TeX Live 2026 já fornece pdfLaTeX, BibTeX, babel,
booktabs, amsmath, graphicx, caption e etoolbox. A dependência ausente `titlesec`
foi obtida do CTAN e incluída na pasta, junto com seu README/licença.
PyMuPDF e pypdf foram instalados isoladamente em `/tmp/madeira_pdf_tools` apenas
para a inspeção do PDF, sem modificar o ambiente dos experimentos.

Fontes dos arquivos do modelo:

- https://www.sbgames.org/arquivos/Template_SBC/template-latex/sbc-template.sty
- https://www.sbgames.org/arquivos/Template_SBC/template-latex/sbc.bst
- https://mirrors.ctan.org/macros/latex/contrib/titlesec.zip

## Notas científicas

- A tabela geral reporta o MAE no dia exato para os horizontes 7, 15, 30, 60 e 90.
  A figura anual usa os cinco horizontes, agrupados por ano da data-alvo;
  o número de origens e a cobertura sazonal diferem entre os anos. Os resultados
  anuais completos e os valores de RMSE estão nos CSVs do experimento.
- A LSTM é representada pela média das métricas de três sementes, não por uma
  média das previsões nem pela melhor semente do teste.
- A unidade cm foi verificada na documentação ANA de 2012, páginas impressas
  23--24, campo `Cota01..31`. A codificação de consistência 2 segue o cabeçalho
  das exportações usadas, não a codificação legada do manual.
- Os intervalos pareados contrastam TimesFM com LSTM, SARIMA e persistência
  sazonal; há correção de Bonferroni para 45 contrastes e sensibilidade ao bloco.
  As análises são exploratórias, pois o teste já havia sido inspecionado.
- Fases vêm da climatologia anterior ao teste; extremos usam percentis prévios
  e a cota observada no alvo. Essas análises não avaliam alertas operacionais.
- O texto explicita a transferência direta de 16 valores de Santo Antônio,
  sem correção entre referências de nível, como limitação do treinamento.
- TimesFM 3.0 é identificado separadamente do artigo original de 2024. A versão
  é documentada pela fonte técnica primária de Jain e Sen (2026).
- As conclusões são de desempenho empírico no recorte estudado. Não se afirma
  ausência de sobreposição com o pré-treinamento nem superioridade universal.
- Antes de submeter a um evento, verifique as regras específicas de anonimato,
  contagem de páginas, política de uso de IA e disponibilidade dos artefatos.

URLs adicionais das fontes institucionais, preservadas para rastreabilidade:

- ANA, manual de 2012: https://www.ana.gov.br/arquivos/infohidrologicas/cadastro/OrientacoesParaEnvioDosDadosHidrologicosColetadosDuranteaResolucaoANEEL_396_1998.pdf
- TimesFM 3.0: https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/
- TimesFM original, ICML 2024: https://proceedings.mlr.press/v235/das24c.html

A lacuna sobre o TimesFM no Madeira é descrita como resultado da literatura
consultada, não como prova definitiva de ineditismo. Uma revisão bibliográfica
sistemática e atualizada é recomendada antes da submissão.
