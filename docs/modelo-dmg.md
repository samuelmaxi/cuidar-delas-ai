# Modelo de diabetes gestacional (DMG)

O fluxo `dmg` usa o modelo do Leo e substituiu o classificador provisório de mama (Random Forest no Wisconsin). Esta página diz de onde o modelo vem, o que o código espera dele e como trocá-lo por outro no futuro, sem mexer no grafo, na API nem no RAG.

## De onde vem

| O quê | Onde |
|---|---|
| Estudo: EDA, auditoria de vazamento, seleção de variáveis, modelos, SHAP, equidade | `notebooks/01_dmg_eda_modelos.ipynb` |
| Dados (CDC Natality 2023, ≈ 5 GB, fora do git) | `data/dmg/`; baixar com `scripts/baixar_dmg.py` |
| Treino reprodutível, por um comando | `scripts/treinar_dmg.py` |
| Artefato lido pela API | `models/dmg.joblib` |
| Métricas (o README e o relatório mostram esses números) | `models/dmg_metrics.json` |
| Figuras | `models/figures/` (arquivos `dmg_*`) |
| Variáveis, rótulos, exemplos e regras de validação | `src/cuidar_delas/ml/dmg.py` |
| Campos do request (gerados das variáveis) | `src/cuidar_delas/api/v1/dmg/schemas.py` |
| Formulário | `ui/app.py` (gerado de `GET /api/v1/dmg/features`, nada a editar) |
| Termos críticos do relato | `src/cuidar_delas/relato/termos_criticos.yaml` |
| Documentos da base de conhecimento | `knowledge/` |

**Notebook e script.** O notebook é o estudo; o script refaz só o treino final, com as decisões que o estudo tomou: amostra de 1 a cada 18 nascimentos (≈ 200 mil), população sem diabetes pré-gestacional, as 15 variáveis abaixo, pré-processamento dentro do pipeline (mediana e z-score nas numéricas, moda nas binárias) e os hiperparâmetros que o algoritmo genético da Seção 8.3 escolheu (regressão logística com `C = 0,001` e peso da classe positiva 1,25 vezes o balanceado; Random Forest com 150 árvores, profundidade 6 e folha mínima de 400). O modelo escolhido é o de maior score do notebook na validação cruzada (regressão logística); o Random Forest segue nas métricas como comparação. O script reproduz as métricas de teste dos gráficos do notebook (recall 0,75 e precisão 0,13 da regressão logística; 0,66 e 0,14 do Random Forest).

**Sobre o `.joblib` que veio com o estudo.** O arquivo `modelo_dmg_logreg.joblib` guarda só o pipeline e vem de uma execução anterior do notebook (regressão logística com `C = 1` e coeficientes diferentes dos da execução final). Por isso `models/dmg.joblib` é regenerado pelo script, no formato abaixo, em vez de copiado.

## Variáveis (15)

Todas são conhecidas antes da triagem de DMG (24ª a 28ª semana). Os nomes da API são os do formulário; a coluna "Estudo" é o nome no notebook e no layout do CDC. Raça e origem são marcadores estatísticos do modelo (a referência é branca não hispânica), não explicação biológica.

| Campo da API | Estudo | Rótulo | Tipo | Faixa |
|---|---|---|---|---|
| `idade_mae` | `MAGER` | Idade da mãe (anos) | int | 12 a 55 |
| `imc_pregestacional` | `BMI` | IMC pré-gestacional (kg/m²) | float | 12 a 70 |
| `filhos_vivos_anteriores` | `PRIORLIVE` | Filhos nascidos vivos anteriores (vivos) | int | 0 a 30 |
| `outros_desfechos_anteriores` | `PRIORTERM` | Outros desfechos gestacionais anteriores (perdas ou interrupções) | int | 0 a 30 |
| `parto_prematuro_anterior` | `RF_PPTERM` | Parto prematuro anterior | bool | 0 ou 1 |
| `hipertensao_pregestacional` | `RF_PHYPE` | Hipertensão pré-gestacional | bool | 0 ou 1 |
| `tratamento_infertilidade` | `RF_INFTR` | Tratamento de infertilidade | bool | 0 ou 1 |
| `medicamento_fertilidade` | `RF_FEDRG` | Medicamento para fertilidade | bool | 0 ou 1 |
| `sem_prenatal` | `SEM_PRENATAL` | Sem pré-natal | bool | 0 ou 1 |
| `mes_inicio_prenatal` | `PRECARE` | Mês de início do pré-natal (ignorado se sem pré-natal) | int | 1 a 10 |
| `estado_civil_solteira` | `EC_Solteira` | Estado civil: solteira (referência: casada) | bool | 0 ou 1 |
| `raca_asiatica` | `RACA_Asiatica` | Raça: asiática (não hispânica) | bool | 0 ou 1 |
| `raca_negra` | `RACA_Negra` | Raça: negra (não hispânica) | bool | 0 ou 1 |
| `raca_hispanica` | `RACA_Hispanica` | Origem hispânica | bool | 0 ou 1 |
| `raca_indigena` | `RACA_Indigena` | Raça: indígena americana ou nativa do Alasca | bool | 0 ou 1 |

Regras de validação além do tipo e da faixa (`ClassificadorDMG`, em `ml/dmg.py`):

- No máximo uma entre `raca_asiatica`, `raca_negra`, `raca_hispanica` e `raca_indigena` (no CDC é uma categoria só). Todas zeradas significa branca ou outra.
- `medicamento_fertilidade` só vale com `tratamento_infertilidade` (no CDC, sem tratamento a pergunta "não se aplica" e o treino a trata como 0).
- Com `sem_prenatal`, o `mes_inicio_prenatal` é ignorado: no treino quem não fez pré-natal tem o mês ausente e imputado pela mediana. O escore não muda com o mês digitado.

## Saída

A tela mostra "Prioridade de triagem de diabetes gestacional: alta" ou "baixa — não dispensa a triagem universal" e o escore. O escore **não é probabilidade de doença**: o modelo usa `class_weight` para achar mais casos, o que infla as probabilidades; serve para ranquear. O limiar é 0,5, o mesmo do `predict` do notebook. Nunca aparece "tem diabetes gestacional".

## Formato do artefato `models/dmg.joblib`

Um `dict` salvo com `joblib.dump`:

```python
joblib.dump({"modelo": pipeline, "fundo_shap": fundo}, "models/dmg.joblib")
```

- `modelo`: pipeline sklearn já treinado, com `predict_proba(X)` (a coluna 1 é a classe positiva) e `feature_names_in_` iguais aos nomes de `FEATURES_DMG`, na mesma ordem. Pré-processamento (escala, imputação) vai dentro do pipeline.
- `fundo_shap`: `DataFrame` com as mesmas colunas, cerca de 50 linhas amostradas do treino (com os ausentes como no treino). É o conjunto de fundo do SHAP.
- `models/dmg_metrics.json`: `{"vencedor": ..., "metrica_central": ..., "modelos": {nome: {cv_recall, cv_f1, teste_recall, teste_precisao, teste_f1, teste_acuracia, ...}}}`. O README e o relatório mostram esses números.

A validação da entrada é feita por `ClassificadorSklearn` (`src/cuidar_delas/ml/base.py`) a partir do `tipo` de cada `Feature` (`float`, `int` ou `bool`) e da faixa `[minimo, maximo]`. Valores fora da faixa viram erro 422 e ficam registrados na auditoria.

## Retreinar

```bash
uv run python scripts/baixar_dmg.py     # uma vez; precisa do 7-Zip e de ≈ 6 GB livres
uv run python scripts/treinar_dmg.py    # ≈ 2 min; ou --arquivo CAMINHO_DO_TXT
uv run pytest tests/test_ml_dmg.py
```

O treino regrava `models/dmg.joblib`, `models/dmg_metrics.json` e as figuras. Depois, atualize os números do README e do relatório (`tests/test_docs.py` e `tests/test_relatorio.py` conferem que eles batem com o JSON) e refaça a imagem Docker (`docker compose up -d --build`).

## Limites que a profissional precisa conhecer

- **Desempenho moderado:** ROC-AUC ≈ 0,70. Com recall de ≈ 0,75, a precisão é ≈ 0,13 (prevalência de 8,3%): para cada gestante com DMG sinalizada há quase 7 alarmes falsos, e ≈ 49% das gestantes recebem prioridade alta. O modelo ordena quem antecipar o acompanhamento; **não dispensa a triagem universal**, e "prioridade baixa" não descarta DMG (≈ 25% dos casos ficam abaixo do limiar).
- **Erros desiguais:** o recall vai de ≈ 13% (menos de 20 anos, IMC abaixo de 18,5) a ≈ 100% (40 anos ou mais, IMC de 40 ou mais). O modelo acha sobretudo quem tem idade e IMC altos.
- **Raça como preditor:** reflete diferenças reais de risco (as diretrizes usam cortes de IMC distintos para asiáticas), mas pode institucionalizar disparidades. O notebook recomenda testar uma versão sem essa variável antes de uso real.
- **Viés de detecção:** quem não fez pré-natal recebe escore **menor** (prevalência registrada de 2,9% contra 8,4%), porque o DMG só é diagnosticado quando há consulta e teste de glicose. O modelo nunca deve reduzir a vigilância de quem não tem acesso ao pré-natal.
- **Rótulo e população:** o alvo é o DMG diagnosticado na certidão de nascimento dos EUA em 2023; sem histórico familiar, DMG anterior nem glicemia. Não há validação externa nem para a população brasileira.

## Trocar por outro modelo

Para colocar outro modelo tabular e binário no lugar deste (o contrato atual):

1. Troque o dataset (ou o script de download) em `data/dmg/` e registre a licença no README dessa pasta.
2. Substitua `notebooks/01_dmg_eda_modelos.ipynb` pelo estudo novo. Mantenha a discussão de falso negativo contra falso positivo: aqui um falso negativo é uma gestante com DMG que fica sem acompanhamento precoce.
3. Gere o artefato no formato acima em `models/dmg.joblib` e as métricas em `models/dmg_metrics.json`. Adapte `scripts/treinar_dmg.py` para o treino continuar reproduzível por um comando.
4. Em `src/cuidar_delas/ml/dmg.py`, edite `_DEF` (que gera `FEATURES_DMG`, `COLUNAS_ESTUDO_DMG` e os campos da API) e `EXEMPLOS_DMG` (um caso `prioridade_alta` e um `prioridade_baixa`, com todos os campos). Os nomes têm que ser exatamente as colunas do treino, na ordem do formulário.
5. Rode `uv run pytest tests/test_ml_dmg.py`: o teste confere o contrato (colunas batem com o modelo, exemplos, rótulos, regras de validação, leitura do layout do CDC).
6. Suba a API (`uv run uvicorn cuidar_delas.api.main:app`) e a UI (`uv run streamlit run ui/app.py`): o formulário já aparece com os campos novos.

Mantenha a saída em linguagem de apoio (prioridade de triagem, nunca diagnóstico) e os rótulos de `criar_classificador_dmg`.

### Se o modelo for multiclasse ou de imagem

| Ponto | O que muda |
|---|---|
| `src/cuidar_delas/ml/base.py` | `_proba` pega a coluna 1 de `predict_proba`; com mais de duas classes é preciso definir qual classe (ou combinação) é "prioridade alta" e como ficam `ResultadoClassificacao` (hoje `positivo`, `probabilidade`, `rotulo`) e o `limiar`. Para imagem, `classificar` recebe pixels em vez de `dict` de números e `validar` checa formato e tamanho do arquivo |
| Schema da API (`src/cuidar_delas/api/v1/schemas.py`, `src/cuidar_delas/api/analise.py`) | `modelo_dados` só gera campos numéricos. Imagem exige endpoint `multipart/form-data` (já há `python-multipart`, usado na transcrição em `src/cuidar_delas/api/v1/transcricao/router.py`) |
| Rótulos | Cada classe precisa de um rótulo em linguagem de apoio, sem diagnóstico. Revise `src/cuidar_delas/llm/prompts.py` e `src/cuidar_delas/guardrails.py` |
| SHAP | `shap.Explainer` sobre `predict_proba` tabular não serve para imagem; use Grad-CAM ou `shap.DeepExplainer`/`GradientExplainer`. Em multiclasse, escolha a classe explicada. `Fator` (feature, label, valor, contribuição) pode virar uma região da imagem |
| UI (`ui/app.py`) | Formulário gerado de `/features` vira `st.file_uploader` (imagem) e a explicação deixa de ser lista de fatores; para multiclasse, mostre a probabilidade por classe |
| Grafo (`src/cuidar_delas/grafo.py`) | Os nós não mudam; o dicionário `entrada` do estado passa a carregar a imagem (ou seu caminho). Cuide para a auditoria registrar um identificador da entrada, não os pixels |
| Auditoria (`src/cuidar_delas/auditoria.py`) | Continua gravando entradas usadas e resultado de toda análise; para imagem, grave hash e metadados |

Combine antes com o time, porque essas mudanças tocam mais do que os arquivos da tabela principal.
