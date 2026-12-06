# Como substituir pelo modelo do Leo

O classificador de mama que acompanha o repositório é **provisório**: Random Forest treinado no Breast Cancer Wisconsin (Diagnostic), 10 atributos "mean". Esta página diz o que o Leo troca para colocar o modelo dele no lugar, sem mexer no grafo, na API nem no RAG.

## O que muda

| Arquivo | O que o Leo faz |
|---|---|
| `notebooks/01_mama_eda_modelos.ipynb` | Substitui pelo notebook dele (EDA, modelos, métricas) |
| `data/mama/` | Coloca o dataset dele (ou um script de download) |
| `models/mama.joblib` | Substitui pelo artefato dele (pipeline sklearn com `predict_proba`) |
| `models/mama_metrics.json` | Métricas dele (mesmo formato) |
| `src/cuidar_delas/ml/mama.py` | Atualiza `FEATURES_MAMA` (nome, label pt-BR, tipo, faixa) e `EXEMPLOS_MAMA`; se preciso, o explainer SHAP |
| `src/cuidar_delas/api/v1/mama/schemas.py` | Nada a editar: os campos do request são gerados de `FEATURES_MAMA` |
| `ui/app.py` | Nada a editar: o formulário é gerado a partir de `GET /api/v1/mama/features`; só muda se houver campo especial |
| `src/cuidar_delas/relato/termos_criticos.yaml` e `knowledge/` | Opcional: termos críticos e documentos do dataset dele |

## Formato do artefato `models/mama.joblib`

Um `dict` salvo com `joblib.dump`:

```python
joblib.dump({"modelo": pipeline, "fundo_shap": fundo}, "models/mama.joblib")
```

- `modelo`: pipeline sklearn já treinado, com `predict_proba(X)` (a coluna 1 é a classe positiva, "prioridade de investigação alta") e `feature_names_in_` iguais aos nomes de `FEATURES_MAMA`, na mesma ordem. Pré-processamento (escala, imputação) vai dentro do pipeline.
- `fundo_shap`: `DataFrame` com as mesmas colunas, cerca de 50 linhas amostradas do treino. É o conjunto de fundo do SHAP.
- `models/mama_metrics.json`: `{"vencedor": ..., "metrica_central": ..., "modelos": {nome: {cv_recall, cv_f1, teste_recall, teste_precisao, teste_f1, teste_acuracia}}}`. O README mostra esses números.

`scripts/treinar_mama.py` é o exemplo de referência: gera os dois arquivos e as figuras em `models/figures/`.

A validação da entrada é feita por `ClassificadorSklearn` (em `src/cuidar_delas/ml/base.py`) a partir do `tipo` de cada `Feature` (`float`, `int` ou `bool`) e da faixa `[minimo, maximo]`. Valores fora da faixa viram erro 422 e ficam registrados na auditoria.

## Passo a passo

1. Coloque o dataset (ou o script de download) em `data/mama/` e registre a licença no README dessa pasta.
2. Substitua `notebooks/01_mama_eda_modelos.ipynb` pelo seu notebook. Mantenha a discussão de falso negativo contra falso positivo: aqui um falso negativo é um caso que deixa de ser investigado.
3. Treine e salve o artefato no formato acima em `models/mama.joblib` e as métricas em `models/mama_metrics.json`. Adapte `scripts/treinar_mama.py` se quiser que o treino continue reproduzível por um comando.
4. Em `src/cuidar_delas/ml/mama.py`, edite `FEATURES_MAMA` (um `Feature(nome, label, minimo, maximo, tipo)` por coluna do seu modelo) e `EXEMPLOS_MAMA` (um caso `prioridade_alta` e um `prioridade_baixa`, com todos os campos). Os nomes têm que ser exatamente as colunas do treino.
5. Rode `uv run pytest tests/test_ml_mama.py`. O teste confere o contrato (colunas batem com o modelo, exemplos, rótulos, validação de entrada). Se os valores de referência do teste eram do modelo provisório, atualize-os para casos do seu modelo.
6. Suba a API (`uv run uvicorn cuidar_delas.api.main:app`) e a UI (`uv run streamlit run ui/app.py`): o formulário já aparece com os campos novos. Para a imagem Docker, rebuild: `docker compose up -d --build`.

A saída da mama nunca diz "maligno" ou "benigno": mostra "Prioridade de investigação: alta|baixa" e a probabilidade. Mantenha os rótulos de `criar_classificador_mama`.

## Se o modelo for multiclasse ou de imagem

O contrato atual é binário e tabular. Se o modelo do Leo for diferente, estes pontos mudam:

| Ponto | O que muda |
|---|---|
| `src/cuidar_delas/ml/base.py` | `_proba` pega a coluna 1 de `predict_proba`; com mais de duas classes é preciso definir qual classe (ou combinação) é "prioridade alta" e como ficam `ResultadoClassificacao` (hoje `positivo`, `probabilidade`, `rotulo`) e o `limiar`. Para imagem, `classificar` recebe pixels em vez de `dict` de números e `validar` checa formato e tamanho do arquivo |
| Schema da API (`src/cuidar_delas/api/v1/schemas.py`, `src/cuidar_delas/api/analise.py`) | `modelo_dados` só gera campos numéricos. Imagem exige endpoint `multipart/form-data` (já há `python-multipart`, usado na transcrição em `src/cuidar_delas/api/v1/transcricao/router.py`) |
| Rótulos | Cada classe precisa de um rótulo em linguagem de apoio ("prioridade", "achado compatível"), sem diagnóstico. Revise `src/cuidar_delas/llm/prompts.py` e `src/cuidar_delas/guardrails.py` |
| SHAP | `shap.Explainer` sobre `predict_proba` tabular não serve para imagem; use Grad-CAM ou `shap.DeepExplainer`/`GradientExplainer`. Em multiclasse, escolha a classe explicada. `Fator` (feature, label, valor, contribuição) pode virar uma região da imagem |
| UI (`ui/app.py`) | Formulário gerado de `/features` vira `st.file_uploader` (imagem) e a explicação deixa de ser lista de fatores; para multiclasse, mostre a probabilidade por classe |
| Grafo (`src/cuidar_delas/grafo.py`) | Os nós não mudam; o dicionário `entrada` do estado passa a carregar a imagem (ou seu caminho). Cuide para a auditoria registrar um identificador da entrada, não os pixels |
| Auditoria (`src/cuidar_delas/auditoria.py`) | Continua gravando entradas usadas e resultado de toda análise; para imagem, grave hash e metadados |

Combine antes com o time, porque essas mudanças tocam mais do que os arquivos da tabela principal.
