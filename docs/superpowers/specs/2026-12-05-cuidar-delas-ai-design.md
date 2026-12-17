# Cuidar Delas AI: design

Data: 2026-12-05 · Status: aguardando aprovação

> **Atualização (2026-12-16):** documento histórico. O fluxo de mama descrito abaixo foi substituído pelo de diabetes gestacional (DMG); veja [`docs/modelo-dmg.md`](../../modelo-dmg.md) e o [README](../../../README.md) para o estado atual.

## Intenção

Repositório novo (`quinta_fase_FINAL/cuidar-delas-ai`) para o Tech Challenge Fase 5 (Hackathon IADT) que
**mostra a continuidade entre as fases** do curso: cada fase anterior aparece como uma camada
reconhecível dentro de uma solução de **saúde da mulher**. A `guardia-ai-entrega` continua intacta;
a equipe vai comparar as duas e escolher qual entregar. Por isso o Cuidar Delas AI precisa cumprir sozinho
todos os itens obrigatórios de `specs/requisitos.md` (exceto o vídeo, ENT08).

Cenário: **câncer de mama + SOP (síndrome dos ovários policísticos)**. Dois fluxos, cada um com ML
próprio, RAG em protocolos públicos e explicação por LLM para a profissional.

## Objetivos

- Jornada ponta a ponta demonstrável: profissional escolhe o fluxo (mama ou SOP), preenche o
  formulário, opcionalmente envia relato (texto ou áudio), vê a classificação, o que pesou (SHAP),
  a explicação da LLM com fontes citadas, o aviso de apoio à decisão, e a análise fica auditada.
- Cada fase visível:

| Fase | Origem | O que vem para o Cuidar Delas AI |
|---|---|---|
| 1 | — | Métricas além da acurácia, discussão de FN/FP (no notebook e no relatório) |
| 2 | `diagnostico-medico-api` | Modelo SOP + SHAP; estrutura FastAPI (`api/v1/<recurso>/router.py+schemas.py`, `core/`, `domain/`, `services/`); `ModelRegistry`; fábrica de provedores de LLM (OpenAI, Anthropic, Gemini, Groq, Ollama); structlog + Prometheus; CI GitHub Actions |
| 3 | `assistente-medico-langgraph` | Grafo LangGraph com guardrails (bloqueio de prescrição direta, pergunta fora de contexto); **RAG PGVector (langchain) + embeddings `bge-m3` no Ollama**; loaders de PDF com metadados de fonte e página; citação de fontes; tabela `log_auditoria` no Postgres; docker-compose com pgvector + Ollama |
| 4 | `monitoramento-medico-multimodal` | Transcrição de áudio (Azure Speech, opcional); detecção de termos críticos no relato (`TermMatcher`, YAML versionado, normalização sem acento); pseudonimização do identificador da paciente |
| 5 | novo | Os dois cenários de saúde da mulher orquestrados de ponta a ponta |

- README com seção **"Como substituir pelo modelo do Leo"** (ver abaixo).

## Não objetivos

- Terraform / deploy em nuvem (o enunciado pede só Dockerfile).
- Vídeo (YOLO, pose, quedas), NEWS2, prescrições, fusão e alertas da Fase 4: sem relação com o cenário.
- Cadastro de pacientes, agendamento, estatísticas e fine-tuning da Fase 3.
- Contexto de segurança da mulher (Maria da Penha / Ligue 180): enunciado aceita um cenário principal.
- Multiagentes.

## Anti-objetivos (falha mesmo funcionando)

- Saída que soe como diagnóstico: o fluxo mama **nunca** mostra "maligno/benigno"; mostra
  "prioridade de investigação: alta/baixa" + probabilidade. SOP mostra "achados compatíveis com SOP:
  sim/não — requer avaliação médica".
- Prescrição de medicamento na resposta da LLM.
- Análise sem registro na auditoria (inclusive rejeitadas e com erro).
- Dados reais identificáveis.
- Subir o projeto exigir passos manuais escondidos (o `docker compose up` + um comando de ingestão
  tem que bastar, documentados no README).

## Restrições

- Dados públicos: Wisconsin Diagnostic Breast Cancer (`sklearn.datasets.load_breast_cancer`) e o
  dataset PCOS da Fase 2 (Kaggle, "PCOS without infertility"; copiar o CSV usado lá ou script de download).
- Base de conhecimento: documentos públicos (INCA/MS sobre detecção precoce e rastreamento do câncer
  de mama; PCDT/protocolos e materiais públicos sobre SOP). Catálogo de fontes em
  `knowledge/metadados_fontes.json` como na Fase 3.
- LangGraph obrigatório (LangChain/LangGraph).
- Precisa rodar sem chave paga: Ollama local é o provedor padrão de LLM e de embeddings; demais
  provedores via `.env`.
- Azure Speech é opcional: sem chave, o endpoint de transcrição responde 503 explicando, e a UI
  esconde o upload de áudio.

## Abordagens consideradas

- **A. API FastAPI + Streamlit (escolhida pela equipe).** compose com `api`, `ui`, `postgres`
  (pgvector), `ollama`. Cada fase vira uma camada visível. Custo: mais código e serviços.
- B. Streamlit chamando o grafo direto. Mais simples; a Fase 2 apareceria só no modelo.
- C. Só API com Swagger como tela. Fraca para o vídeo.

## Design

### Serviços (docker-compose)

- `postgres`: `pgvector/pgvector:pg17`; scripts de init criam extensão `vector` e `log_auditoria`.
- `ollama`: `ollama/ollama`; um serviço `ollama-pull` (one-shot) baixa `bge-m3` e o modelo de chat
  padrão (`qwen2.5:3b`, leve o bastante para CPU — chamada minha, trocável no `.env`).
- `api`: FastAPI (Dockerfile próprio). Na subida carrega os dois modelos via `ModelRegistry`.
- `ui`: Streamlit, fala só com a `api` por HTTP.
- Ingestão do RAG: `docker compose run --rm api python -m cuidar_delas.rag.ingest` (idempotente: ids de
  chunk determinísticos, pula os existentes, como na Fase 3).

### Estrutura

```
cuidar-delas-ai/
├── src/cuidar_delas/
│   ├── api/v1/{mama,sop,transcricao,auditoria}/{router,schemas}.py   # Fase 2
│   ├── core/{config,logger}.py                                       # Fase 2
│   ├── ml/
│   │   ├── base.py           # interface ClassificadorClinico (ver "modelo do Leo")
│   │   ├── mama.py           # features, labels pt-BR, predict + SHAP
│   │   ├── sop.py            # idem, vindo da Fase 2
│   │   └── registry.py       # ModelRegistry (Fase 2)
│   ├── llm/                  # fábrica de provedores (Fase 2), via LangChain chat models
│   ├── rag/{loaders,vectorstore,ingest}.py   # Fase 3
│   ├── relato/{termos,termos_criticos.yaml,transcricao,pseudonimo}.py  # Fase 4
│   ├── grafo.py              # LangGraph (Fase 3)
│   ├── guardrails.py         # Fase 3
│   └── auditoria.py          # Postgres log_auditoria (Fase 3)
├── ui/app.py                 # Streamlit
├── notebooks/{01_mama_eda_modelos,02_sop_eda_modelos}.ipynb
├── scripts/{treinar_mama,treinar_sop}.py   # geram models/*.joblib + metrics.json
├── models/                   # artefatos versionados
├── knowledge/                # PDFs + metadados_fontes.json
├── database/init/*.sql
├── tests/
├── docs/{substituir-modelo-leo.md, continuidade-fases.md}
├── relatorio/                # relatório técnico (md → PDF)
├── Dockerfile, docker-compose.yml, .env.example, pyproject.toml (uv), README.md
└── .github/workflows/ci.yml  # lint + testes (Fase 2)
```

### Fluxo do grafo (LangGraph)

```
validar_entrada ──inválida──────────────────────────────┐
   │ ok                                                 │
analisar_relato (termos críticos; opcional)             │
   │                                                    │
classificar (modelo do fluxo: mama|sop)                 │
   │                                                    │
explicar_shap (top fatores, labels pt-BR)               │
   │                                                    │
recuperar_documentos (PGVector, filtro metadata tema=mama|sop, k=4)
   │                                                    │
gerar_explicacao (LLM + prompt com guardrails)          │
   │                                                    │
aplicar_guardrails (prescrição direta → reescreve/aviso)│
   │                                                    ▼
registrar_auditoria ◄────────────────────────────────────┘
```

Estado: `fluxo`, `entrada`, `relato`, `termos_criticos`, `predicao`, `probabilidade`, `fatores_shap`,
`documentos`, `explicacao`, `alertas_guardrail`, `erro`, `analise_id`.

### Modelos

- Mama: Wisconsin (30 features). Treinar ≥ 2 (Regressão Logística, Random Forest; HistGradientBoosting
  opcional). Métrica central: **recall da classe maligna** (FN = câncer não investigado). Escolha por
  validação cruzada estratificada. Saída exibida como prioridade de investigação.
- SOP: reaproveita features e mapeamentos da Fase 2 (20 campos); treina Regressão Logística (a da
  Fase 2) + Random Forest e compara. Métrica central: recall da classe SOP.
- SHAP: `TreeExplainer`/`LinearExplainer`, top 5 fatores com nome em português.

### LLM

- Provedores por `.env` (`CUIDAR_LLM_PROVIDER=ollama|openai|anthropic|gemini|groq`, `CUIDAR_LLM_MODEL`).
- Prompt: papel de apoio, nunca diagnóstico/prescrição, citar fontes como `[n]`, dizer quando falta
  informação, linguagem clara.
- Guardrail pós-geração: regex de prescrição direta da Fase 3; se disparar, marca alerta e anexa aviso.
  Disclaimer de decisão humana sempre presente.

### RAG

- PGVector do langchain, coleção `cuidar_delas_conhecimento_<modelo>`, distância cosseno, metadados JSONB
  (`tema`, `titulo`, `autor`, `ano`, `pagina`, `arquivo`).
- Chunks de 600 caracteres, sobreposição 50 (Fase 3). Embeddings `bge-m3` via Ollama.
- Busca filtrada por `tema` do fluxo; resposta da API devolve as fontes (título, ano, página, trecho).

### Relato (Fase 4)

- Texto livre ou áudio (`POST /api/v1/transcricao`, Azure Speech, opcional).
- `TermMatcher` com YAML de termos críticos do cenário (ex.: nódulo endurecido, secreção mamilar com
  sangue, retração de mamilo, ciclo ausente há meses), com severidade. Termos aparecem como alertas
  na tela e vão para o prompt.
- Identificador da paciente pseudonimizado (hash com sal do `.env`) antes de auditar.

### Auditoria

Tabela `log_auditoria` (Fase 3): `analise_id`, `acao`, `detalhe` JSONB com entradas, predição,
probabilidade, fatores SHAP, ids/títulos dos documentos, resposta da LLM, alertas de guardrail,
provedor/modelo, timestamp. Endpoint `GET /api/v1/auditoria` (últimas N) e aba na UI.

### UI (Streamlit)

Abas: **Análise** (seletor mama/SOP, formulário com exemplos pré-carregados, relato texto/áudio,
botão analisar) → resultado com faixa de aviso fixa, prioridade/probabilidade, gráfico SHAP, termos
críticos, explicação da LLM, fontes expansíveis. **Auditoria** (tabela das últimas análises).

### Como substituir pelo modelo do Leo

`docs/substituir-modelo-leo.md` + resumo no README. A troca toca só:

| Arquivo | O que o Leo faz |
|---|---|
| `notebooks/01_mama_eda_modelos.ipynb` | Substitui pelo notebook dele (EDA, modelos, métricas) |
| `data/mama/` | Coloca o dataset dele (ou script de download) |
| `models/mama.joblib` | Substitui pelo artefato dele (pipeline sklearn com `predict_proba`) |
| `models/mama_metrics.json` | Métricas dele (mesmo formato) |
| `src/cuidar_delas/ml/mama.py` | Atualiza `FEATURES` (nome, label pt-BR, tipo, faixa) e, se preciso, o explainer SHAP |
| `src/cuidar_delas/api/v1/mama/schemas.py` | Campos do request espelhando `FEATURES` |
| `ui/app.py` (formulário mama) | Gerado a partir de `FEATURES`, só muda se houver campo especial |
| `src/cuidar_delas/relato/termos_criticos.yaml` / `knowledge/` | Opcional: termos e documentos do dataset dele |

Contrato que o modelo dele precisa cumprir (`ml/base.py`): `predict_proba(df) -> array` e colunas
iguais a `FEATURES`. Teste `tests/test_ml_mama.py` valida o contrato após a troca.

## Testes

- Unitários: classificadores (contrato + valor conhecido), SHAP, termos críticos, guardrails,
  pseudonimização, prompts.
- Grafo com LLM e vectorstore falsos (`FakeListChatModel`, `DeterministicFakeEmbedding` como na Fase 3).
- API com `TestClient`; RAG/Postgres reais marcados `integration` (pulados sem banco).
- CI roda unitários + API.

## Deixado para quem constrói

- Lista exata de PDFs da base (respeitando licença/publicidade) e textos dos termos críticos.
- Hiperparâmetros e se entra HistGradientBoosting.
- Layout fino da UI.

## Decisões após a revisão do builder

- **Independente da `guardia-ai-entrega` (decisão da equipe):** nenhum código copiado de lá; tudo
  vem dos repositórios das Fases 2–4 ou é escrito novo.

- **Modelo de mama provisório é entrega completa.** Wisconsin recebe tratamento integral (notebook,
  ≥ 2 modelos, métricas, discussão FN/FP, relatório), pois o modelo do Leo pode não chegar.
  O contrato assume modelo **tabular e binário** com `predict_proba`; se o do Leo for multiclasse ou
  de imagem, o tutorial avisa que `ml/base.py`, schemas, SHAP e o rótulo de prioridade mudam junto.
- **Identificador da paciente:** campo opcional `identificador` no formulário; pseudonimizado antes
  de auditar. Sem identificador, a análise é anônima.
- **Guardrail "pergunta fora de contexto" da Fase 3 sai:** não há pergunta livre. Ficam o bloqueio de
  prescrição direta e a validação de faixa das entradas (rejeitadas são auditadas).
  Erros 422 do Pydantic também são auditados (handler de exceção grava `acao=entrada_rejeitada`).
- **Dados de SOP:** o CSV não está no repo da Fase 2 (só `pcos_model.joblib`). Script
  `scripts/baixar_sop.py` baixa via `kagglehub` (precisa de credencial Kaggle, só para treinar);
  os artefatos treinados ficam versionados em `models/`, então `docker compose up` não precisa do
  Kaggle. O CSV só é commitado se a licença do dataset permitir.
- **Latência:** API síncrona com timeout de 120 s; UI mostra spinner por etapa. Ollama é o padrão para
  rodar sem chave; para gravar o vídeo, a recomendação no README é um provedor hospedado (Groq/OpenAI)
  via `.env`, sem mudar código.

## Chamadas minhas (para a equipe conferir)

- Pasta `cuidar-delas-ai` irmã da `guardia-ai` (nome definido pela equipe).
- Wisconsin como dataset provisório de mama.
- Ollama `qwen2.5:3b` como LLM padrão; `bge-m3` para embeddings.
- Terraform fora; CI dentro.
- Azure Speech opcional.
- Saída de mama como "prioridade de investigação".
