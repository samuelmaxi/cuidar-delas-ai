# Continuidade entre as fases

O Cuidar Delas AI reaproveita o que cada fase do curso entregou e coloca tudo num cenário de saúde da mulher (diabetes gestacional e SOP). A coluna "Origem" cita os arquivos dos repositórios das fases anteriores; a coluna "Aqui" mostra onde a ideia vive neste repositório. Nenhum código foi copiado de outro projeto do grupo: o que veio foi reescrito para o cenário.

## Fase 1: métricas e erros

| O que veio | Origem | Aqui |
|---|---|---|
| Métricas além da acurácia (recall, precisão, F1) e a discussão de falso negativo contra falso positivo | Relatório e notebooks da Fase 1 | `notebooks/01_dmg_eda_modelos.ipynb`, `notebooks/02_sop_eda_modelos.ipynb`, `models/dmg_metrics.json`, `models/sop_metrics.json` |

## Fase 2: ML, SHAP e API

| O que veio | Origem (`diagnostico-medico-api/src/app/`) | Aqui |
|---|---|---|
| Definição das variáveis clínicas com faixa e tipo | `domain/features.py` | `src/cuidar_delas/ml/base.py` (`Feature`), `src/cuidar_delas/ml/dmg.py`, `src/cuidar_delas/ml/sop.py` |
| Carga do modelo treinado em joblib, uma vez | `infrastructure/model_registry.py` | `src/cuidar_delas/ml/registry.py` |
| Modelo da SOP e explicação SHAP | notebooks e `domain/` da Fase 2 | `scripts/treinar_sop.py`, `src/cuidar_delas/ml/sop.py`, `src/cuidar_delas/ml/base.py` (SHAP local) |
| Fábrica de provedores de LLM (OpenAI, Anthropic, Gemini, Groq, Ollama) com fallback | `infrastructure/llm/factory.py` | `src/cuidar_delas/llm/fabrica.py` |
| Logs estruturados | `core/logger.py` | `src/cuidar_delas/core/logger.py` |
| Métricas Prometheus (`/metrics`) | `monitoring/` | `src/cuidar_delas/api/main.py` |
| Estrutura FastAPI por versão e recurso | `api/v1/<recurso>/` | `src/cuidar_delas/api/v1/` (`dmg/`, `sop/`, `transcricao/`, `auditoria/`) |
| CI no GitHub Actions | `.github/workflows` da Fase 2 | `.github/workflows/ci.yml` |

## Fase 3: LangGraph, RAG e auditoria

| O que veio | Origem (`assistente-medico-langgraph/`) | Aqui |
|---|---|---|
| Vector store PGVector | `src/db/vectorstore.py` | `src/cuidar_delas/rag/vectorstore.py` |
| Embeddings `bge-m3` no Ollama | `src/db/embeddings.py` | `src/cuidar_delas/rag/vectorstore.py` (`obter_embeddings`) |
| Loaders de PDF com fonte e página, ingestão | `database/conhecimento/loaders.py`, `ingestao_conhecimento.py` | `src/cuidar_delas/rag/loaders.py`, `src/cuidar_delas/rag/ingest.py` |
| Bloqueio de prescrição direta | `main.py` (`_PADROES_PRESCRICAO_DIRETA`) | `src/cuidar_delas/guardrails.py` |
| Citação de fontes na resposta | `main.py` (`_formatar_fontes_para_mensagem`) | `src/cuidar_delas/rag/vectorstore.py` (`fonte_resumo`), `src/cuidar_delas/grafo.py` |
| Grafo LangGraph | `main.py` | `src/cuidar_delas/grafo.py`, desenho em `docs/grafo.md` |
| Tabela `log_auditoria` | `database/scripts/postgres/12_log_auditoria.table.sql` | `database/init/01_log_auditoria.sql`, `src/cuidar_delas/auditoria.py` |
| Docker Compose com pgvector e Ollama | `docker-compose.yml` | `docker-compose.yml`, `Dockerfile` |

## Fase 4: relato, termos críticos e pseudonimização

| O que veio | Origem (`monitoramento-medico-multimodal/`) | Aqui |
|---|---|---|
| Normalização de texto sem acento | `audio/text/normalize.py` | `src/cuidar_delas/relato/normalizar.py` |
| Detecção de termos críticos em YAML versionado | `audio/text/terms.py` | `src/cuidar_delas/relato/termos.py`, `src/cuidar_delas/relato/termos_criticos.yaml` |
| Pseudonimização do identificador da paciente | `contratos/pseudonimizacao.py` | `src/cuidar_delas/relato/pseudonimo.py` |
| Transcrição de áudio (Azure Speech, opcional) | `app/routers/transcription.py` | `src/cuidar_delas/relato/transcricao.py`, `src/cuidar_delas/api/v1/transcricao/router.py` |

## Fase 5: o que é novo

- Dois fluxos de saúde da mulher ponta a ponta (diabetes gestacional e SOP) no mesmo grafo: `src/cuidar_delas/grafo.py`.
- Interface para a profissional: `ui/app.py`, `ui/cliente.py`.
- Saída em linguagem de apoio, sem diagnóstico: "Prioridade de triagem de diabetes gestacional" no DMG e "Achados compatíveis com SOP" na SOP, com aviso fixo (`src/cuidar_delas/guardrails.py`).
- Base de conhecimento pública em português: `knowledge/` e `knowledge/FONTES.md`.
- Execução com um comando: `docker-compose.yml`.
- Modelo de DMG vindo do estudo do Leo (CDC Natality 2023), com o guia de como trocá-lo por outro: `docs/modelo-dmg.md`.
