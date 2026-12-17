# Cuidar Delas AI

Ferramenta de apoio à decisão clínica em saúde da mulher, feita para o Tech Challenge Fase 5 (Hackathon IADT, POSTECH).

> **Aviso:** A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e não substitui a decisão da profissional responsável.

## O problema

Profissionais de saúde da mulher precisam priorizar casos com pouco tempo e muita informação dispersa. A Cuidar Delas AI ajuda em dois fluxos:

- **Mama:** a partir de medidas de exame, indica a **prioridade de investigação** (alta ou baixa) e a probabilidade. Nunca fala em "maligno" ou "benigno".
- **SOP (síndrome dos ovários policísticos):** indica se os **achados são compatíveis com SOP** (sim ou não), sempre com a ressalva de que requer avaliação médica.

Em cada análise a profissional vê o que mais pesou no resultado (SHAP), uma explicação em linguagem natural com as fontes citadas (protocolos públicos do INCA e do Ministério da Saúde) e o aviso de apoio à decisão. O relato da paciente (texto ou áudio) é opcional e passa por detecção de termos críticos. Toda análise, inclusive as rejeitadas e as com erro, fica registrada na tabela `log_auditoria` com as entradas usadas e o resultado. O identificador da paciente é pseudonimizado (HMAC-SHA256) antes de ser gravado.

Regras do projeto: a IA apoia a profissional e não decide; sem diagnóstico definitivo, sem prescrição de medicamento, sem decisão automática de segurança; só dados públicos, anonimizados ou sintéticos.

## Continuidade das fases

| Fase | Origem | O que vem para o Cuidar Delas AI |
|---|---|---|
| 1 | n/a | Métricas além da acurácia, discussão de falso negativo e falso positivo (notebooks) |
| 2 | `diagnostico-medico-api` | Modelo da SOP com SHAP; estrutura FastAPI por versão e recurso; registro de modelos; fábrica de provedores de LLM (OpenAI, Anthropic, Gemini, Groq, Ollama); structlog e Prometheus; CI no GitHub Actions |
| 3 | `assistente-medico-langgraph` | Grafo LangGraph com guardrails (bloqueio de prescrição direta); RAG com PGVector e embeddings `bge-m3` no Ollama; loaders de PDF com fonte e página; citação de fontes; tabela `log_auditoria`; Docker Compose com pgvector e Ollama |
| 4 | `monitoramento-medico-multimodal` | Transcrição de áudio (Azure Speech, opcional); termos críticos no relato (YAML versionado, texto normalizado sem acento); pseudonimização do identificador da paciente |
| 5 | novo | Os dois cenários de saúde da mulher orquestrados de ponta a ponta, com interface para a profissional |

Detalhe arquivo a arquivo em [`docs/continuidade-fases.md`](docs/continuidade-fases.md).

## Arquitetura

Fluxo da análise (grafo LangGraph, gerado a partir do código; ver também [`docs/grafo.md`](docs/grafo.md)):

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	validar_entrada(validar_entrada)
	analisar_relato(analisar_relato)
	classificar(classificar)
	explicar_shap(explicar_shap)
	recuperar_documentos(recuperar_documentos)
	gerar_explicacao(gerar_explicacao)
	aplicar_guardrails(aplicar_guardrails)
	registrar_auditoria(registrar_auditoria)
	__end__([<p>__end__</p>]):::last
	__start__ --> validar_entrada;
	analisar_relato --> classificar;
	aplicar_guardrails --> registrar_auditoria;
	classificar --> explicar_shap;
	explicar_shap --> recuperar_documentos;
	gerar_explicacao --> aplicar_guardrails;
	recuperar_documentos --> gerar_explicacao;
	validar_entrada -.-> analisar_relato;
	validar_entrada -.-> registrar_auditoria;
	registrar_auditoria --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Serviços do Docker Compose: `postgres` (pgvector), `ollama` (embeddings locais do RAG), `ollama-pull` (baixa o `bge-m3` uma vez), `api` (FastAPI, porta 8000) e `ui` (Streamlit, porta 8501). A explicação em linguagem natural é gerada pelo **Groq**, um serviço externo chamado pelo nó `gerar_explicacao`.

## Como rodar (Docker)

Requisitos: Docker com Compose e uma chave do [Groq](https://console.groq.com/keys).

```bash
cp .env.example .env
# preencher GROQ_API_KEY no .env (sem ela a API não sobe)
docker compose up -d
docker compose run --rm api python -m cuidar_delas.rag.ingest
# abrir http://localhost:8501
```

- O **primeiro** `docker compose up -d` baixa o modelo de embeddings `bge-m3`. A API só sobe depois do download; acompanhe com `docker compose logs -f ollama-pull`. Nas próximas vezes o modelo já está no volume `ollama_data`.
- O segundo comando indexa os PDFs de `knowledge/` no PGVector (uma vez; pode repetir sem problema).
- API e documentação interativa: `http://localhost:8000/docs`. Auditoria: `GET http://localhost:8000/api/v1/auditoria`.
- Troque `CUIDAR_PSEUDONIMO_CHAVE` no `.env` fora de ambiente de teste.
- Para usar outro provedor de LLM, ajuste `CUIDAR_LLM_PROVIDER`, `CUIDAR_LLM_MODEL` e a chave correspondente no `.env`. Para voltar ao LLM local: `CUIDAR_LLM_PROVIDER=ollama`, `CUIDAR_LLM_MODEL=qwen2.5:3b`, `CUIDAR_LLM_TIMEOUT=120` e, com o Compose no ar, `docker compose exec ollama ollama pull qwen2.5:3b`. O `bge-m3` é sempre necessário, porque o Groq não oferece embeddings.
- Para desligar: `docker compose down` (acrescente `-v` para apagar também banco e modelos).

## Como rodar sem Docker (uv)

Precisa de [uv](https://docs.astral.sh/uv/), de um Postgres com a extensão pgvector e de um Ollama com o `bge-m3` e de uma chave do Groq.

```bash
uv sync
docker compose up -d postgres                 # ou um Postgres seu; o DSN fica em CUIDAR_PG_DSN
ollama pull bge-m3
cp .env.example .env                          # preencher GROQ_API_KEY
uv run python -m cuidar_delas.rag.ingest
uv run uvicorn cuidar_delas.api.main:app --port 8000
uv run streamlit run ui/app.py --server.port 8501   # em outro terminal
```

Transcrição de áudio (somente WAV) é opcional e usa o Azure Speech (já incluído na imagem Docker): `uv sync --extra azure` e preencher `CUIDAR_AZURE_SPEECH_KEY` e `CUIDAR_AZURE_SPEECH_REGION`. Sem isso, o relato por texto funciona normalmente.

Testes e lint: `uv run pytest -m "not integration"` e `uv run ruff check .` (os testes marcados `integration` exigem Postgres).

Para refazer os modelos e os dados: `uv run python scripts/treinar_mama.py`, `uv run python scripts/baixar_sop.py`, `uv run python scripts/treinar_sop.py` e `uv run python scripts/baixar_conhecimento.py`.

## Resultados

Métrica central: recall da classe de interesse, porque o erro mais custoso é o falso negativo (caso que deixa de ser investigado). Valores de `models/mama_metrics.json` e `models/sop_metrics.json`; CV é validação cruzada estratificada de 5 partições no treino, teste é o conjunto separado (20%).

**Mama** (Breast Cancer Wisconsin, 10 atributos "mean"; modelo escolhido: random forest)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| regressao logistica | 0.8941 | 0.9184 | 0.9286 | 0.8864 | 0.9070 | 0.9298 |
| random forest (escolhido) | 0.9235 | 0.9260 | 0.9286 | 0.9070 | 0.9176 | 0.9386 |

**SOP** (dataset PCOS do Kaggle, 541 pacientes; modelo escolhido: random forest)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| regressao logistica | 0.8229 | 0.8360 | 0.8611 | 0.8611 | 0.8611 | 0.9083 |
| random forest (escolhido) | 0.8372 | 0.8459 | 0.8333 | 0.8824 | 0.8571 | 0.9083 |

Matrizes de confusão e importância global do SHAP: `models/figures/`.

## Vídeo de demonstração

A explicação vem do Groq (`openai/gpt-oss-120b`), então não é preciso esperar um LLM local. O RAG continua usando o `bge-m3` no Ollama. Use apenas dados públicos ou sintéticos.

## Documentação

- [`docs/substituir-modelo-leo.md`](docs/substituir-modelo-leo.md): como trocar o modelo provisório de mama pelo do Leo.
- [`docs/continuidade-fases.md`](docs/continuidade-fases.md): de onde veio cada parte e onde está agora.
- [`docs/grafo.md`](docs/grafo.md): desenho do grafo LangGraph.
- [`knowledge/FONTES.md`](knowledge/FONTES.md): documentos da base de conhecimento e suas licenças.
- [`data/sop/README.md`](data/sop/README.md): origem e licença do dataset de SOP.
- `docs/superpowers/`: design e plano de implementação.

## Licenças

- **Código:** ainda não há licença definida; decisão pendente do grupo.
- **Dataset de SOP:** CC BY-NC-SA 4.0 (uso não comercial), detalhes em [`data/sop/README.md`](data/sop/README.md).
- **Atribuição e uso:** `data/sop/pcos.csv` permanece sob CC BY-NC-SA 4.0 (atribuição, uso não comercial, compartilha igual) e os PDFs do INCA também são CC BY-NC-SA 4.0.
- **Base de conhecimento (PDFs do INCA e do Ministério da Saúde):** publicações oficiais de acesso público, com a licença declarada de cada uma em [`knowledge/FONTES.md`](knowledge/FONTES.md).
- **Breast Cancer Wisconsin:** distribuído com o scikit-learn, sem arquivo próprio no repositório.

## Limitações

- O modelo de mama é **provisório**: Random Forest no dataset Wisconsin, que é pequeno, tabular e de medidas já extraídas de imagens. Será substituído pelo modelo do Leo ([tutorial](docs/substituir-modelo-leo.md)).
- A detecção de termos críticos **não trata negação**: "nega dor" e "refere dor" acendem o mesmo termo.
- A explicação depende de um serviço externo (Groq): sem internet, com o limite de uso atingido ou com o serviço fora do ar, a análise segue só com o resultado do modelo, o SHAP e as fontes.
- O relato, as medidas que mais pesaram e os trechos de protocolo são enviados ao Groq. O identificador da paciente não é enviado, mas nomes ou documentos escritos no próprio relato seriam: use apenas dados sintéticos (LGPD).
- O RAG cobre apenas documentos públicos em português sobre rastreamento de mama e SOP; perguntas fora desse escopo ficam sem fontes.
- A transcrição de áudio (WAV) depende do Azure Speech e é opcional.
- O relato é guardado em texto bruto na auditoria e exposto pelo endpoint de auditoria sem autenticação; na demonstração usar apenas dados sintéticos; em produção seriam necessários autenticação e mascaramento (LGPD).
- Modelos treinados em datasets públicos pequenos não foram validados clinicamente e não generalizam para a população real.
