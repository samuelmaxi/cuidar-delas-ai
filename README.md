# Cuidar Delas AI

Ferramenta de apoio à decisão clínica em saúde da mulher, feita para o Tech Challenge Fase 5 (Hackathon IADT, POSTECH).

> **Aviso:** A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e não substitui a decisão da profissional responsável.

## O problema

Profissionais de saúde da mulher precisam priorizar casos com pouco tempo e muita informação dispersa. A Cuidar Delas AI ajuda em dois fluxos:

- **Diabetes gestacional (DMG):** a partir de 15 dados da gestante (idade, IMC pré-gestacional, histórico obstétrico, pré-natal, estado civil e raça autodeclarada), indica a **prioridade de triagem** (alta ou baixa) e um escore. O escore ordena casos, não é probabilidade calibrada, e uma prioridade baixa **não dispensa a triagem universal** da gestação. Nunca fala em "tem" ou "não tem" diabetes.
- **SOP (síndrome dos ovários policísticos):** indica se os **achados são compatíveis com SOP** (sim ou não), sempre com a ressalva de que requer avaliação médica.

Em cada análise a profissional vê o que mais pesou no resultado (SHAP), uma explicação em linguagem natural com as fontes citadas (documentos públicos do Ministério da Saúde) e o aviso de apoio à decisão. O relato da paciente (texto ou áudio) é opcional e passa por detecção de termos críticos. Toda análise, inclusive as rejeitadas e as com erro, fica registrada na tabela `log_auditoria` com as entradas usadas e o resultado. O identificador da paciente é pseudonimizado (HMAC-SHA256) antes de ser gravado.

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

Serviços do Docker Compose: `postgres` (pgvector), `ollama` (LLM e embeddings locais), `ollama-pull` (baixa os modelos uma vez), `api` (FastAPI, porta 8000) e `ui` (Streamlit, porta 8501).

## Como rodar (Docker)

Requisitos: Docker com Compose. Não precisa de chave paga: o padrão é o Ollama local.

```bash
cp .env.example .env
docker compose up -d
docker compose run --rm api python -m cuidar_delas.rag.ingest
# abrir http://localhost:8501
```

- O **primeiro** `docker compose up -d` baixa cerca de 3 GB de modelos (`bge-m3` para embeddings e `qwen2.5:3b` para o texto). A API só sobe depois do download; acompanhe com `docker compose logs -f ollama-pull`. Nas próximas vezes os modelos já estão no volume `ollama_data`.
- O segundo comando indexa os PDFs de `knowledge/` no PGVector (uma vez; pode repetir sem problema).
- API e documentação interativa: `http://localhost:8000/docs`. Auditoria: `GET http://localhost:8000/api/v1/auditoria`.
- Troque `CUIDAR_PSEUDONIMO_CHAVE` no `.env` fora de ambiente de teste.
- Para usar outro provedor de LLM, ajuste `CUIDAR_LLM_PROVIDER`, `CUIDAR_LLM_MODEL` e a chave correspondente no `.env`. O que o Compose baixa no Ollama é definido à parte por `CUIDAR_OLLAMA_PULL_MODEL` (padrão `qwen2.5:3b`): com provedor hospedado, deixe o padrão ou ponha o modelo Ollama que ainda quiser. O `bge-m3` é sempre baixado, porque o RAG precisa dele.
- Para desligar: `docker compose down` (acrescente `-v` para apagar também banco e modelos).

## Como rodar sem Docker (uv)

Precisa de [uv](https://docs.astral.sh/uv/), de um Postgres com a extensão pgvector e de um Ollama com os modelos.

```bash
uv sync
docker compose up -d postgres                 # ou um Postgres seu; o DSN fica em CUIDAR_PG_DSN
ollama pull bge-m3 && ollama pull qwen2.5:3b
cp .env.example .env
uv run python -m cuidar_delas.rag.ingest
uv run uvicorn cuidar_delas.api.main:app --port 8000
uv run streamlit run ui/app.py --server.port 8501   # em outro terminal
```

Transcrição de áudio (somente WAV) é opcional e usa o Azure Speech (já incluído na imagem Docker): `uv sync --extra azure` e preencher `CUIDAR_AZURE_SPEECH_KEY` e `CUIDAR_AZURE_SPEECH_REGION`. Sem isso, o relato por texto funciona normalmente.

Testes e lint: `uv run pytest -m "not integration"` e `uv run ruff check .` (os testes marcados `integration` exigem Postgres e Ollama).

Para refazer os modelos e os dados: `uv run python scripts/baixar_dmg.py` e `uv run python scripts/treinar_dmg.py` (DMG), `uv run python scripts/baixar_sop.py` e `uv run python scripts/treinar_sop.py` (SOP) e `uv run python scripts/baixar_conhecimento.py` (PDFs). O dado do DMG é o arquivo de natalidade 2023 do CDC (cerca de 6 GB descompactado, extraído com o 7-Zip, que precisa estar instalado); o treino lê uma amostra sistemática de 1 a cada 18 linhas e leva poucos minutos. Detalhes em [`docs/modelo-dmg.md`](docs/modelo-dmg.md).

## Resultados

Métrica central: recall da classe de interesse, porque o erro mais custoso é o falso negativo (caso que deixa de ser investigado). Valores de `models/dmg_metrics.json` e `models/sop_metrics.json`; CV é validação cruzada estratificada de 5 partições no treino, teste é o conjunto separado (20%).

**Diabetes gestacional** (CDC Natality 2023, amostra de 197.221 nascimentos, 8,29% com DMG; modelo escolhido: regressão logística)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| regressao logistica (escolhido) | 0.7494 | 0.2169 | 0.7489 | 0.1270 | 0.2171 | 0.5524 |
| random forest | 0.6579 | 0.2306 | 0.6644 | 0.1389 | 0.2297 | 0.6307 |

O ROC-AUC de teste é 0,70 nos dois modelos, ou seja, o sinal dos 15 dados é modesto: o modelo ordena melhor que o acaso, mas não separa bem. Com o limiar de 0,5 (recall alto de propósito) ele sinaliza cerca de metade das gestantes e, a cada gestante com DMG sinalizada, aparecem cerca de 7 sem DMG. É uma fila de prioridade, não um teste. Por faixa, o recall vai de cerca de 13% (menos de 20 anos, ou IMC abaixo de 18,5) a cerca de 100% (40 anos ou mais, ou IMC de 40 ou mais). Detalhes e números por grupo em [`docs/modelo-dmg.md`](docs/modelo-dmg.md).

**SOP** (dataset PCOS do Kaggle, 541 pacientes; modelo escolhido: random forest)

| Modelo | Recall (CV) | F1 (CV) | Recall (teste) | Precisão (teste) | F1 (teste) | Acurácia (teste) |
|---|---|---|---|---|---|---|
| regressao logistica | 0.8229 | 0.8360 | 0.8611 | 0.8611 | 0.8611 | 0.9083 |
| random forest (escolhido) | 0.8372 | 0.8459 | 0.8333 | 0.8824 | 0.8571 | 0.9083 |

Matrizes de confusão e importância global do SHAP: `models/figures/`.

## Vídeo de demonstração

A demonstração roda com LLM local, que é lento. Para gravar o vídeo sem espera, use um provedor hospedado: por exemplo Groq (`CUIDAR_LLM_PROVIDER=groq`, `CUIDAR_LLM_MODEL=llama-3.3-70b-versatile`, `GROQ_API_KEY` no `.env`) ou OpenAI (`gpt-4o-mini`). O RAG continua usando o `bge-m3` local. Só a chave do provedor escolhido é necessária, e dados de exemplo são públicos ou sintéticos.

## Documentação

- [`docs/modelo-dmg.md`](docs/modelo-dmg.md): origem do modelo de DMG, o que o código espera dele, limites e como trocá-lo por outro.
- [`docs/continuidade-fases.md`](docs/continuidade-fases.md): de onde veio cada parte e onde está agora.
- [`docs/grafo.md`](docs/grafo.md): desenho do grafo LangGraph.
- [`knowledge/FONTES.md`](knowledge/FONTES.md): documentos da base de conhecimento e suas licenças.
- [`data/dmg/README.md`](data/dmg/README.md): origem, licença e uso do dado de natalidade do CDC.
- [`data/sop/README.md`](data/sop/README.md): origem e licença do dataset de SOP.
- `docs/superpowers/`: design e plano de implementação.

## Licenças

- **Código:** ainda não há licença definida; decisão pendente do grupo.
- **Dataset de SOP:** CC BY-NC-SA 4.0 (uso não comercial), detalhes em [`data/sop/README.md`](data/sop/README.md).
- **Atribuição e uso:** `data/sop/pcos.csv` permanece sob CC BY-NC-SA 4.0 (atribuição, uso não comercial, compartilha igual) e o PDF "Protocolos da Atenção Básica: saúde das mulheres" (MS/Sírio-Libanês, 2016) também é CC BY-NC-SA 4.0.
- **Dado de DMG (CDC Natality 2023):** arquivo de uso público do CDC/NCHS, baixado por `scripts/baixar_dmg.py` e **não versionado** (fica em `data/dmg/`, ignorado pelo git); detalhes em [`data/dmg/README.md`](data/dmg/README.md).
- **Base de conhecimento (PDFs do Ministério da Saúde):** publicações oficiais de acesso público, com a licença declarada de cada uma em [`knowledge/FONTES.md`](knowledge/FONTES.md). O documento da OPAS sobre DMG ficou de fora porque declara "todos os direitos reservados".

## Limitações

- O modelo de DMG tem **poder preditivo modesto** (ROC-AUC 0,70): no conjunto de teste pega cerca de 75% dos casos, deixa passar cerca de 25% e, para cada caso certo, sinaliza cerca de 7 gestantes sem DMG. Serve para ordenar a fila, nunca para dispensar a triagem universal. O recall depende muito da idade e do IMC (cerca de 13% abaixo de 20 anos).
- O modelo usa **raça autodeclarada** porque a certidão de nascimento americana a registra e ela carrega risco populacional (a asiática pesa mais). É um marcador estatístico, não uma causa, e o texto da explicação avisa isso.
- Os dados são **dos EUA, de 2023**. Há viés de detecção (quem não fez pré-natal tem DMG registrado menos vezes: 2,9% contra 8,4%) e a população brasileira pode ser outra. O notebook de estudo e o script reproduzem a mesma amostra, mas as frases de "Leitura" de algumas seções do notebook ainda citam números de uma execução anterior.
- O RAG de DMG usa dois documentos **gerais** do Ministério da Saúde (gestação de alto risco e saúde das mulheres); a busca escolhe os trechos de diabetes. A recuperação ponta a ponta com o `bge-m3` real não foi repetida para DMG nesta troca de modelo: rode a ingestão e confira as fontes citadas.
- A detecção de termos críticos **não trata negação**: "nega dor" e "refere dor" acendem o mesmo termo.
- O LLM local (Ollama) é lento em máquina sem GPU, e modelos pequenos explicam pior que os hospedados. O timeout padrão é de 120 s.
- O RAG cobre apenas documentos públicos em português sobre gestação de alto risco (DMG) e SOP; perguntas fora desse escopo ficam sem fontes.
- A transcrição de áudio (WAV) depende do Azure Speech e é opcional.
- O relato é guardado em texto bruto na auditoria e exposto pelo endpoint de auditoria sem autenticação; na demonstração usar apenas dados sintéticos; em produção seriam necessários autenticação e mascaramento (LGPD).
- Modelos treinados em datasets públicos pequenos não foram validados clinicamente e não generalizam para a população real.
