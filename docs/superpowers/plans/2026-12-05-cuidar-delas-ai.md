# Cuidar Delas AI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Criar o repositório `cuidar-delas-ai` (Fase 5) com dois fluxos de saúde da mulher (câncer de mama e SOP) que juntam ML + SHAP (Fase 2), LangGraph + RAG pgvector (Fase 3) e relato com termos críticos (Fase 4), servidos por FastAPI + Streamlit.

**Architecture:** Um grafo LangGraph por análise (validar → relato → classificar → SHAP → RAG → LLM → guardrail → auditoria), exposto por FastAPI; o Streamlit só chama a API. Postgres/pgvector guarda vetores e auditoria; Ollama serve embeddings `bge-m3` e o LLM padrão.

**Tech Stack:** Python 3.12, uv, scikit-learn, shap, langgraph, langchain (`init_chat_model`, `langchain-postgres` PGVector, `langchain-ollama`), FastAPI, pydantic-settings, structlog, prometheus-fastapi-instrumentator, psycopg 3, Streamlit, pytest, ruff, Docker Compose.

**Spec:** `guardia-ai/docs/superpowers/specs/2026-12-05-cuidar-delas-ai-design.md` (copiado para `cuidar-delas-ai/docs/superpowers/specs/` na Task 1).

**Origem do código (ler antes de portar):** `R=/home/samuel/Documentos/pos_graduacao/quinta_fase_FINAL/reposiorios_outros_modulos`
- Fase 2: `$R/diagnostico-medico-api/src/app/` (domain/features.py, infrastructure/model_registry.py, infrastructure/llm/factory.py, core/logger.py, monitoring/)
- Fase 3: `$R/assistente-medico-langgraph/` (src/db/vectorstore.py, src/db/embeddings.py, database/conhecimento/loaders.py + ingestao_conhecimento.py, main.py: `_PADROES_PRESCRICAO_DIRETA`, `_formatar_fontes_para_mensagem`, database/scripts/postgres/12_log_auditoria.table.sql)
- Fase 4: `$R/monitoramento-medico-multimodal/` (audio/text/normalize.py, audio/text/terms.py, contratos/pseudonimizacao.py, app/routers/transcription.py)

## Global Constraints

- Repositório em `/home/samuel/Documentos/pos_graduacao/quinta_fase_FINAL/cuidar-delas-ai`, pacote `src/cuidar_delas`, variáveis de ambiente com prefixo `CUIDAR_`.
- **Independente da `guardia-ai-entrega`: nenhum código copiado de lá.**
- Mama nunca exibe "maligno/benigno": exibe "Prioridade de investigação: alta|baixa" + probabilidade. SOP exibe "Achados compatíveis com SOP: sim|não — requer avaliação médica".
- Disclaimer sempre presente na resposta e na UI: `"A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e não substitui a decisão da profissional responsável."`
- Toda análise (ok, rejeitada, erro, 422) grava uma linha em `log_auditoria`.
- Padrões: LLM `ollama` / `qwen2.5:3b`; embeddings `bge-m3`; chunk 600, overlap 50; k=4; coleção `cuidar_delas_conhecimento_<modelo>`; distância cosseno; timeout LLM 120 s.
- Dados públicos apenas; identificador da paciente pseudonimizado (HMAC-SHA256, chave `CUIDAR_PSEUDONIMO_CHAVE`) antes de auditar.
- Commits sem assinatura de IA além da linha `Co-Authored-By` padrão; mensagens em português no formato `tipo: descrição`.
- Textos voltados ao usuário em português do Brasil.

## Review Focus

1. **Ollama/LLM fora do ar ou timeout** → a análise ainda devolve predição + SHAP + fontes, `explicacao` = mensagem de indisponibilidade, `erro` preenchido, auditada com `acao="analise_erro_llm"`. Teste na Task 8.
2. **Coleção RAG vazia (ingestão não rodou) ou Postgres indisponível para vetores** → `documentos=[]`, prompt diz que não há fontes, resposta avisa "sem fontes consultadas"; nada quebra. Teste na Task 8.
3. **Entrada fora de faixa / campo faltando** → API 422 auditado (`acao="entrada_rejeitada"`); grafo com entrada inválida vai direto para auditoria. Testes nas Tasks 8 e 9.
4. **Relato com acentos, maiúsculas ou variações** ("NÓDULO", "nodulo endurecido") → termo detectado; relato vazio → lista vazia. Teste na Task 4.
5. **LLM devolve prescrição** ("tomar 500 mg de metformina") → `alertas_guardrail` não vazio e aviso anexado à explicação. Teste na Task 5.

---

### Task 1: Esqueleto do repositório

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `.gitignore`, `.env.example`, `src/cuidar_delas/__init__.py`, `src/cuidar_delas/core/config.py`, `src/cuidar_delas/core/logger.py`, `.github/workflows/ci.yml`, `README.md` (esqueleto), `docs/superpowers/specs/2026-12-05-cuidar-delas-ai-design.md`, `docs/superpowers/plans/2026-12-05-cuidar-delas-ai.md` (cópias)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `cuidar_delas.core.config.Settings` (pydantic-settings, `env_prefix="CUIDAR_"`) com campos `llm_provider: str = "ollama"`, `llm_model: str = "qwen2.5:3b"`, `llm_fallback_providers: str = ""`, `llm_timeout: int = 120`, `ollama_base_url: str = "http://localhost:11434"`, `embedding_model: str = "bge-m3"`, `pg_dsn: str = "postgresql://cuidar:cuidar_dev@localhost:5434/cuidar_delas"`, `pseudonimo_chave: str = "troque-me"`, `models_dir: Path = Path("models")`, `knowledge_dir: Path = Path("knowledge")`, `azure_speech_key: str = ""`, `azure_speech_region: str = ""`, `api_url: str = "http://localhost:8000"`; `get_settings() -> Settings` (lru_cache). `cuidar_delas.core.logger.configurar_logs() -> None` (structlog JSON, portar da Fase 2).

- [ ] **Step 1:** `mkdir cuidar-delas-ai && cd cuidar-delas-ai && git init -b main && uv init --package --name cuidar-delas` e adicionar dependências do Tech Stack (dev: pytest, ruff, httpx). Copiar spec e este plano para `docs/superpowers/`.
- [ ] **Step 2: Teste**

```python
def test_padroes(monkeypatch):
    monkeypatch.delenv("CUIDAR_LLM_PROVIDER", raising=False)
    s = Settings()
    assert s.llm_provider == "ollama" and s.llm_model == "qwen2.5:3b"
    assert s.embedding_model == "bge-m3" and s.llm_timeout == 120

def test_env_sobrescreve(monkeypatch):
    monkeypatch.setenv("CUIDAR_LLM_PROVIDER", "groq")
    assert Settings().llm_provider == "groq"
```

- [ ] **Step 3:** `uv run pytest tests/test_config.py -v` → FAIL (import). Implementar `config.py`, `logger.py`. Rodar → PASS.
- [ ] **Step 4:** `.env.example` com todas as variáveis acima + `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY` vazias e comentário dizendo que só a do provedor escolhido é necessária. `ci.yml`: `uv sync` → `uv run ruff check .` → `uv run pytest -m "not integration"`. Registrar marker `integration` no `pyproject.toml`.
- [ ] **Step 5:** Commit `chore: esqueleto do repositório cuidar-delas-ai`.

---

### Task 2: Contrato de classificador + modelo de mama (Wisconsin)

**Files:**
- Create: `src/cuidar_delas/ml/base.py`, `src/cuidar_delas/ml/mama.py`, `src/cuidar_delas/ml/registry.py`, `scripts/treinar_mama.py`, `notebooks/01_mama_eda_modelos.ipynb`, `models/mama.joblib`, `models/mama_metrics.json`, `models/figures/mama_*.png`
- Test: `tests/test_ml_mama.py`

**Interfaces:**
- Produces (em `base.py`):
  - `@dataclass(frozen=True) class Feature: nome: str; label: str; minimo: float; maximo: float; tipo: Literal["float","int","bool"] = "float"`
  - `@dataclass class Fator: feature: str; label: str; valor: float; contribuicao: float`
  - `@dataclass class ResultadoClassificacao: positivo: bool; probabilidade: float; rotulo: str; fatores: list[Fator]` (`fatores` = top 5 por |contribuicao|, decrescente)
  - `class ClassificadorClinico(Protocol)`: `fluxo: str`; `features: tuple[Feature, ...]`; `validar(entrada: dict) -> list[str]` (mensagens de erro, vazio = ok); `classificar(entrada: dict) -> ResultadoClassificacao`.
  - `class ClassificadorSklearn` (implementação base): `__init__(fluxo, features, caminho_modelo, rotulo_positivo, rotulo_negativo, limiar=0.5)`; carrega `joblib` (dict `{"modelo": pipeline, "fundo_shap": DataFrame}`), monta `shap.Explainer(modelo.predict_proba, fundo)` preguiçosamente; `validar` checa campo ausente, não numérico e fora de `[minimo, maximo]`.
- Produces (em `mama.py`): `FEATURES_MAMA: tuple[Feature, ...]` (as 10 features "mean" do Wisconsin: `mean radius`…`mean fractal dimension`, nomes snake_case `raio_medio`, `textura_media`, `perimetro_medio`, `area_media`, `suavidade_media`, `compacidade_media`, `concavidade_media`, `pontos_concavos_medios`, `simetria_media`, `dimensao_fractal_media`; faixas = [min*0.5, max*1.5] do dataset, arredondadas), `criar_classificador_mama(models_dir: Path) -> ClassificadorSklearn` com `rotulo_positivo="Prioridade de investigação: alta"`, `rotulo_negativo="Prioridade de investigação: baixa"`, `EXEMPLOS_MAMA: dict[str, dict]` (dois casos do dataset: `"prioridade_alta"`, `"prioridade_baixa"`).
- Produces (em `registry.py`): `get_classificador(fluxo: Literal["mama","sop"]) -> ClassificadorClinico` (lru_cache).

Decisões: alvo positivo = maligno (no Wisconsin `target==0` → inverter para `1=maligno`). Só as 10 features "mean", para o formulário ser preenchível. Modelos: Regressão Logística (StandardScaler) e Random Forest (`n_estimators=300, class_weight="balanced", random_state=42`); escolha por **recall da classe maligna** em CV estratificada 5-fold; split 80/20 estratificado `random_state=42`. `mama_metrics.json`: `{"vencedor": str, "metrica_central": "recall_maligno", "modelos": {nome: {"cv_recall": f, "cv_f1": f, "teste_recall": f, "teste_precisao": f, "teste_f1": f, "teste_acuracia": f}}}`.

- [ ] **Step 1: Testes**

```python
def test_contrato_features_batem_com_modelo():
    c = criar_classificador_mama(Path("models"))
    assert [f.nome for f in c.features] == list(c._modelo.feature_names_in_)

def test_exemplo_alto_tem_prioridade_alta():
    r = get_classificador("mama").classificar(EXEMPLOS_MAMA["prioridade_alta"])
    assert r.positivo and r.rotulo == "Prioridade de investigação: alta"
    assert 0.5 <= r.probabilidade <= 1 and len(r.fatores) == 5

def test_rotulo_nunca_diz_maligno():
    for ex in EXEMPLOS_MAMA.values():
        r = get_classificador("mama").classificar(ex)
        assert "malign" not in r.rotulo.lower() and "benign" not in r.rotulo.lower()

def test_validar_fora_de_faixa_e_ausente():
    c = get_classificador("mama"); e = dict(EXEMPLOS_MAMA["prioridade_baixa"])
    e["raio_medio"] = -1; del e["area_media"]
    erros = c.validar(e)
    assert any("raio_medio" in m for m in erros) and any("area_media" in m for m in erros)

def test_metricas_registram_recall():
    m = json.loads(Path("models/mama_metrics.json").read_text())
    assert m["metrica_central"] == "recall_maligno" and len(m["modelos"]) >= 2
```

- [ ] **Step 2:** Rodar → FAIL. Implementar `base.py`, `mama.py`, `registry.py` (registry só com mama por enquanto; `"sop"` levanta `KeyError` até a Task 3), `scripts/treinar_mama.py` (treina, compara, salva joblib + metrics + matrizes de confusão + SHAP global). `uv run python scripts/treinar_mama.py` → gera `models/`.
- [ ] **Step 3:** Notebook `01_mama_eda_modelos.ipynb`: EDA (classes, distribuições, correlação), pré-processamento, os dois modelos, tabela de métricas, **parágrafo de FN vs FP** (FN = câncer não investigado → recall maligno é a métrica central), SHAP global e local. Pode importar funções de `scripts/treinar_mama.py`. Executar com `uv run jupyter nbconvert --execute --inplace`.
- [ ] **Step 4:** `uv run pytest tests/test_ml_mama.py -v` → PASS. Commit `feat: classificador de prioridade de investigação de mama com SHAP`.

---

### Task 3: Modelo de SOP (da Fase 2)

**Files:**
- Create: `src/cuidar_delas/ml/sop.py`, `scripts/baixar_sop.py`, `scripts/treinar_sop.py`, `notebooks/02_sop_eda_modelos.ipynb`, `models/sop.joblib`, `models/sop_metrics.json`, `data/sop/README.md`
- Modify: `src/cuidar_delas/ml/registry.py` (registrar `"sop"`)
- Test: `tests/test_ml_sop.py`

**Interfaces:**
- Consumes: `Feature`, `ClassificadorSklearn`, `ResultadoClassificacao` (Task 2).
- Produces: `FEATURES_SOP` (as 20 de `FEATURE_COLUMN_MAP` da Fase 2, nomes snake_case iguais aos de lá, labels de `FEATURE_LABELS` sem o prefixo `num__`; campos Y/N com `tipo="bool"`); `COLUNAS_CSV_SOP: dict[str,str]` (= `FEATURE_COLUMN_MAP`); `criar_classificador_sop(models_dir) -> ClassificadorSklearn` com rótulos `"Achados compatíveis com SOP: sim — requer avaliação médica"` / `"Achados compatíveis com SOP: não — requer avaliação médica"`; `EXEMPLOS_SOP` com `"compativel"` e `"nao_compativel"`.

Decisões: `baixar_sop.py` usa `kagglehub.dataset_download("prasoonkottarathil/polycystic-ovary-syndrome-pcos")` e copia o CSV para `data/sop/` (gitignored, a menos que a licença permita; registrar a licença no `data/sop/README.md`). Alvo `PCOS (Y/N)`. Limpeza: coerção numérica, imputação pela mediana dentro do pipeline. Modelos: Regressão Logística (a da Fase 2, agora em pipeline com scaler) + Random Forest; escolha por recall da classe SOP em CV 5-fold. Artefatos versionados para que o runtime não precise do Kaggle.

- [ ] **Step 1: Testes** — os mesmos 5 da Task 2 adaptados (`EXEMPLOS_SOP`, `metrica_central == "recall_sop"`, rótulo contém "requer avaliação médica", campo bool aceita 0/1 e rejeita 2).
- [ ] **Step 2:** FAIL → implementar, baixar, treinar, PASS.
- [ ] **Step 3:** Notebook `02_sop_eda_modelos.ipynb` com o mesmo roteiro da Task 2, citando que a Regressão Logística vem da Fase 2.
- [ ] **Step 4:** Commit `feat: classificador de SOP reaproveitando features da Fase 2`.

---

### Task 4: Relato (Fase 4): termos críticos, pseudonimização, transcrição

**Files:**
- Create: `src/cuidar_delas/relato/normalizar.py` (portar `normalize`, `contains_phrase` da Fase 4), `src/cuidar_delas/relato/termos.py`, `src/cuidar_delas/relato/termos_criticos.yaml`, `src/cuidar_delas/relato/pseudonimo.py`, `src/cuidar_delas/relato/transcricao.py`
- Test: `tests/test_relato.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class TermoDetectado: nome: str; severidade: Literal["alta","media","baixa"]; trecho: str; fluxos: tuple[str, ...]`
  - `detectar_termos(texto: str, fluxo: str) -> list[TermoDetectado]` — casa sinônimos (mais longo primeiro, palavra inteira, sem acento/caixa) direto no texto; sem Azure. Só termos cujo `fluxos` contém `fluxo`. Ordena alta→baixa.
  - `pseudonimizar(identificador: str | None, chave: str) -> str | None` — `"pac_" + hmac_sha256(chave, id)[:16]`; `None`/vazio → `None`.
  - `transcrever(caminho_audio: Path, settings: Settings) -> str` — Azure Speech `pt-BR` (portar de `app/routers/transcription.py` da Fase 4, import preguiçoso de `azure.cognitiveservices.speech`); sem chave levanta `TranscricaoIndisponivel`. `transcricao_disponivel(settings) -> bool`.

YAML (`version: 1.0.0`), termos mínimos: mama — nódulo/caroço na mama (alta), secreção mamilar com sangue (alta), retração do mamilo (alta), pele em casca de laranja (alta), nódulo na axila (media), dor na mama (baixa); SOP — ausência de menstruação há meses (media), ciclos muito irregulares (media), pelos em excesso (baixa), acne persistente (baixa), dificuldade para engravidar (media). Cada termo com 3–6 sinônimos coloquiais.

- [ ] **Step 1: Testes**

```python
def test_detecta_com_acento_e_caixa():
    t = detectar_termos("Senti um NÓDULO endurecido na mama esquerda", "mama")
    assert t[0].nome.startswith("nódulo") and t[0].severidade == "alta"

def test_sem_acento_tambem():
    assert detectar_termos("tem um caroco no seio", "mama")

def test_filtra_por_fluxo_e_vazio():
    assert detectar_termos("ciclo muito irregular", "mama") == []
    assert detectar_termos("", "sop") == []

def test_pseudonimo_estavel_e_nao_reversivel():
    a = pseudonimizar("123.456", "k"); assert a == pseudonimizar("123.456", "k")
    assert a.startswith("pac_") and "123" not in a and pseudonimizar(None, "k") is None

def test_transcricao_sem_chave():
    s = Settings(azure_speech_key="")
    assert not transcricao_disponivel(s)
    with pytest.raises(TranscricaoIndisponivel): transcrever(Path("x.wav"), s)
```

- [ ] **Step 2:** FAIL → implementar → PASS. Commit `feat: relato com termos críticos e pseudonimização (Fase 4)`.

---

### Task 5: LLM (fábrica da Fase 2), prompts e guardrails (Fase 3)

**Files:**
- Create: `src/cuidar_delas/llm/fabrica.py`, `src/cuidar_delas/llm/prompts.py`, `src/cuidar_delas/guardrails.py`
- Test: `tests/test_llm.py`, `tests/test_guardrails.py`

**Interfaces:**
- Produces:
  - `criar_llm(settings: Settings) -> BaseChatModel` — `init_chat_model(settings.llm_model, model_provider=<mapa>, timeout=settings.llm_timeout, temperature=0.2)`; mapa `{"ollama":"ollama","openai":"openai","anthropic":"anthropic","gemini":"google_genai","groq":"groq"}`; provedores com chave exigem a variável (mensagem de erro da Fase 2: `"O provedor de LLM '<p>' está configurado, mas a credencial não foi informada. Defina a variável de ambiente '<VAR>' no seu arquivo .env."`, levantando `ConfiguracaoLLMError`); `llm_fallback_providers` (lista separada por vírgula) vira `.with_fallbacks(...)`. `descricao_llm(settings) -> str` (`"ollama/qwen2.5:3b"`).
  - `DISCLAIMER: str` (texto da Global Constraints), `montar_mensagens(fluxo: str, resultado: ResultadoClassificacao, termos: list[TermoDetectado], relato: str | None, documentos: list[Document]) -> list[BaseMessage]` — system com regras (apoio, sem diagnóstico, sem prescrição, citar `[n]`, dizer quando falta informação, português claro); user com rótulo, probabilidade, fatores SHAP, termos, relato e documentos numerados `[n] título (ano), p. X: trecho`. Sem documentos: linha `"Nenhum documento de referência foi encontrado; não cite fontes."`.
  - `detectar_prescricao(texto: str) -> bool` (padrões `_PADROES_PRESCRICAO_DIRETA` da Fase 3 + `r"\b\d+\s*(mg|mcg|ui)\b.*\b(ao dia|por dia|de \d+ em \d+)"`); `aplicar_guardrails(texto: str) -> tuple[str, list[str]]` — devolve texto final (com aviso `"⚠ Trecho com aparência de prescrição foi sinalizado. Nenhuma conduta medicamentosa deve ser seguida sem avaliação médica."` quando dispara) + lista de alertas; o `DISCLAIMER` é sempre anexado ao final.

- [ ] **Step 1: Testes**

```python
def test_prescricao_detectada():
    texto, alertas = aplicar_guardrails("Recomendo tomar 500 mg de metformina ao dia.")
    assert alertas and "sinalizado" in texto and texto.endswith(DISCLAIMER)

def test_texto_limpo_so_ganha_disclaimer():
    texto, alertas = aplicar_guardrails("Os fatores indicam investigação.")
    assert alertas == [] and texto.endswith(DISCLAIMER)

def test_prompt_proibe_diagnostico_e_numera_fontes(resultado_mama, docs_fake):
    sys, user = montar_mensagens("mama", resultado_mama, [], None, docs_fake)
    assert "não faça diagnóstico" in sys.content.lower() and "[1]" in user.content

def test_prompt_sem_documentos(resultado_mama):
    _, user = montar_mensagens("mama", resultado_mama, [], None, [])
    assert "não cite fontes" in user.content

def test_provedor_sem_chave(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfiguracaoLLMError, match="GROQ_API_KEY"):
        criar_llm(Settings(llm_provider="groq"))
```

Fixtures `resultado_mama` e `docs_fake` vão em `tests/conftest.py` (reutilizadas nas Tasks 8–9).

- [ ] **Step 2:** FAIL → implementar → PASS. Commit `feat: fábrica de LLM, prompts e guardrails`.

---

### Task 6: RAG com PGVector + bge-m3 (Fase 3)

**Files:**
- Create: `src/cuidar_delas/rag/loaders.py`, `src/cuidar_delas/rag/vectorstore.py`, `src/cuidar_delas/rag/ingest.py`, `scripts/baixar_conhecimento.py`, `knowledge/metadados_fontes.json`, `knowledge/README.md`, `knowledge/FONTES.md`
- Test: `tests/test_rag.py`

**Interfaces:**
- Produces:
  - `carregar_diretorio(knowledge_dir: Path) -> list[Document]` — PDFs via `PyPDFLoader` (um Document por página, `page` 1-based) e `.md`; aplica metadados do catálogo `{arquivo: {titulo, autor, instituicao, ano, tema, url, licenca}}`; arquivo sem `tema` no catálogo é ignorado com log de aviso. Portar `loaders.py` da Fase 3 (sem Excel).
  - `dividir(docs) -> list[Document]` — `RecursiveCharacterTextSplitter(600, 50)`, metadado `ordem_chunk`, `id` determinístico = sha1(arquivo|página|ordem).
  - `obter_embeddings(settings) -> Embeddings` (`OllamaEmbeddings(model=settings.embedding_model, base_url=...)`); `obter_vectorstore(settings, embeddings=None) -> PGVector` (`langchain_postgres.PGVector`, `collection_name=f"cuidar_delas_conhecimento_{modelo_sanitizado}"`, `use_jsonb=True`, cosseno).
  - `buscar(vs: VectorStore, consulta: str, fluxo: str, k: int = 4) -> list[Document]` — `similarity_search(consulta, k, filter={"tema": fluxo})`; qualquer exceção → log + `[]`.
  - `ingest.main()` (`python -m cuidar_delas.rag.ingest`) — idempotente: adiciona só ids que não existem; imprime totais por tema.
  - `fonte_resumo(doc: Document) -> dict` → `{"n", "titulo", "ano", "pagina", "arquivo", "trecho"}` (trecho ≤ 300 caracteres).

`metadados_fontes.json` + `baixar_conhecimento.py`: 3–5 documentos públicos por tema. Mama: INCA "Parâmetros técnicos para o rastreamento do câncer de mama", INCA "Diretrizes para a detecção precoce do câncer de mama", MS "Controle dos cânceres do colo do útero e da mama" (Cadernos de Atenção Básica 13). SOP: PCDT/protocolos e materiais públicos do MS/Febrasgo de acesso aberto. O script valida `%PDF` e só grava o que baixou; URLs e licença no catálogo. PDFs ficam versionados se forem de domínio público (registrar em `FONTES.md`).

- [ ] **Step 1: Testes** (sem rede/banco: `DeterministicFakeEmbedding(size=32)` e `InMemoryVectorStore` para `buscar`; PGVector real com `@pytest.mark.integration`)

```python
def test_loader_aplica_catalogo(tmp_path): ...  # cria .md + catálogo com tema="mama"; doc tem titulo/ano/tema
def test_arquivo_sem_tema_ignorado(tmp_path): ...
def test_ids_deterministicos(): assert ids(dividir(docs)) == ids(dividir(docs))
def test_buscar_filtra_por_tema(): ...  # docs mama+sop no InMemoryVectorStore; buscar(..., "sop") só devolve tema sop
def test_buscar_falha_devolve_vazio():
    class Quebrado:
        def similarity_search(self, *a, **k): raise ConnectionError()
    assert buscar(Quebrado(), "x", "mama") == []
@pytest.mark.integration
def test_ingest_pgvector_idempotente(): ...  # roda duas vezes, contagem igual
```

Nota: `InMemoryVectorStore` aceita `filter` como função; `buscar` deve passar `filter={"tema": fluxo}` ao PGVector e adaptar para callable quando o store for `InMemoryVectorStore` (um `isinstance`).

- [ ] **Step 2:** FAIL → implementar → PASS. Rodar `scripts/baixar_conhecimento.py`. Commit `feat: RAG PGVector com bge-m3 e base de conhecimento (Fase 3)`.

---

### Task 7: Auditoria no Postgres (Fase 3)

**Files:**
- Create: `database/init/00_extensoes.sql` (`CREATE EXTENSION IF NOT EXISTS vector;`), `database/init/01_log_auditoria.sql`, `src/cuidar_delas/auditoria.py`
- Test: `tests/test_auditoria.py`

**Interfaces:**
- Produces:
  - Tabela: `log_auditoria(id BIGINT IDENTITY PK, analise_id UUID NOT NULL, acao TEXT NOT NULL, fluxo TEXT, paciente TEXT, detalhe JSONB NOT NULL DEFAULT '{}', criado_em TIMESTAMPTZ DEFAULT now())` + índice em `criado_em DESC`.
  - `class Auditoria`: `__init__(dsn: str)`; `registrar(analise_id: str, acao: str, fluxo: str | None, paciente: str | None, detalhe: dict) -> None` (psycopg 3, `Jsonb`); `ultimas(n: int = 50) -> list[dict]`. Falha de conexão no `registrar` → grava a linha em `logs/auditoria_fallback.jsonl` e loga erro (nunca perde a auditoria, nunca quebra a resposta).
  - Ações: `"analise_ok"`, `"analise_erro_llm"`, `"entrada_rejeitada"`, `"analise_erro"`.

- [ ] **Step 1: Testes**

```python
def test_fallback_sem_banco(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Auditoria("postgresql://x:y@localhost:1/nada").registrar("id1", "analise_ok", "mama", None, {"a": 1})
    linha = json.loads((tmp_path/"logs/auditoria_fallback.jsonl").read_text().splitlines()[0])
    assert linha["acao"] == "analise_ok" and linha["detalhe"] == {"a": 1}

@pytest.mark.integration
def test_registra_e_lista(): ...  # registrar + ultimas(1)[0]["analise_id"] == id
```

- [ ] **Step 2:** FAIL → implementar → PASS. Commit `feat: auditoria das análises no Postgres`.

---

### Task 8: Grafo LangGraph

**Files:**
- Create: `src/cuidar_delas/grafo.py`
- Test: `tests/test_grafo.py`

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces:
  - `class EstadoAnalise(TypedDict, total=False)`: `analise_id, fluxo, entrada, relato, paciente, erros_validacao, termos, resultado, documentos, explicacao, alertas_guardrail, erro, llm`.
  - `@dataclass class Dependencias: classificadores: Callable[[str], ClassificadorClinico]; vectorstore: VectorStore | None; llm: BaseChatModel; auditoria: Auditoria; settings: Settings`.
  - `construir_grafo(deps: Dependencias) -> CompiledStateGraph` com nós `validar_entrada → analisar_relato → classificar → recuperar_documentos → gerar_explicacao → aplicar_guardrails → registrar_auditoria`; aresta condicional de `validar_entrada` para `registrar_auditoria` quando há `erros_validacao`. (SHAP já vem em `resultado.fatores`, então não há nó separado — o nó `classificar` documenta isso.)
  - `executar_analise(deps, fluxo, entrada, relato=None, identificador=None) -> EstadoAnalise` — gera `analise_id` (uuid4), pseudonimiza, invoca o grafo.
  - Consulta do RAG: `f"{resultado.rotulo}. Fatores: {labels top 3}. Termos: {termos}"`.
  - Erro do LLM em `gerar_explicacao` → `explicacao="Não foi possível gerar a explicação agora (serviço de linguagem indisponível). Os resultados do modelo e as fontes acima continuam válidos para a sua análise."`, `erro=str(exc)`; auditoria com `analise_erro_llm`. Outra exceção em qualquer nó → `analise_erro`.
  - `detalhe` da auditoria: `entrada`, `relato` (texto), `termos`, `resultado` (rótulo, probabilidade, fatores), `documentos` (`fonte_resumo` sem trecho), `explicacao`, `alertas_guardrail`, `llm` (`descricao_llm`), `erros_validacao`, `erro`.

- [ ] **Step 1: Testes** (deps falsas: `FakeListChatModel`, `InMemoryVectorStore` com `DeterministicFakeEmbedding`, `Auditoria` falsa que guarda chamadas)

```python
def test_jornada_ok(deps):
    e = executar_analise(deps, "mama", EXEMPLOS_MAMA["prioridade_alta"], "senti um nódulo", "123")
    assert e["resultado"].positivo and e["termos"] and e["documentos"]
    assert e["explicacao"].endswith(DISCLAIMER)
    (chamada,) = deps.auditoria.chamadas
    assert chamada["acao"] == "analise_ok" and chamada["paciente"].startswith("pac_")

def test_entrada_invalida_pula_para_auditoria(deps):
    e = executar_analise(deps, "sop", {"age": 999})
    assert e["erros_validacao"] and "resultado" not in e
    assert deps.auditoria.chamadas[0]["acao"] == "entrada_rejeitada"

def test_llm_fora_do_ar(deps_llm_quebrado):
    e = executar_analise(deps_llm_quebrado, "mama", EXEMPLOS_MAMA["prioridade_baixa"])
    assert e["resultado"] and e["erro"] and "indisponível" in e["explicacao"]
    assert deps_llm_quebrado.auditoria.chamadas[0]["acao"] == "analise_erro_llm"

def test_sem_documentos(deps_sem_vetores):
    e = executar_analise(deps_sem_vetores, "sop", EXEMPLOS_SOP["compativel"])
    assert e["documentos"] == [] and e["explicacao"]

def test_prescricao_do_llm_e_sinalizada(deps_llm_prescreve):
    e = executar_analise(deps_llm_prescreve, "sop", EXEMPLOS_SOP["compativel"])
    assert e["alertas_guardrail"]
```

- [ ] **Step 2:** FAIL → implementar → PASS. Exportar o desenho do grafo (`get_graph().draw_mermaid()`) para `docs/grafo.md`. Commit `feat: grafo LangGraph da análise`.

---

### Task 9: API FastAPI (estrutura da Fase 2)

**Files:**
- Create: `src/cuidar_delas/api/main.py`, `src/cuidar_delas/api/deps.py`, `src/cuidar_delas/api/v1/router.py`, `src/cuidar_delas/api/v1/{mama,sop,transcricao,auditoria}/{__init__,router,schemas}.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `executar_analise`, `Dependencias`, `get_classificador`, `transcrever`, `Auditoria.ultimas`.
- Produces (HTTP):
  - `GET /health` → `{"status":"ok","llm": descricao, "transcricao": bool}`
  - `GET /api/v1/{fluxo}/features` → lista de `Feature` + exemplos (a UI monta o formulário disto).
  - `POST /api/v1/mama/analise`, `POST /api/v1/sop/analise` — body `{"dados": {...features...}, "relato": str|None, "identificador": str|None}`; os schemas de `dados` são gerados de `FEATURES_*` com `pydantic.create_model` (`Field(ge=minimo, le=maximo)`), então o modelo do Leo só muda `FEATURES_MAMA`. Resposta `RespostaAnalise`: `analise_id, fluxo, rotulo, probabilidade, fatores[{label, valor, contribuicao}], termos[{nome, severidade, trecho}], explicacao, fontes[fonte_resumo], alertas_guardrail, aviso (=DISCLAIMER), erro`.
  - `POST /api/v1/transcricao` (multipart `audio`, .wav/.mp3/.ogg ≤ 10 MB) → `{"texto": str}`; sem Azure → 503 `"Transcrição indisponível: configure CUIDAR_AZURE_SPEECH_KEY."`.
  - `GET /api/v1/auditoria?n=50` → `ultimas(n)`.
  - Handler de `RequestValidationError`: audita `entrada_rejeitada` com `detalhe={"path", "erros"}` e devolve o 422 padrão.
  - `/metrics` via `prometheus-fastapi-instrumentator`; middleware structlog com `request_id` (Fase 2).
  - `deps.py`: `lifespan` monta `Dependencias` uma vez (classificadores, vectorstore — se o Postgres falhar, `None` + log —, LLM, Auditoria) e os testes sobrescrevem via `app.dependency_overrides[obter_dependencias]`.

- [ ] **Step 1: Testes** (com as deps falsas da Task 8)

```python
def test_analise_mama_ok(client):
    r = client.post("/api/v1/mama/analise", json={"dados": EXEMPLOS_MAMA["prioridade_alta"], "relato": "nódulo"})
    b = r.json(); assert r.status_code == 200 and b["aviso"] == DISCLAIMER and b["fontes"]
def test_422_e_auditado(client, deps):
    r = client.post("/api/v1/sop/analise", json={"dados": {"age": -3}})
    assert r.status_code == 422 and deps.auditoria.chamadas[-1]["acao"] == "entrada_rejeitada"
def test_features_expostas(client):
    assert len(client.get("/api/v1/mama/features").json()["features"]) == 10
def test_transcricao_503_sem_azure(client):
    r = client.post("/api/v1/transcricao", files={"audio": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 503
def test_health(client): assert client.get("/health").json()["status"] == "ok"
```

- [ ] **Step 2:** FAIL → implementar → PASS. Commit `feat: API FastAPI com análise, transcrição e auditoria`.

---

### Task 10: Interface Streamlit

**Files:**
- Create: `ui/app.py`, `ui/cliente.py`, `.streamlit/config.toml` (tema com primária violeta `#7B3FA0`)
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: só HTTP da Task 9 (`CUIDAR_API_URL`).
- Produces: `ui/cliente.py` com `ClienteAPI(base_url)`: `features(fluxo)`, `analisar(fluxo, dados, relato, identificador)`, `transcrever(arquivo)`, `auditoria(n)`, `saude()`; timeout 150 s.

Tela: título "Cuidar Delas AI", **faixa fixa com o DISCLAIMER no topo**. Aba **Análise**: seletor "Câncer de mama — prioridade de investigação" / "SOP — achados compatíveis"; botões de exemplo; formulário gerado de `/features` (number_input com min/max; bool → checkbox); identificador opcional; relato em texto + upload de áudio (só se `/health` diz `transcricao=true`; transcrito preenche o texto); botão Analisar com `st.status` por etapa. Resultado: rótulo + probabilidade (`st.metric`), gráfico de barras horizontal dos fatores SHAP (vermelho aumenta, azul diminui), termos críticos como chips por severidade, explicação, fontes em `st.expander` (título, ano, página, trecho), alertas de guardrail em `st.warning`, `analise_id` no rodapé. Erro de rede → `st.error` legível. Aba **Auditoria**: `st.dataframe` das últimas 50.

- [ ] **Step 1: Teste** com `streamlit.testing.v1.AppTest` e `ClienteAPI` monkeypatched: app carrega, disclaimer visível, clicar "Analisar" com exemplo mostra o rótulo e a explicação; API fora → mensagem de erro, sem exceção.
- [ ] **Step 2:** FAIL → implementar → PASS. Commit `feat: interface Streamlit`.

---

### Task 11: Docker, compose, README, tutorial do Leo, continuidade

**Files:**
- Create: `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `docs/substituir-modelo-leo.md`, `docs/continuidade-fases.md`
- Modify: `README.md`
- Test: `tests/test_docs.py`

Decisões:
- `Dockerfile` único (python:3.12-slim + uv), usado por `api` (`uvicorn cuidar_delas.api.main:app --host 0.0.0.0 --port 8000`) e `ui` (`streamlit run ui/app.py --server.port 8501`).
- `docker-compose.yml`: `postgres` (`pgvector/pgvector:pg17`, porta `5434:5432`, `./database/init` em `/docker-entrypoint-initdb.d`, healthcheck), `ollama` (+ volume), `ollama-pull` (one-shot: `ollama pull bge-m3 && ollama pull qwen2.5:3b`), `api` (depende de postgres healthy e ollama-pull completed; `CUIDAR_PG_DSN`/`CUIDAR_OLLAMA_BASE_URL` apontando para os serviços; `env_file: .env`), `ui` (`CUIDAR_API_URL=http://api:8000`, porta 8501).
- README: problema, aviso, tabela de continuidade das fases (da spec), diagrama mermaid do grafo, como rodar (`cp .env.example .env` → `docker compose up -d` → `docker compose run --rm api python -m cuidar_delas.rag.ingest` → abrir `http://localhost:8501`), rodar sem Docker com uv, resultados (tabelas de `*_metrics.json`), recomendação de provedor hospedado para gravar o vídeo, link para os docs abaixo, limitações.
- `docs/substituir-modelo-leo.md`: tabela de arquivos da spec ("Como substituir pelo modelo do Leo"), formato esperado do joblib (`{"modelo": pipeline sklearn com predict_proba e feature_names_in_, "fundo_shap": DataFrame}`), passo a passo (colocar dataset em `data/mama/`, trocar notebook, salvar artefato, editar `FEATURES_MAMA` e `EXEMPLOS_MAMA`, rodar `uv run pytest tests/test_ml_mama.py`), e seção "Se o modelo for multiclasse ou de imagem" listando o que muda (`ml/base.py`, schema, rótulos, SHAP, UI).
- `docs/continuidade-fases.md`: para cada fase, o que veio, de qual arquivo de origem, e onde está agora.

- [ ] **Step 1: Teste** `test_docs.py`: README contém os 4 comandos de execução e link para `docs/substituir-modelo-leo.md`; o tutorial cita todos os arquivos da tabela da spec e cada caminho citado existe no repo.
- [ ] **Step 2:** FAIL → escrever → PASS.
- [ ] **Step 3:** Verificação manual: `docker compose up -d --build`, ingestão, `curl localhost:8000/health`, uma análise de cada fluxo pela UI; conferir linha nova em `GET /api/v1/auditoria`. Registrar a saída no PR/commit.
- [ ] **Step 4:** Commit `docs: docker compose, README, tutorial do modelo do Leo e continuidade das fases`.

---

### Task 12: Relatório técnico (PDF)

**Files:**
- Create: `relatorio/relatorio.md`, `relatorio/gerar_pdf.py`, `relatorio/relatorio.pdf`, `relatorio/figuras/`
- Test: `tests/test_relatorio.py`

Conteúdo (ENT07): problema e cenário; continuidade das fases; dados (Wisconsin, PCOS Kaggle: origem, licença, limpeza); EDA e preparação; modelos e métricas (tabelas lidas dos `*_metrics.json`), justificativa do recall e impacto de FN/FP; explicabilidade; LLM (provedores, prompt, guardrails); RAG (fontes, chunking, bge-m3, pgvector, citação); orquestração (diagrama do grafo); auditoria e pseudonimização; responsabilidade; limitações (Wisconsin provisório, dataset pequeno, LLM local lento, RAG só em PT-BR público). `gerar_pdf.py`: markdown → HTML → PDF com `weasyprint` (`uv run --with weasyprint --with markdown python relatorio/gerar_pdf.py`).

- [ ] **Step 1: Teste** `test_relatorio.py`: `relatorio.md` tem as seções `## Problema`, `## Dados`, `## Modelos e métricas`, `## LLM`, `## RAG`, `## Limitações`, e os números de recall citados batem com `models/*_metrics.json` (3 casas).
- [ ] **Step 2:** FAIL → escrever → gerar PDF → PASS. Commit `docs: relatório técnico`.
- [ ] **Step 3:** Rodar suíte completa `uv run pytest -m "not integration"` e `uv run ruff check .`; com o compose de pé, `uv run pytest -m integration`.
