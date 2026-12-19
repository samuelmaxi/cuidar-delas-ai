# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Cuidar Delas AI is a clinical decision-support tool for women's health (Tech Challenge Fase 5, POSTECH). It has two flows (`fluxo`): `mama` (breast investigation priority) and `sop` (findings compatible with PCOS). Each analysis combines an sklearn model with SHAP, RAG over public INCA/Ministério da Saúde PDFs, and an LLM explanation.

The codebase is in Brazilian Portuguese: identifiers, docstrings, user-facing strings, docs, and commit messages (`feat:`/`fix:`/`docs:` prefix, Portuguese text). Keep it that way.

## Commands

Dependencies are managed with `uv` (Python 3.12).

```bash
uv sync                                        # add --extra azure for audio transcription
uv run ruff check .
uv run pytest -m "not integration"             # what CI runs, after ruff
uv run pytest tests/test_grafo.py::test_jornada_ok

uv run uvicorn cuidar_delas.api.main:app --port 8000
uv run streamlit run ui/app.py --server.port 8501
uv run python -m cuidar_delas.rag.ingest       # needs Postgres and Ollama with bge-m3

docker compose up -d                           # full stack; needs .env (cp .env.example .env)
docker compose up -d postgres                  # only pgvector, on localhost:5434

uv run python scripts/treinar_mama.py          # rewrites models/mama.joblib, metrics and figures
uv run python scripts/treinar_sop.py
uv run --with weasyprint --with markdown python relatorio/gerar_pdf.py
```

Test caveats:

- On Windows, set `PYTHONUTF8=1` (PowerShell: `$env:PYTHONUTF8=1`). Some tests call `read_text()` without an encoding, so `test_docs.py` and `test_auditoria.py::test_fallback_sem_banco` fail under cp1252.
- Run from the repo root: `models/` and `knowledge/` are relative paths in `Settings`.
- `Settings` reads `.env`, and `test_llm.py` uses the Groq default in places. `CUIDAR_*` environment variables that change the LLM can make tests fail.
- `integration` tests need only Postgres on port 5434 (embeddings are faked) and skip themselves if it is down.

## Architecture

**The graph is the core.** `src/cuidar_delas/grafo.py` defines a linear LangGraph: `validar_entrada → analisar_relato → classificar → explicar_shap → recuperar_documentos → gerar_explicacao → aplicar_guardrails → registrar_auditoria`. Invalid input jumps straight to the audit node. `executar_analise` is the entry point. Nodes get everything through the `Dependencias` dataclass (classifiers, vectorstore, LLM, audit, settings), which `api/deps.py` builds once in the FastAPI lifespan. Tests swap in the fakes from `tests/conftest.py` through `dependency_overrides`.

**Every analysis is audited exactly once**, including rejected and failed ones. There are three places that write the record, and a change must not add a duplicate or leave a gap:

- the graph's last node (`analise_ok`, `analise_erro_llm`, `entrada_rejeitada`);
- the `except` in `executar_analise` (`analise_erro`, when a node raises);
- the `RequestValidationError` handler in `api/main.py` (pydantic 422s that never reach the graph). It strips `input` from the errors so the patient's text and identifier do not leak.

`Auditoria` falls back to `logs/auditoria_fallback.jsonl` when Postgres is down. The patient identifier is HMAC-pseudonymized before it enters the graph state, and the `detalhe` payload must be plain JSON types.

**Failures degrade differently by component:**

- LLM call fails: HTTP 200 with a fallback explanation and `erro` set.
- Any other node raises: HTTP 500 with a generic message; the detail goes only to the audit. `api/analise.py` tells the two apart by whether `alertas_guardrail` is in the state.
- RAG search fails, or the vectorstore could not be created at startup: the analysis continues with no sources.
- Invalid LLM configuration (`ConfiguracaoLLMError`): startup fails on purpose.

**`FEATURES_*` in `ml/<fluxo>.py` is the single source of truth for inputs.** The pydantic request models (`api/v1/schemas.py`), the validation in `ClassificadorSklearn`, `GET /api/v1/<fluxo>/features`, and the Streamlit form are all generated from it. Names and order must match the trained pipeline's `feature_names_in_`. The artifact is a joblib dict `{"modelo": pipeline, "fundo_shap": DataFrame}`.

**Adding a flow** touches: `ml/<fluxo>.py`, `_FABRICAS` in `ml/registry.py`, `api/v1/<fluxo>/` and `api/v1/router.py`, the hardcoded `("mama", "sop")` tuple in `api/main.py`, `_ESCORE` in `llm/prompts.py`, `fluxos` in `relato/termos_criticos.yaml`, `tema` in `knowledge/metadados_fontes.json`, and `FLUXOS` in `ui/app.py`.

**RAG** filters by `tema`, which equals the `fluxo`. Files without `tema` in the catalog are skipped. Ingestion only adds: chunk ids are hashes of file, page and position, so after editing or removing a document you must delete the collection and ingest again (see `knowledge/README.md`). The collection name includes the embedding model.

**Configuration** uses the `CUIDAR_` prefix (`core/config.py`), but LLM provider keys (`OPENAI_API_KEY`, `GROQ_API_KEY`, ...) are read directly from the environment. The default LLM is Groq (`openai/gpt-oss-120b`), an external call, and the API does not start without `GROQ_API_KEY`. Ollama is used only for the `bge-m3` embeddings, since Groq has none. `CUIDAR_LLM_FALLBACK_PROVIDERS` takes `provedor:modelo` pairs. Compose overrides the Postgres DSN and the Ollama URL for the `api` container.

**The UI** (`ui/`) is outside the package and talks to the API only over HTTP through `ui/cliente.py`, though it imports settings and `DISCLAIMER` from `cuidar_delas`.

## Domain rules

These are product requirements, enforced by tests, the prompt and the guardrails:

- Never output a diagnosis. The mama flow never says "maligno" or "benigno"; it says "Prioridade de investigação: alta|baixa". SOP says "Achados compatíveis com SOP: sim|não — requer avaliação médica".
- The model output is an "escore", never a probability of disease.
- Never suggest medication or treatment.
- `guardrails.py` flags text and appends warnings plus the mandatory `DISCLAIMER`; it does not remove or block the text. `llm/prompts.py` states the same rules to the model, so change the two together.
- The patient's `relato` is untrusted input: the prompt wraps it in `<<<RELATO ... RELATO>>>` and strips those markers from the text.
- Use only public, anonymized or synthetic data.
- Recall of the positive class is the central metric, because a false negative is a case that is not investigated.

## Files that must stay in sync

- **Retrained models:** metrics appear by hand in `README.md` and `relatorio/relatorio.md` (tests check some of them), `relatorio/figuras/` is a copy of `models/figures/`, and `relatorio/relatorio.pdf` must be regenerated.
- **Graph shape:** the Mermaid diagram is pasted in `README.md` and `docs/grafo.md`. Regenerate it with `construir_grafo(deps).get_graph().draw_mermaid()`.
- **`termos_criticos.yaml`:** bump `version` on every change. `tests/test_relato.py` lists all term names.
- **Docs paths:** `tests/test_docs.py` fails if a repo path in backticks in `README.md`, `docs/substituir-modelo-leo.md` or `docs/continuidade-fases.md` does not exist.

The current mama model is provisional. `docs/substituir-modelo-leo.md` describes the contract for replacing it.
