"""Dependências da API: montadas uma vez no lifespan e injetadas via `obter_dependencias`."""

from contextlib import asynccontextmanager
from typing import Annotated

import structlog
from fastapi import Depends, FastAPI, Request

from cuidar_delas.auditoria import Auditoria
from cuidar_delas.core.config import get_settings
from cuidar_delas.core.logger import configurar_logs
from cuidar_delas.grafo import Dependencias
from cuidar_delas.llm.fabrica import criar_llm
from cuidar_delas.ml.registry import get_classificador
from cuidar_delas.rag.vectorstore import obter_vectorstore

log = structlog.get_logger()


def montar_dependencias() -> Dependencias:
    settings = get_settings()
    try:
        vectorstore = obter_vectorstore(settings)
    except Exception:  # Postgres fora do ar: a análise segue sem fontes
        log.warning("vectorstore_indisponivel", exc_info=True)
        vectorstore = None
    # ConfiguracaoLLMError é erro de configuração: deixa subir e derrubar o startup.
    return Dependencias(get_classificador, vectorstore, criar_llm(settings),
                        Auditoria(settings.pg_dsn), settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configurar_logs()
    app.state.deps = montar_dependencias()
    log.info("api_iniciada")
    yield


def obter_dependencias(request: Request) -> Dependencias:
    return request.app.state.deps


Deps = Annotated[Dependencias, Depends(obter_dependencias)]
