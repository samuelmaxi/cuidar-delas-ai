"""Embeddings (bge-m3 via Ollama), PGVector e busca filtrada por fluxo."""

import logging
import re

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector

from cuidar_delas.core.config import Settings

log = logging.getLogger(__name__)


def nome_colecao(modelo: str) -> str:
    return f"cuidar_delas_conhecimento_{re.sub(r'[^a-zA-Z0-9_-]', '_', modelo)}"


def _dsn_sqlalchemy(dsn: str) -> str:
    if dsn.startswith("postgresql://"):
        return dsn.replace("postgresql://", "postgresql+psycopg://", 1)
    return dsn


def obter_embeddings(settings: Settings) -> Embeddings:
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)


def obter_vectorstore(settings: Settings, embeddings: Embeddings | None = None) -> PGVector:
    return PGVector(
        embeddings=embeddings or obter_embeddings(settings),
        collection_name=nome_colecao(settings.embedding_model),
        connection=_dsn_sqlalchemy(settings.pg_dsn),
        distance_strategy="cosine",
        use_jsonb=True,
    )


def buscar(vs: VectorStore, consulta: str, fluxo: str, k: int = 4) -> list[Document]:
    """Top-k chunks do tema `fluxo` ("mama"/"sop"); qualquer falha devolve []."""
    try:
        if isinstance(vs, InMemoryVectorStore):
            filtro = lambda d: d.metadata.get("tema") == fluxo
        else:
            filtro = {"tema": fluxo}
        return vs.similarity_search(consulta, k=k, filter=filtro)
    except Exception:
        log.exception("falha na busca RAG (fluxo=%s)", fluxo)
        return []


def fonte_resumo(doc: Document, n: int = 1) -> dict:
    m = doc.metadata
    return {"n": n, "titulo": m.get("titulo"), "ano": m.get("ano"), "pagina": m.get("pagina"),
            "arquivo": m.get("arquivo"), "trecho": doc.page_content[:300]}
