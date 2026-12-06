"""Ingestão idempotente da base de conhecimento: python -m cuidar_delas.rag.ingest"""

import logging
from collections import Counter

from langchain_core.embeddings import Embeddings

from cuidar_delas.core.config import Settings, get_settings
from cuidar_delas.rag.loaders import carregar_diretorio, dividir
from cuidar_delas.rag.vectorstore import obter_vectorstore

log = logging.getLogger(__name__)
LOTE = 200


def rodar_ingestao(settings: Settings, embeddings: Embeddings | None = None) -> dict[str, int]:
    """Adiciona só os chunks cujo id ainda não existe; devolve total de chunks por tema."""
    chunks = dividir(carregar_diretorio(settings.knowledge_dir))
    vs = obter_vectorstore(settings, embeddings)
    for i in range(0, len(chunks), LOTE):
        lote = chunks[i:i + LOTE]
        existentes = {d.id for d in vs.get_by_ids([c.id for c in lote])}
        novos = [c for c in lote if c.id not in existentes]
        if novos:
            vs.add_documents(novos, ids=[c.id for c in novos])
    return dict(Counter(c.metadata["tema"] for c in chunks))


def main() -> None:
    for tema, total in sorted(rodar_ingestao(get_settings()).items()):
        print(f"{tema}: {total} chunks")


if __name__ == "__main__":
    main()
