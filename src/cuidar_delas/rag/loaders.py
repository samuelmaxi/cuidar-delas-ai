"""Carrega PDFs e .md da base de conhecimento, aplica o catálogo e divide em chunks."""

import hashlib
import json
import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

log = logging.getLogger(__name__)

CATALOGO = "metadados_fontes.json"
DOCS_PROJETO = {"README.md", "FONTES.md"}  # documentação da pasta, não é conhecimento
CAMPOS = ("titulo", "autor", "instituicao", "ano", "tema", "url", "licenca")


def carregar_catalogo(knowledge_dir: Path) -> dict[str, dict]:
    caminho = Path(knowledge_dir) / CATALOGO
    if not caminho.is_file():
        return {}
    conteudo = json.loads(caminho.read_text(encoding="utf-8"))
    return {str(k): dict(v) for k, v in conteudo.get("fontes", {}).items()}


def _limpar(texto: str) -> str:
    # NUL e controles C0 quebram campos text/JSONB do Postgres
    return "".join(c if c in "\t\n\r" or ord(c) >= 0x20 else " " for c in texto).replace("\x7f", " ")


def _paginas(caminho: Path) -> list[tuple[int, str]]:
    if caminho.suffix.lower() == ".md":
        return [(1, caminho.read_text(encoding="utf-8"))]
    # PyPDFLoader usa page 0-based; normalizamos para 1-based
    return [(d.metadata["page"] + 1, d.page_content) for d in PyPDFLoader(str(caminho)).load()]


def carregar_diretorio(knowledge_dir: Path) -> list[Document]:
    """Um Document por página (PDF) ou por arquivo (.md), com metadados do catálogo.

    Arquivos fora do catálogo ou sem `tema` são ignorados com aviso.
    """
    knowledge_dir = Path(knowledge_dir)
    catalogo = carregar_catalogo(knowledge_dir)
    docs: list[Document] = []
    for caminho in sorted(knowledge_dir.rglob("*")):
        if caminho.suffix.lower() not in (".pdf", ".md") or caminho.name in DOCS_PROJETO:
            continue
        meta = catalogo.get(caminho.name, {})
        if not meta.get("tema"):
            log.warning("arquivo %s ignorado: sem tema no catálogo", caminho.name)
            continue
        base = {c: meta[c] for c in CAMPOS if meta.get(c) is not None}
        for pagina, texto in _paginas(caminho):
            texto = _limpar(texto)
            if texto.strip():
                docs.append(Document(page_content=texto,
                                     metadata={**base, "arquivo": caminho.name, "pagina": pagina}))
    return docs


def dividir(docs: list[Document]) -> list[Document]:
    """Chunks de 600/50; `id` = sha1(arquivo|página|ordem), estável entre execuções."""
    chunks = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50).split_documents(docs)
    ordem: dict[tuple, int] = {}
    for c in chunks:
        chave = (c.metadata["arquivo"], c.metadata["pagina"])
        c.metadata["ordem_chunk"] = ordem[chave] = ordem.get(chave, -1) + 1
        c.id = hashlib.sha1(f"{chave[0]}|{chave[1]}|{ordem[chave]}".encode()).hexdigest()
    return chunks
