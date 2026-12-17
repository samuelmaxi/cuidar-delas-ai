import json
import socket

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from cuidar_delas.core.config import Settings
from cuidar_delas.rag.ingest import dividir, rodar_ingestao
from cuidar_delas.rag.loaders import carregar_diretorio
from cuidar_delas.rag.vectorstore import buscar, fonte_resumo, nome_colecao


def _catalogo(pasta, fontes):
    (pasta / "metadados_fontes.json").write_text(
        json.dumps({"versao": 1, "fontes": fontes}), encoding="utf-8"
    )


def _meta(tema="dmg"):
    return {"titulo": "Diretrizes X", "autor": "MS", "instituicao": "MS", "ano": 2023,
            "tema": tema, "url": "https://exemplo.gov.br/x.pdf", "licenca": "CC"}


def test_loader_aplica_catalogo(tmp_path):
    (tmp_path / "a.md").write_text("Glicemia de jejum alterada exige TOTG.", encoding="utf-8")
    _catalogo(tmp_path, {"a.md": _meta()})
    docs = carregar_diretorio(tmp_path)
    assert len(docs) == 1
    m = docs[0].metadata
    assert (m["titulo"], m["ano"], m["tema"], m["arquivo"], m["pagina"]) == (
        "Diretrizes X", 2023, "dmg", "a.md", 1)


def test_arquivo_sem_tema_ignorado(tmp_path, caplog):
    (tmp_path / "a.md").write_text("texto", encoding="utf-8")
    (tmp_path / "b.md").write_text("texto", encoding="utf-8")
    _catalogo(tmp_path, {"a.md": {**_meta(), "tema": ""}})
    assert carregar_diretorio(tmp_path) == []
    assert "ignorado" in caplog.text


def test_pdf_sem_texto_ignorado(tmp_path):
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(200, 200)
    with open(tmp_path / "p.pdf", "wb") as f:
        w.write(f)
    assert carregar_diretorio(tmp_path) == []


def test_ids_deterministicos():
    docs = [Document(page_content="palavra " * 400, metadata={"arquivo": "a.md", "pagina": 1,
                                                           "tema": "dmg"})]
    ids = [d.id for d in dividir(docs)]
    assert len(ids) > 1 and len(set(ids)) == len(ids)
    assert ids == [d.id for d in dividir(docs)]


def _store(docs_fake):
    vs = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    vs.add_documents(docs_fake)
    return vs


def test_buscar_filtra_por_tema(docs_fake):
    docs = buscar(_store(docs_fake), "avaliação", "sop")
    assert docs and {d.metadata["tema"] for d in docs} == {"sop"}


def test_buscar_falha_devolve_vazio():
    class Quebrado:
        def similarity_search(self, *a, **k):
            raise ConnectionError()

    assert buscar(Quebrado(), "x", "dmg") == []


def test_fonte_resumo_trunca_trecho(docs_fake):
    d = Document(page_content="x" * 500, metadata=docs_fake[0].metadata)
    r = fonte_resumo(d, n=2)
    assert r["n"] == 2 and len(r["trecho"]) <= 300 and r["pagina"] == 12


def test_nome_colecao():
    assert nome_colecao("bge-m3") == "cuidar_delas_conhecimento_bge-m3"
    assert nome_colecao("a/b:1") == "cuidar_delas_conhecimento_a_b_1"


def _pg_ok():
    try:
        socket.create_connection(("localhost", 5434), timeout=1).close()
        return True
    except OSError:
        return False


@pytest.mark.integration
def test_ingest_pgvector_idempotente(tmp_path):
    if not _pg_ok():
        pytest.skip("Postgres indisponível em localhost:5434")
    (tmp_path / "a.md").write_text("Glicemia de jejum alterada exige TOTG. " * 80, encoding="utf-8")
    (tmp_path / "b.md").write_text("SOP exige critérios de Rotterdam. " * 80, encoding="utf-8")
    _catalogo(tmp_path, {"a.md": _meta("dmg"), "b.md": _meta("sop")})
    s = Settings(knowledge_dir=tmp_path, embedding_model="teste-integracao")
    emb = DeterministicFakeEmbedding(size=32)
    from cuidar_delas.rag.vectorstore import obter_vectorstore

    try:
        obter_vectorstore(s, emb).delete_collection()
        obter_vectorstore(s, emb)  # recria
        t1 = rodar_ingestao(s, embeddings=emb)
        t2 = rodar_ingestao(s, embeddings=emb)
        assert t1 == t2 and t1["dmg"] > 0 and t1["sop"] > 0
        vs = obter_vectorstore(s, emb)
        assert len(vs.get_by_ids([d.id for d in dividir(carregar_diretorio(tmp_path))])) == (
            t1["dmg"] + t1["sop"])
        assert {d.metadata["tema"] for d in buscar(vs, "Rotterdam", "sop")} == {"sop"}
    finally:
        obter_vectorstore(s, emb).delete_collection()
