import json
import uuid

import psycopg
import pytest

from cuidar_delas.auditoria import Auditoria
from cuidar_delas.core.config import get_settings

DSN_MORTO = "postgresql://x:y@localhost:1/nada"


def test_fallback_sem_banco(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Auditoria(DSN_MORTO).registrar("id1", "analise_ok", "mama", None, {"a": 1, "b": "ção"})
    linha = json.loads((tmp_path / "logs/auditoria_fallback.jsonl").read_text().splitlines()[0])
    assert linha["acao"] == "analise_ok" and linha["detalhe"] == {"a": 1, "b": "ção"}
    assert linha["analise_id"] == "id1" and linha["fluxo"] == "mama" and linha["criado_em"]


def test_acao_invalida(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        Auditoria(DSN_MORTO).registrar("id1", "qualquer", None, None, {})


def test_ultimas_le_fallback_mais_recente_primeiro(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = Auditoria(DSN_MORTO)
    for i in range(3):
        a.registrar(f"id{i}", "analise_erro", None, None, {"i": i})
    assert [r["analise_id"] for r in a.ultimas(2)] == ["id2", "id1"]
    assert Auditoria(DSN_MORTO).ultimas(5)[0]["detalhe"] == {"i": 2}


@pytest.mark.integration
def test_registra_e_lista():
    dsn = get_settings().pg_dsn
    try:
        psycopg.connect(dsn, connect_timeout=3).close()
    except psycopg.Error:
        pytest.skip("Postgres indisponível")
    aid = str(uuid.uuid4())
    a = Auditoria(dsn)
    a.registrar(aid, "entrada_rejeitada", "sop", "pseudo", {"motivo": "x", "n": 1})
    r = a.ultimas(1)[0]
    assert r["analise_id"] == aid and r["detalhe"] == {"motivo": "x", "n": 1}
    assert r["acao"] == "entrada_rejeitada" and r["fluxo"] == "sop" and r["paciente"] == "pseudo"
