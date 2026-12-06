import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cuidar_delas.guardrails import DISCLAIMER

sys.path.insert(0, str(Path(__file__).parent.parent / "ui"))
import cliente as cli

APP = str(Path(__file__).parent.parent / "ui" / "app.py")
FEATURES = {
    "features": [
        {"nome": "a", "label": "Raio", "minimo": 0.0, "maximo": 30.0, "tipo": "float"},
        {"nome": "b", "label": "Idade", "minimo": 10, "maximo": 90, "tipo": "int"},
        {"nome": "c", "label": "Tem nódulo", "minimo": 0, "maximo": 1, "tipo": "bool"},
    ],
    "exemplos": {"prioridade_alta": {"a": 17.9, "b": 50, "c": 1},
                 "prioridade_baixa": {"a": 5.0, "b": 30, "c": 0}},
}
RESPOSTA = {
    "analise_id": "abc-123", "fluxo": "mama", "rotulo": "Prioridade alta de investigação",
    "probabilidade": 0.91,
    "fatores": [{"label": "Raio", "valor": 17.9, "contribuicao": 0.4},
                {"label": "Idade", "valor": 50, "contribuicao": -0.1}],
    "termos": [{"nome": "sangramento", "severidade": "alta", "trecho": "sangramento recente"}],
    "explicacao": "Explicação de apoio para a profissional.",
    "fontes": [{"n": 1, "titulo": "Diretriz X", "ano": 2022, "pagina": 3,
                "arquivo": "x.pdf", "trecho": "trecho citado"}],
    "alertas_guardrail": [], "aviso": DISCLAIMER, "erro": None,
}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(cli.ClienteAPI, "saude",
                        lambda self: {"status": "ok", "llm": "x", "transcricao": False})
    monkeypatch.setattr(cli.ClienteAPI, "features", lambda self, fluxo: FEATURES)
    monkeypatch.setattr(cli.ClienteAPI, "analisar", lambda self, *a, **k: RESPOSTA)
    monkeypatch.setattr(cli.ClienteAPI, "auditoria", lambda self, n=50: [])


def _app():
    return AppTest.from_file(APP, default_timeout=20).run()


def textos(at):
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def test_carrega_com_disclaimer(api):
    at = _app()
    assert not at.exception
    assert DISCLAIMER in [i.value for i in at.info]


def test_analisar_mostra_rotulo_e_explicacao(api):
    at = _app()
    at.button[0].click()  # exemplo
    at = at.run()
    next(b for b in at.button if b.label == "Analisar").click()
    at = at.run()
    assert not at.exception
    assert RESPOSTA["explicacao"] in textos(at)
    assert {m.value for m in at.metric} >= {RESPOSTA["rotulo"], "91.0%"}


def test_api_fora_mostra_erro(monkeypatch):
    def cai(self):
        raise cli.ErroAPI("Não foi possível conectar à API em http://x.")
    monkeypatch.setattr(cli.ClienteAPI, "saude", cai)
    at = _app()
    assert not at.exception
    assert "Não foi possível conectar" in at.error[0].value
    assert DISCLAIMER in [i.value for i in at.info]


def test_erro_na_analise_mostra_mensagem(api, monkeypatch):
    def falha(self, *a, **k):
        raise cli.ErroAPI("Dados inválidos:\n- a: muito alto", 422, "id1")
    monkeypatch.setattr(cli.ClienteAPI, "analisar", falha)
    at = _app()
    next(b for b in at.button if b.label == "Analisar").click()
    at = at.run()
    assert not at.exception
    assert "Dados inválidos" in at.error[0].value


def test_cliente_formata_erros_de_validacao():
    msg = cli._formatar_detalhe([{"loc": ["body", "dados", "a"], "msg": "maior que 30"}])
    assert "a: maior que 30" in msg


def test_resultado_nao_vaza_para_outro_fluxo(api):
    at = _app()
    next(b for b in at.button if b.label == "Analisar").click()
    at = at.run()
    assert RESPOSTA["rotulo"] in {m.value for m in at.metric}
    at.radio[0].set_value("SOP — achados compatíveis")
    at = at.run()
    assert not at.exception
    assert RESPOSTA["rotulo"] not in {m.value for m in at.metric}
    assert RESPOSTA["explicacao"] not in textos(at)


def test_cliente_timeout_tem_mensagem_propria(monkeypatch):
    import httpx

    def estoura(*a, **k):
        raise httpx.ReadTimeout("lento")

    monkeypatch.setattr(httpx, "request", estoura)
    with pytest.raises(cli.ErroAPI, match="demorando mais que o esperado"):
        cli.ClienteAPI("http://x").saude()
