from dataclasses import replace
from pathlib import Path

from cuidar_delas.api.deps import obter_dependencias
from cuidar_delas.api.main import app
from cuidar_delas.core.config import Settings
from cuidar_delas.guardrails import DISCLAIMER
from cuidar_delas.ml.dmg import EXEMPLOS_DMG
from cuidar_delas.ml.sop import EXEMPLOS_SOP

ERRO_500 = "Não foi possível concluir a análise. Tente novamente ou procure o suporte."


def _sobrescrever(d):
    app.dependency_overrides[obter_dependencias] = lambda request=None: d


def test_analise_dmg_ok(client):
    r = client.post("/api/v1/dmg/analise",
                    json={"dados": EXEMPLOS_DMG["prioridade_alta"],
                          "relato": "Tive diabetes gestacional na gravidez anterior."})
    b = r.json()
    assert r.status_code == 200 and b["aviso"] == DISCLAIMER and b["fontes"]
    assert b["fluxo"] == "dmg" and b["fatores"] and b["erro"] is None
    assert {"nome", "severidade", "trecho"} <= set(b["termos"][0])


def test_analise_sop_ok(client):
    r = client.post("/api/v1/sop/analise", json={"dados": EXEMPLOS_SOP["compativel"]})
    assert r.status_code == 200 and r.json()["fluxo"] == "sop"


def test_dmg_raca_unica_e_422_auditado(client, deps):
    dados = {**EXEMPLOS_DMG["prioridade_alta"], "raca_negra": True}  # já é asiática
    r = client.post("/api/v1/dmg/analise", json={"dados": dados})
    assert r.status_code == 422 and "raca_*" in r.json()["detail"][0]
    assert deps.auditoria.chamadas[-1]["acao"] == "entrada_rejeitada"
    assert deps.auditoria.chamadas[-1]["fluxo"] == "dmg"


def test_422_e_auditado(client, deps):
    r = client.post("/api/v1/sop/analise", json={"dados": {"age": -3}})
    assert r.status_code == 422 and r.json()["aviso"] == DISCLAIMER
    ultima = deps.auditoria.chamadas[-1]
    assert ultima["acao"] == "entrada_rejeitada" and ultima["fluxo"] == "sop"
    assert ultima["detalhe"]["path"] == "/api/v1/sop/analise"


def test_422_do_grafo_nao_audita_duas_vezes(client, deps, monkeypatch):
    import cuidar_delas.api.analise as mod

    def falso(deps_, fluxo, entrada, relato=None, identificador=None):
        return {"analise_id": "x", "erros_validacao": ["campo: inválido"]}

    monkeypatch.setattr(mod, "executar_analise", falso)
    r = client.post("/api/v1/dmg/analise", json={"dados": EXEMPLOS_DMG["prioridade_alta"]})
    assert r.status_code == 422 and r.json()["detail"] == ["campo: inválido"]
    assert r.json()["analise_id"] == "x" and r.json()["aviso"] == DISCLAIMER
    assert deps.auditoria.chamadas == []


def test_llm_indisponivel_e_200(client, deps_llm_quebrado):
    _sobrescrever(deps_llm_quebrado)
    r = client.post("/api/v1/dmg/analise", json={"dados": EXEMPLOS_DMG["prioridade_alta"]})
    b = r.json()
    assert r.status_code == 200 and b["erro"] == "Serviço de linguagem indisponível"
    assert "ollama fora do ar" not in r.text and b["aviso"] == DISCLAIMER


def test_erro_de_no_e_500_sem_vazar(client, deps, monkeypatch):
    def quebra(self, entrada):
        raise RuntimeError("segredo interno")

    monkeypatch.setattr(type(deps.classificadores("dmg")), "classificar", quebra)
    r = client.post("/api/v1/dmg/analise", json={"dados": EXEMPLOS_DMG["prioridade_alta"]})
    b = r.json()
    assert r.status_code == 500 and b["detail"] == ERRO_500 and b["aviso"] == DISCLAIMER
    assert b["analise_id"] and "segredo" not in r.text
    assert deps.auditoria.chamadas[-1]["acao"] == "analise_erro"


def test_features_expostas(client):
    b = client.get("/api/v1/dmg/features").json()
    assert len(b["features"]) == 15 and "prioridade_alta" in b["exemplos"]
    assert {"nome", "label", "minimo", "maximo", "tipo"} <= set(b["features"][0])
    assert client.get("/api/v1/xyz/features").status_code == 404


def test_transcricao_503_sem_azure(client):
    r = client.post("/api/v1/transcricao", files={"audio": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 503
    assert r.json()["detail"] == "Transcrição indisponível: configure CUIDAR_AZURE_SPEECH_KEY."


def test_transcricao_ok_e_apaga_temporario(client, deps, monkeypatch):
    import cuidar_delas.api.v1.transcricao.router as mod

    visto = []

    def falso(caminho: Path, settings):
        visto.append(caminho)
        assert caminho.read_bytes() == b"RIFFdados"
        return "tive diabetes gestacional"

    monkeypatch.setattr(mod, "transcrever", falso)
    _sobrescrever(replace(deps, settings=Settings(azure_speech_key="k", azure_speech_region="r")))
    r = client.post("/api/v1/transcricao", files={"audio": ("a.wav", b"RIFFdados", "audio/wav")})
    assert r.status_code == 200 and r.json() == {"texto": "tive diabetes gestacional"}
    assert not visto[0].exists()


def test_transcricao_extensao_e_tamanho(client, deps):
    _sobrescrever(replace(deps, settings=Settings(azure_speech_key="k", azure_speech_region="r")))
    r = client.post("/api/v1/transcricao", files={"audio": ("a.mp3", b"x", "audio/mpeg")})
    assert r.status_code == 415 and "WAV" in r.json()["detail"]
    r = client.post("/api/v1/transcricao", files={"audio": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 415
    grande = b"0" * (10 * 1024 * 1024 + 1)
    r = client.post("/api/v1/transcricao", files={"audio": ("a.wav", grande, "audio/wav")})
    assert r.status_code == 413


def test_auditoria_lista(client, deps):
    deps.auditoria.ultimas = lambda n: [{"n": n}]
    assert client.get("/api/v1/auditoria?n=5").json() == [{"n": 5}]


def test_health(client):
    b = client.get("/health").json()
    assert b["status"] == "ok" and b["transcricao"] is False and "ollama" in b["llm"]


def test_metrics_e_request_id(client):
    r = client.get("/health", headers={"X-Request-ID": "abc"})
    assert r.headers["X-Request-ID"] == "abc"
    assert "http_requests_total" in client.get("/metrics").text


def test_422_nao_vaza_pii_nem_para_resposta_nem_para_auditoria(client, deps):
    r = client.post("/api/v1/sop/analise", json={"identificador": "Maria Silva CPF 123"})
    assert r.status_code == 422
    assert "Maria" not in r.text
    assert "Maria" not in str(deps.auditoria.chamadas[-1])


def test_relato_acima_do_limite_422(client):
    r = client.post("/api/v1/sop/analise", json={"dados": {}, "relato": "x" * 5001})
    assert r.status_code == 422
