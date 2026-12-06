from pathlib import Path

import pytest

from cuidar_delas.core.config import Settings
from cuidar_delas.relato.pseudonimo import pseudonimizar
from cuidar_delas.relato.termos import detectar_termos
from cuidar_delas.relato.transcricao import (
    TranscricaoIndisponivel,
    transcrever,
    transcricao_disponivel,
)


def test_detecta_com_acento_e_caixa():
    t = detectar_termos("Senti um NÓDULO endurecido na mama esquerda", "mama")
    assert t[0].nome.startswith("nódulo") and t[0].severidade == "alta"
    assert "NÓDULO" in t[0].trecho


def test_sem_acento_tambem():
    assert detectar_termos("tem um caroco no seio", "mama")


def test_filtra_por_fluxo_e_vazio():
    assert detectar_termos("ciclo muito irregular", "mama") == []
    assert detectar_termos("", "sop") == []


def test_ordena_por_severidade():
    texto = "Tenho dor na mama. Também vi o mamilo para dentro."
    assert [t.severidade for t in detectar_termos(texto, "mama")] == ["alta", "baixa"]


def test_sop_detecta():
    assert detectar_termos("Meu ciclo muito irregular.", "sop")[0].severidade == "media"


def test_pseudonimo_estavel_e_nao_reversivel():
    a = pseudonimizar("123.456", "k")
    assert a == pseudonimizar(" 123.456 ", "k")
    assert a.startswith("pac_") and "123" not in a and pseudonimizar(None, "k") is None
    assert pseudonimizar("  ", "k") is None and a != pseudonimizar("123.456", "outra")


def test_transcricao_sem_chave():
    s = Settings(azure_speech_key="", _env_file=None)
    assert not transcricao_disponivel(s)
    with pytest.raises(TranscricaoIndisponivel):
        transcrever(Path("x.wav"), s)


# --- termos: cobertura por termo e variantes coloquiais ---
@pytest.mark.parametrize(
    ("texto", "fluxo", "nome"),
    [
        ("Achei um caroço no meu seio.", "mama", "nódulo ou caroço na mama"),
        ("Tem um caroço na minha mama", "mama", "nódulo ou caroço na mama"),
        ("sinto um caroço no peito", "mama", "nódulo ou caroço na mama"),
        ("um nódulo no peito", "mama", "nódulo ou caroço na mama"),
        ("apareceu uma bolinha no seio", "mama", "nódulo ou caroço na mama"),
        ("uma bolinha na mama", "mama", "nódulo ou caroço na mama"),
        ("um carocinho na mama", "mama", "nódulo ou caroço na mama"),
        ("um nódulo duro na mama", "mama", "nódulo ou caroço na mama"),
        ("sai sangue do mamilo", "mama", "secreção mamilar com sangue"),
        ("meu mamilo invertido", "mama", "retração do mamilo"),
        ("o mamilo para dentro", "mama", "retração do mamilo"),
        ("pele parecendo casca de laranja", "mama", "pele em casca de laranja"),
        ("uma íngua na axila", "mama", "nódulo na axila"),
        ("meu seio dói muito", "mama", "dor na mama"),
        ("não menstruo há meses", "sop", "ausência de menstruação há meses"),
        ("meu ciclo é muito irregular", "sop", "ciclos muito irregulares"),
        ("pelos no queixo", "sop", "pelos em excesso"),
        ("espinhas que não passam", "sop", "acne persistente"),
        ("não consigo engravidar", "sop", "dificuldade para engravidar"),
    ],
)
def test_cada_termo_detectado(texto, fluxo, nome):
    assert nome in [t.nome for t in detectar_termos(texto, fluxo)]


def test_cobre_todos_os_termos_do_yaml():
    from cuidar_delas.relato.termos import _carregar

    assert {t["name"] for t in _carregar()} == {
        "nódulo ou caroço na mama", "secreção mamilar com sangue", "retração do mamilo",
        "pele em casca de laranja", "nódulo na axila", "dor na mama",
        "ausência de menstruação há meses", "ciclos muito irregulares", "pelos em excesso",
        "acne persistente", "dificuldade para engravidar",
    }  # e todos têm caso em test_cada_termo_detectado


def test_dor_no_peito_cardiaca_nao_dispara_e_palavra_inteira():
    assert detectar_termos("dor no peito esquerdo ao correr", "mama") == []
    assert detectar_termos("tenho dificuldade de dormir", "mama") == []


def test_parou_de_menstruar_exige_duracao():
    assert detectar_termos("parou de menstruar", "sop") == []


# --- pseudonimo ---
def test_chave_vazia():
    with pytest.raises(ValueError):
        pseudonimizar("123", "")


# --- transcricao com SDK simulado ---
class _Evento:
    def __init__(self):
        self.cbs = []

    def connect(self, cb):
        self.cbs.append(cb)

    def emit(self, e=None):
        for cb in self.cbs:
            cb(e)


def _sdk(monkeypatch, *, cancelar=None, texto="relato transcrito"):
    import sys
    import types
    from types import SimpleNamespace as NS

    class Recon:
        def __init__(self, **_):
            self.recognized, self.session_stopped, self.canceled = _Evento(), _Evento(), _Evento()
            self.parou = False

        def start_continuous_recognition(self):
            if cancelar:
                self.canceled.emit(NS(cancellation_details=cancelar))
            else:
                self.recognized.emit(NS(result=NS(reason="ok", text=texto)))
                self.session_stopped.emit(None)

        def stop_continuous_recognition(self):
            self.parou = True

    sdk = types.ModuleType("azure.cognitiveservices.speech")
    sdk.SpeechConfig = lambda **_: NS()
    sdk.SpeechRecognizer = Recon
    sdk.audio = NS(AudioConfig=lambda **_: None)
    sdk.ResultReason = NS(RecognizedSpeech="ok")
    sdk.CancellationReason = NS(Error="erro", EndOfStream="fim")
    cog = types.ModuleType("azure.cognitiveservices")
    cog.speech = sdk
    az = types.ModuleType("azure")
    az.cognitiveservices = cog
    for nome, mod in [("azure", az), ("azure.cognitiveservices", cog),
                      ("azure.cognitiveservices.speech", sdk)]:
        monkeypatch.setitem(sys.modules, nome, mod)


def _cfg():
    return Settings(azure_speech_key="k", azure_speech_region="brazilsouth", _env_file=None)


def test_transcrever_sucesso(monkeypatch, tmp_path):
    _sdk(monkeypatch)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    assert transcrever(audio, _cfg()) == "relato transcrito"


def test_transcrever_cancelado_com_erro(monkeypatch, tmp_path):
    from types import SimpleNamespace as NS

    _sdk(monkeypatch, cancelar=NS(reason="erro", error_details="chave inválida"))
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    with pytest.raises(TranscricaoIndisponivel, match="chave inválida"):
        transcrever(audio, _cfg())


def test_transcrever_audio_ausente(tmp_path):
    with pytest.raises(TranscricaoIndisponivel):
        transcrever(tmp_path / "nao_existe.wav", _cfg())


def test_transcrever_sdk_ausente(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "azure.cognitiveservices.speech", None)
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    with pytest.raises(TranscricaoIndisponivel, match="uv sync --extra azure"):
        transcrever(audio, _cfg())


@pytest.mark.parametrize("texto", ["Senti um nódulo", "tenho um caroço", "um calombo", "um carocinho"])
def test_termo_sozinho_dispara_alta(texto):
    achados = detectar_termos(texto, "mama")
    assert "nódulo ou caroço na mama" in [t.nome for t in achados]
