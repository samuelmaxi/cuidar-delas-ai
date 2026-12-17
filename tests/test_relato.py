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
    t = detectar_termos("Tive DIABETES gestacional na gravidez anterior", "dmg")
    assert t[0].nome == "diabetes gestacional em gravidez anterior" and t[0].severidade == "alta"
    assert "DIABETES" in t[0].trecho


def test_sem_acento_tambem():
    assert detectar_termos("minha mae e diabetica", "dmg")


def test_filtra_por_fluxo_e_vazio():
    assert detectar_termos("ciclo muito irregular", "dmg") == []
    assert detectar_termos("tive diabetes gestacional", "sop") == []
    assert detectar_termos("", "sop") == []


def test_ordena_por_severidade():
    texto = "Meu pai é diabético. Sinto muita sede. O último exame deu glicemia alta."
    assert [t.severidade for t in detectar_termos(texto, "dmg")] == ["alta", "media", "media"]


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
        ("Tive diabetes gestacional na outra gravidez.", "dmg",
         "diabetes gestacional em gravidez anterior"),
        ("já tive diabetes gestacional", "dmg", "diabetes gestacional em gravidez anterior"),
        ("tive DMG", "dmg", "diabetes gestacional em gravidez anterior"),
        ("Meu exame de glicose alterado.", "dmg", "glicemia alterada"),
        ("a glicemia de jejum deu alta, glicemia alta", "dmg", "glicemia alterada"),
        ("o médico falou em pré-diabetes", "dmg", "glicemia alterada"),
        ("tenho muita sede", "dmg", "sede e urina em excesso"),
        ("estou urinando muito", "dmg", "sede e urina em excesso"),
        ("minha mãe tem diabetes", "dmg", "histórico familiar de diabetes"),
        ("tem diabetes na família", "dmg", "histórico familiar de diabetes"),
        ("meu filho nasceu grande", "dmg", "bebê grande em gravidez anterior"),
        ("ele nasceu com mais de 4 kg", "dmg", "bebê grande em gravidez anterior"),
        ("tenho ovário policístico", "dmg", "síndrome dos ovários policísticos"),
        ("engordei muito na gravidez", "dmg", "ganho de peso rápido na gestação"),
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
        "diabetes gestacional em gravidez anterior", "glicemia alterada",
        "sede e urina em excesso", "histórico familiar de diabetes",
        "bebê grande em gravidez anterior", "síndrome dos ovários policísticos",
        "ganho de peso rápido na gestação",
        "ausência de menstruação há meses", "ciclos muito irregulares", "pelos em excesso",
        "acne persistente", "dificuldade para engravidar",
    }  # e todos têm caso em test_cada_termo_detectado


def test_palavra_comum_sozinha_nao_dispara_e_palavra_inteira():
    assert detectar_termos("coloquei açúcar no café, tenho sede", "dmg") == []
    assert detectar_termos("tenho dificuldade de dormir", "dmg") == []
    assert detectar_termos("a sopa estava boa", "dmg") == []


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


@pytest.mark.parametrize("texto", ["hiperglicemia", "glicemia alta", "teste de glicose alterado"])
def test_termo_sozinho_dispara_alta(texto):
    achados = detectar_termos(texto, "dmg")
    assert [(t.nome, t.severidade) for t in achados] == [("glicemia alterada", "alta")]
