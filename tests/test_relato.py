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
