"""Transcrição de áudio (pt-BR) com Azure Speech. O SDK é opcional: grupo `azure`."""

import threading
from pathlib import Path

from cuidar_delas.core.config import Settings


class TranscricaoIndisponivel(RuntimeError):
    """Sem credenciais Azure Speech ou sem o SDK instalado."""


def transcricao_disponivel(settings: Settings) -> bool:
    return bool(settings.azure_speech_key and settings.azure_speech_region)


def transcrever(caminho_audio: Path, settings: Settings) -> str:
    if not transcricao_disponivel(settings):
        raise TranscricaoIndisponivel("Defina CUIDAR_AZURE_SPEECH_KEY e CUIDAR_AZURE_SPEECH_REGION.")
    try:
        import azure.cognitiveservices.speech as speechsdk
    except ImportError as exc:
        raise TranscricaoIndisponivel("Instale o SDK: uv sync --extra azure") from exc

    config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key, region=settings.azure_speech_region
    )
    config.speech_recognition_language = "pt-BR"
    reconhecedor = speechsdk.SpeechRecognizer(
        speech_config=config, audio_config=speechsdk.audio.AudioConfig(filename=str(caminho_audio))
    )
    trechos: list[str] = []
    fim = threading.Event()
    reconhecedor.recognized.connect(
        lambda e: trechos.append(e.result.text)
        if e.result.reason == speechsdk.ResultReason.RecognizedSpeech
        else None
    )
    reconhecedor.session_stopped.connect(lambda _: fim.set())
    reconhecedor.canceled.connect(lambda _: fim.set())
    reconhecedor.start_continuous_recognition()
    fim.wait()
    reconhecedor.stop_continuous_recognition()
    return " ".join(trechos).strip()
