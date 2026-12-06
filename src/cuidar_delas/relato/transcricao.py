"""Transcrição de áudio (pt-BR) com Azure Speech. O SDK é opcional: grupo `azure`."""

import threading
from pathlib import Path

from cuidar_delas.core.config import Settings

TIMEOUT_S = 120


class TranscricaoIndisponivel(RuntimeError):
    """Sem credenciais Azure Speech, sem o SDK, áudio ausente ou falha do serviço."""


def transcricao_disponivel(settings: Settings) -> bool:
    return bool(settings.azure_speech_key and settings.azure_speech_region)


def transcrever(caminho_audio: Path, settings: Settings) -> str:
    if not transcricao_disponivel(settings):
        raise TranscricaoIndisponivel("Defina CUIDAR_AZURE_SPEECH_KEY e CUIDAR_AZURE_SPEECH_REGION.")
    if not Path(caminho_audio).is_file():
        raise TranscricaoIndisponivel(f"Áudio não encontrado: {caminho_audio}")
    try:
        import azure.cognitiveservices.speech as speechsdk
    except (ImportError, OSError) as exc:
        raise TranscricaoIndisponivel("SDK ausente: rode `uv sync --extra azure`.") from exc

    config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key, region=settings.azure_speech_region
    )
    config.speech_recognition_language = "pt-BR"
    reconhecedor = speechsdk.SpeechRecognizer(
        speech_config=config, audio_config=speechsdk.audio.AudioConfig(filename=str(caminho_audio))
    )
    trechos: list[str] = []
    erros: list[str] = []
    fim = threading.Event()

    def ao_reconhecer(e) -> None:
        if e.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            trechos.append(e.result.text)

    def ao_cancelar(e) -> None:
        detalhes = e.cancellation_details
        if detalhes.reason == speechsdk.CancellationReason.Error:
            erros.append(detalhes.error_details or "erro desconhecido")
        fim.set()

    reconhecedor.recognized.connect(ao_reconhecer)
    reconhecedor.session_stopped.connect(lambda _: fim.set())
    reconhecedor.canceled.connect(ao_cancelar)
    reconhecedor.start_continuous_recognition()
    try:
        terminou = fim.wait(TIMEOUT_S)
    finally:
        reconhecedor.stop_continuous_recognition()
    if erros:
        raise TranscricaoIndisponivel(f"Azure Speech falhou: {erros[0]}")
    if not terminou:
        raise TranscricaoIndisponivel(f"Azure Speech excedeu {TIMEOUT_S} s.")
    return " ".join(trechos).strip()
