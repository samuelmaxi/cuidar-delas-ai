import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from cuidar_delas.api.deps import Deps
from cuidar_delas.api.v1.transcricao.schemas import RespostaTranscricao
from cuidar_delas.relato.transcricao import (
    TranscricaoIndisponivel,
    transcrever,
    transcricao_disponivel,
)

router = APIRouter()
EXTENSOES = {".wav"}
LIMITE = 10 * 1024 * 1024


@router.post("/transcricao", response_model=RespostaTranscricao)
def transcrever_audio(audio: UploadFile, deps: Deps):
    if not transcricao_disponivel(deps.settings):
        raise HTTPException(503, "Transcrição indisponível: configure CUIDAR_AZURE_SPEECH_KEY.")
    sufixo = Path(audio.filename or "").suffix.lower()
    if sufixo not in EXTENSOES:
        raise HTTPException(415, "Formato não suportado. Envie um arquivo WAV (.wav).")
    conteudo = audio.file.read(LIMITE + 1)
    if len(conteudo) > LIMITE:
        raise HTTPException(413, "Áudio maior que 10 MB.")
    with tempfile.NamedTemporaryFile(suffix=sufixo, delete=False) as tmp:
        caminho = Path(tmp.name)
    try:
        caminho.write_bytes(conteudo)
        return RespostaTranscricao(texto=transcrever(caminho, deps.settings))
    except TranscricaoIndisponivel as exc:
        raise HTTPException(503, f"Transcrição indisponível: {exc}") from exc
    finally:
        caminho.unlink(missing_ok=True)
