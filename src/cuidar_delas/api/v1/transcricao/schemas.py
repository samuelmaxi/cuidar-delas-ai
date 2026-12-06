from pydantic import BaseModel


class RespostaTranscricao(BaseModel):
    texto: str
