from pydantic import BaseModel, Field, create_model

from cuidar_delas.ml.base import Feature

_TIPOS = {"float": float, "int": int, "bool": bool}


def modelo_dados(nome: str, features: tuple[Feature, ...]) -> type[BaseModel]:
    """Modelo pydantic gerado de FEATURES_*: o modelo de ML é a única fonte da verdade."""
    campos = {}
    for f in features:
        faixa = {} if f.tipo == "bool" else {"ge": f.minimo, "le": f.maximo}
        campos[f.nome] = (_TIPOS[f.tipo], Field(..., description=f.label, **faixa))
    return create_model(nome, **campos)


def modelo_requisicao(nome: str, dados: type[BaseModel]) -> type[BaseModel]:
    return create_model(nome, __base__=RequisicaoBase, dados=(dados, ...))


class RequisicaoBase(BaseModel):
    relato: str | None = Field(None, max_length=5000)
    identificador: str | None = Field(None, max_length=100)


class RespostaAnalise(BaseModel):
    analise_id: str
    fluxo: str
    rotulo: str
    probabilidade: float
    fatores: list[dict]
    termos: list[dict]
    explicacao: str
    fontes: list[dict]
    alertas_guardrail: list[str]
    aviso: str
    erro: str | None = None
