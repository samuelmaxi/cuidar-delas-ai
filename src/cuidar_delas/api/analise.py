"""Rota de análise compartilhada pelos fluxos (mama/sop) e montagem da resposta."""

from dataclasses import asdict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from cuidar_delas.api.deps import Deps
from cuidar_delas.api.v1.schemas import RequisicaoBase, RespostaAnalise
from cuidar_delas.grafo import EstadoAnalise, executar_analise
from cuidar_delas.guardrails import DISCLAIMER
from cuidar_delas.ml.base import Feature
from cuidar_delas.rag.vectorstore import fonte_resumo

MSG_ERRO = "Não foi possível concluir a análise. Tente novamente ou procure o suporte."
MSG_LLM = "Serviço de linguagem indisponível"


def _resposta(e: EstadoAnalise) -> RespostaAnalise:
    r = e["resultado"]
    return RespostaAnalise(
        analise_id=e["analise_id"], fluxo=e["fluxo"], rotulo=r.rotulo,
        probabilidade=r.probabilidade, fatores=e["fatores"],
        termos=[{"nome": t.nome, "severidade": t.severidade, "trecho": t.trecho}
                for t in e["termos"]],
        explicacao=e["explicacao"],
        fontes=[fonte_resumo(d, i) for i, d in enumerate(e["documentos"], 1)],
        alertas_guardrail=e["alertas_guardrail"], aviso=DISCLAIMER,
        erro=MSG_LLM if e.get("erro") else None,
    )


def criar_router_analise(fluxo: str, features: tuple[Feature, ...], exemplos: dict,
                         requisicao: type[RequisicaoBase]) -> APIRouter:
    router = APIRouter()

    @router.get("/features")
    def listar_features():
        return {"features": [asdict(f) for f in features], "exemplos": exemplos}

    @router.post("/analise", response_model=RespostaAnalise)
    def analisar(corpo: requisicao, deps: Deps):
        e = executar_analise(deps, fluxo, corpo.dados.model_dump(), corpo.relato,
                             corpo.identificador)
        base = {"analise_id": e["analise_id"], "aviso": DISCLAIMER}
        if e.get("erros_validacao"):  # já auditado pelo grafo
            return JSONResponse(status_code=422, content={"detail": e["erros_validacao"], **base})
        if e.get("erro") and "alertas_guardrail" not in e:  # nó falhou; detalhe só na auditoria
            return JSONResponse(status_code=500, content={"detail": MSG_ERRO, **base})
        return _resposta(e)

    return router
