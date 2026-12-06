"""Grafo LangGraph da análise (Fase 3): uma execução por análise, sempre auditada uma vez."""

import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import TypedDict

import structlog
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from cuidar_delas import guardrails
from cuidar_delas.auditoria import Auditoria
from cuidar_delas.core.config import Settings
from cuidar_delas.llm.fabrica import descricao_llm
from cuidar_delas.llm.prompts import montar_mensagens
from cuidar_delas.ml.base import ClassificadorClinico, ResultadoClassificacao
from cuidar_delas.rag.vectorstore import buscar, fonte_resumo
from cuidar_delas.relato.pseudonimo import pseudonimizar
from cuidar_delas.relato.termos import TermoDetectado, detectar_termos

log = structlog.get_logger()

MSG_LLM_INDISPONIVEL = (
    "Não foi possível gerar a explicação agora (serviço de linguagem indisponível). "
    "Os resultados do modelo e as fontes acima continuam válidos para a sua análise."
)


class EstadoAnalise(TypedDict, total=False):
    analise_id: str
    fluxo: str
    entrada: dict
    relato: str | None
    paciente: str | None
    erros_validacao: list[str]
    termos: list[TermoDetectado]
    resultado: ResultadoClassificacao
    fatores: list[dict]
    documentos: list[Document]
    explicacao: str
    alertas_guardrail: list[str]
    erro: str
    llm: str


@dataclass
class Dependencias:
    classificadores: Callable[[str], ClassificadorClinico]
    vectorstore: VectorStore | None
    llm: BaseChatModel
    auditoria: Auditoria
    settings: Settings


def _detalhe(e: EstadoAnalise, deps: Dependencias) -> dict:
    """Só tipos JSON puros: nada de dataclass ou Document cru na auditoria."""
    entrada = e.get("entrada")
    resultado = e.get("resultado")
    return {
        "entrada": entrada if isinstance(entrada, dict) else repr(entrada),
        "relato": e.get("relato"),
        "termos": [{**asdict(t), "fluxos": list(t.fluxos)} for t in e.get("termos", [])],
        "resultado": asdict(resultado) if resultado else None,
        "documentos": [
            {k: v for k, v in fonte_resumo(d, i).items() if k != "trecho"}
            for i, d in enumerate(e.get("documentos", []), 1)
        ],
        "explicacao": e.get("explicacao"),
        "alertas_guardrail": e.get("alertas_guardrail", []),
        "llm": descricao_llm(deps.settings),
        "erros_validacao": e.get("erros_validacao", []),
        "erro": e.get("erro"),
    }


def _auditar(deps: Dependencias, e: EstadoAnalise, acao: str) -> None:
    deps.auditoria.registrar(e["analise_id"], acao, e.get("fluxo"), e.get("paciente"),
                             _detalhe(e, deps))


def construir_grafo(deps: Dependencias) -> CompiledStateGraph:
    def validar_entrada(e: EstadoAnalise) -> dict:
        if not isinstance(e.get("entrada"), dict):
            return {"erros_validacao": ["entrada: esperado objeto com os campos do formulário"]}
        try:
            classificador = deps.classificadores(e["fluxo"])
        except KeyError:
            return {"erros_validacao": [f"fluxo desconhecido: {e['fluxo']!r}"]}
        return {"erros_validacao": classificador.validar(e["entrada"])}

    def analisar_relato(e: EstadoAnalise) -> dict:
        return {"termos": detectar_termos(e.get("relato") or "", e["fluxo"])}

    def classificar(e: EstadoAnalise) -> dict:
        # O SHAP já é calculado aqui (resultado.fatores); explicar_shap só o publica no estado.
        return {"resultado": deps.classificadores(e["fluxo"]).classificar(e["entrada"])}

    def explicar_shap(e: EstadoAnalise) -> dict:
        return {"fatores": [{"label": f.label, "valor": f.valor, "contribuicao": f.contribuicao}
                            for f in e["resultado"].fatores]}

    def recuperar_documentos(e: EstadoAnalise) -> dict:
        if deps.vectorstore is None:
            return {"documentos": []}
        labels = ", ".join(f["label"] for f in e["fatores"][:3])
        termos = ", ".join(t.nome for t in e["termos"])
        consulta = f"{e['resultado'].rotulo}. Fatores: {labels}. Termos: {termos}"
        return {"documentos": buscar(deps.vectorstore, consulta, e["fluxo"])}

    def gerar_explicacao(e: EstadoAnalise) -> dict:
        llm = descricao_llm(deps.settings)
        mensagens = montar_mensagens(e["fluxo"], e["resultado"], e["termos"], e.get("relato"),
                                     e["documentos"])
        try:
            return {"explicacao": deps.llm.invoke(mensagens).content, "llm": llm}
        except Exception as exc:  # rede, timeout, provedor: a análise segue sem o texto do LLM
            log.exception("llm_indisponivel", analise_id=e["analise_id"])
            return {"explicacao": MSG_LLM_INDISPONIVEL, "erro": str(exc), "llm": llm}

    def aplicar_guardrails(e: EstadoAnalise) -> dict:
        texto, alertas = guardrails.aplicar_guardrails(e["explicacao"])
        return {"explicacao": texto, "alertas_guardrail": alertas}

    def registrar_auditoria(e: EstadoAnalise) -> dict:
        if e.get("erros_validacao"):
            acao = "entrada_rejeitada"
        elif e.get("erro"):
            acao = "analise_erro_llm"
        else:
            acao = "analise_ok"
        _auditar(deps, e, acao)
        return {}

    g = StateGraph(EstadoAnalise)
    nos = [validar_entrada, analisar_relato, classificar, explicar_shap, recuperar_documentos,
           gerar_explicacao, aplicar_guardrails, registrar_auditoria]
    for no in nos:
        g.add_node(no.__name__, no)
    g.add_edge(START, "validar_entrada")
    g.add_conditional_edges(
        "validar_entrada",
        lambda e: "registrar_auditoria" if e.get("erros_validacao") else "analisar_relato",
        ["analisar_relato", "registrar_auditoria"],
    )
    for a, b in pairwise(nos[1:]):
        g.add_edge(a.__name__, b.__name__)
    g.add_edge("registrar_auditoria", END)
    return g.compile()


def executar_analise(
    deps: Dependencias,
    fluxo: str,
    entrada: dict,
    relato: str | None = None,
    identificador: str | None = None,
) -> EstadoAnalise:
    estado: EstadoAnalise = {"analise_id": str(uuid.uuid4()), "fluxo": fluxo, "entrada": entrada,
                             "relato": relato, "paciente": None}
    try:
        estado["paciente"] = pseudonimizar(identificador, deps.settings.pseudonimo_chave)
        # stream guarda o último estado para não perder o parcial se um nó falhar
        for parcial in construir_grafo(deps).stream(estado, stream_mode="values"):
            estado = parcial
    except Exception as exc:
        log.exception("analise_erro", analise_id=estado["analise_id"])
        estado = {**estado, "erro": str(exc)}
        _auditar(deps, estado, "analise_erro")
    return estado
