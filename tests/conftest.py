from dataclasses import replace

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from cuidar_delas.core.config import Settings
from cuidar_delas.grafo import Dependencias
from cuidar_delas.ml.base import Fator, ResultadoClassificacao
from cuidar_delas.ml.registry import get_classificador


@pytest.fixture
def resultado_dmg():
    return ResultadoClassificacao(
        True, 0.82, "alta",
        [Fator("imc_pregestacional", "IMC pré-gestacional", 35.4, 0.21),
         Fator("idade_mae", "Idade da mãe", 25.0, -0.04)],
    )


@pytest.fixture
def docs_fake():
    return [
        Document(
            page_content="A glicemia de jejum alterada requer confirmação diagnóstica.",
            metadata={"titulo": "Diretrizes de DMG", "ano": 2023, "pagina": 12,
                      "arquivo": "dmg.pdf", "tema": "dmg"},
        ),
        Document(
            page_content="SOP exige critérios de Rotterdam.",
            metadata={"titulo": "Consenso SOP", "ano": 2022, "pagina": 3,
                      "arquivo": "sop.pdf", "tema": "sop"},
        ),
    ]


# --- Grafo (Task 8): dependências falsas ---



class FakeAuditoria:
    def __init__(self):
        self.chamadas: list[dict] = []

    def registrar(self, analise_id, acao, fluxo, paciente, detalhe):
        self.chamadas.append({"analise_id": analise_id, "acao": acao, "fluxo": fluxo,
                              "paciente": paciente, "detalhe": detalhe})


class LLMQuebrado(FakeListChatModel):
    def _call(self, *args, **kwargs):
        raise ConnectionError("ollama fora do ar")


def _vectorstore():
    vs = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    vs.add_documents([
        Document(page_content=texto, metadata={"titulo": titulo, "ano": 2023, "pagina": p,
                                               "arquivo": f"{tema}.pdf", "tema": tema})
        for texto, titulo, p, tema in [
            ("A glicemia de jejum alterada requer confirmação diagnóstica.", "Diretrizes de DMG",
             12, "dmg"),
            ("O TOTG de 75 g é o teste de rastreamento entre 24 e 28 semanas.",
             "Diretrizes de DMG", 13, "dmg"),
            ("SOP exige critérios de Rotterdam.", "Consenso SOP", 3, "sop"),
            ("Ciclos irregulares e hiperandrogenismo.", "Consenso SOP", 4, "sop"),
        ]
    ])
    return vs


@pytest.fixture
def deps():
    return Dependencias(
        classificadores=get_classificador,
        vectorstore=_vectorstore(),
        llm=FakeListChatModel(responses=["Os fatores sugerem priorizar a investigação [1]."]),
        auditoria=FakeAuditoria(),
        settings=Settings(pseudonimo_chave="chave-de-teste"),
    )


@pytest.fixture
def deps_llm_quebrado(deps):
    return replace(deps, llm=LLMQuebrado(responses=[""]))


@pytest.fixture
def deps_sem_vetores(deps):
    return replace(deps, vectorstore=None)


@pytest.fixture
def deps_llm_prescreve(deps):
    return replace(deps, llm=FakeListChatModel(responses=["Prescrevo metformina 500 mg por dia."]))


# --- API (Task 9) ---

@pytest.fixture
def client(deps):
    from fastapi import Request
    from fastapi.testclient import TestClient

    from cuidar_delas.api.deps import obter_dependencias
    from cuidar_delas.api.main import app

    def _override(request: Request):
        return deps

    app.dependency_overrides[obter_dependencias] = _override
    yield TestClient(app)
    app.dependency_overrides.clear()
