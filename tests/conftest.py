import pytest
from langchain_core.documents import Document

from cuidar_delas.ml.base import Fator, ResultadoClassificacao


@pytest.fixture
def resultado_mama():
    return ResultadoClassificacao(
        True, 0.82, "alta",
        [Fator("radius_mean", "Raio médio", 18.0, 0.21), Fator("texture_mean", "Textura", 20.1, -0.04)],
    )


@pytest.fixture
def docs_fake():
    return [
        Document(
            page_content="Nódulo palpável requer avaliação por imagem.",
            metadata={"titulo": "Diretrizes de Mama", "ano": 2023, "pagina": 12,
                      "arquivo": "mama.pdf", "tema": "mama"},
        ),
        Document(
            page_content="SOP exige critérios de Rotterdam.",
            metadata={"titulo": "Consenso SOP", "ano": 2022, "pagina": 3,
                      "arquivo": "sop.pdf", "tema": "sop"},
        ),
    ]
