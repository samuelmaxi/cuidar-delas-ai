import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).parent.parent
TEXTO = (RAIZ / "relatorio" / "relatorio.md").read_text(encoding="utf-8")
SECOES = ["Problema", "Dados", "Modelos e métricas", "LLM", "RAG", "Limitações"]


@pytest.mark.parametrize("secao", SECOES)
def test_tem_secao(secao):
    assert f"\n## {secao}\n" in TEXTO


@pytest.mark.parametrize("fluxo", ["mama", "sop"])
def test_recalls_batem_com_json(fluxo):
    metricas = json.loads((RAIZ / "models" / f"{fluxo}_metrics.json").read_text(encoding="utf-8"))
    for nome, m in metricas["modelos"].items():
        for chave in ("cv_recall", "teste_recall"):
            esperado = f"{m[chave]:.3f}".replace(".", ",")
            assert esperado in TEXTO, f"{fluxo}/{nome}/{chave}: {esperado} ausente"


def test_pdf_e_figuras_existem():
    assert (RAIZ / "relatorio" / "relatorio.pdf").stat().st_size > 10_000
    for img in __import__("re").findall(r"\]\((figuras/[^)]+)\)", TEXTO):
        assert (RAIZ / "relatorio" / img).exists(), img
