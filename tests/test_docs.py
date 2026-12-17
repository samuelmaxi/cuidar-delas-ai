import json
import re
from pathlib import Path

RAIZ = Path(__file__).parent.parent
README = (RAIZ / "README.md").read_text(encoding="utf-8")
TUTORIAL = (RAIZ / "docs" / "modelo-dmg.md").read_text(encoding="utf-8")
CONTINUIDADE = (RAIZ / "docs" / "continuidade-fases.md").read_text(encoding="utf-8")

# Arquivos que o guia de troca de modelo precisa citar.
ARQUIVOS_DA_SPEC = [
    "notebooks/01_dmg_eda_modelos.ipynb",
    "data/dmg/",
    "models/dmg.joblib",
    "models/dmg_metrics.json",
    "src/cuidar_delas/ml/dmg.py",
    "src/cuidar_delas/api/v1/dmg/schemas.py",
    "ui/app.py",
    "src/cuidar_delas/relato/termos_criticos.yaml",
    "knowledge/",
]
RAIZES_DO_REPO = ("src/", "ui/", "docs/", "models/", "notebooks/", "data/", "knowledge/",
                  "scripts/", "database/", "tests/", ".github/")


def _caminhos(texto: str) -> set[str]:
    return {p for p in re.findall(r"`([^`\s]+)`", texto) if p.startswith(RAIZES_DO_REPO)}


def test_readme_tem_comandos_de_execucao_e_link_do_tutorial():
    for cmd in ("cp .env.example .env", "docker compose up -d",
                "docker compose run --rm api python -m cuidar_delas.rag.ingest",
                "http://localhost:8501"):
        assert cmd in README
    assert "docs/modelo-dmg.md" in README
    assert "docs/continuidade-fases.md" in README


def test_readme_tem_aviso_e_numeros_das_metricas():
    assert "Não faz diagnóstico, não prescreve" in README
    # recall de CV e de teste (4 casas) de cada modelo, de cada fluxo, vêm dos JSONs
    for fluxo in ("dmg", "sop"):
        metricas = json.loads((RAIZ / "models" / f"{fluxo}_metrics.json").read_text(encoding="utf-8"))
        for nome, m in metricas["modelos"].items():
            for chave in ("cv_recall", "teste_recall", "teste_acuracia"):
                assert f"{m[chave]:.4f}" in README, (fluxo, nome, chave)


def test_tutorial_cita_todos_os_arquivos_da_spec():
    for arq in ARQUIVOS_DA_SPEC:
        assert f"`{arq}`" in TUTORIAL, arq


def test_caminhos_citados_existem():
    for texto in (TUTORIAL, README):
        for p in _caminhos(texto):
            assert (RAIZ / p).exists(), p


def test_continuidade_aponta_para_arquivos_que_existem():
    aqui = [p for p in _caminhos(CONTINUIDADE) if p.startswith(("src/cuidar_delas", "ui/",
            "docs/", "models/", "notebooks/", "database/init", "knowledge/", "scripts/",
            ".github/"))]
    assert len(aqui) > 15
    for p in aqui:
        assert (RAIZ / p).exists(), p
