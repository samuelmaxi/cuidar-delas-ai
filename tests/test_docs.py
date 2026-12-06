import re
from pathlib import Path

RAIZ = Path(__file__).parent.parent
README = (RAIZ / "README.md").read_text()
TUTORIAL = (RAIZ / "docs" / "substituir-modelo-leo.md").read_text()
CONTINUIDADE = (RAIZ / "docs" / "continuidade-fases.md").read_text()

# Arquivos da tabela "Como substituir pelo modelo do Leo" da spec.
ARQUIVOS_DA_SPEC = [
    "notebooks/01_mama_eda_modelos.ipynb",
    "data/mama/",
    "models/mama.joblib",
    "models/mama_metrics.json",
    "src/cuidar_delas/ml/mama.py",
    "src/cuidar_delas/api/v1/mama/schemas.py",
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
    assert "docs/substituir-modelo-leo.md" in README
    assert "docs/continuidade-fases.md" in README


def test_readme_tem_aviso_e_numeros_das_metricas():
    assert "Não faz diagnóstico, não prescreve" in README
    assert "0.9386" in README  # acurácia de teste da mama (random forest)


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
