"""Fluxo de mama: prioridade de investigação (Breast Cancer Wisconsin, 10 features 'mean')."""

from pathlib import Path

from cuidar_delas.ml.base import ClassificadorSklearn, Feature

# nome (snake_case) -> (nome original no dataset, label, mínimo, máximo); faixa = [min*0.5, max*1.5]
_DEF = [
    ("raio_medio", "mean radius", "Raio médio", 3.5, 42.2),
    ("textura_media", "mean texture", "Textura média", 4.9, 58.9),
    ("perimetro_medio", "mean perimeter", "Perímetro médio", 21.9, 282.8),
    ("area_media", "mean area", "Área média", 71.8, 3751.5),
    ("suavidade_media", "mean smoothness", "Suavidade média", 0.026, 0.245),
    ("compacidade_media", "mean compactness", "Compacidade média", 0.01, 0.518),
    ("concavidade_media", "mean concavity", "Concavidade média", 0.0, 0.64),
    ("pontos_concavos_medios", "mean concave points", "Pontos côncavos médios", 0.0, 0.302),
    ("simetria_media", "mean symmetry", "Simetria média", 0.053, 0.456),
    ("dimensao_fractal_media", "mean fractal dimension", "Dimensão fractal média", 0.025, 0.146),
]
FEATURES_MAMA = tuple(Feature(n, label, lo, hi) for n, _, label, lo, hi in _DEF)
NOMES_ORIGINAIS = {orig: n for n, orig, *_ in _DEF}  # usado pelo treino para renomear colunas

# Casos reais do dataset (linhas 0 e 37 do load_breast_cancer).
EXEMPLOS_MAMA: dict[str, dict] = {
    "prioridade_alta": dict(zip(
        [d[0] for d in _DEF],
        [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871],
    )),
    "prioridade_baixa": dict(zip(
        [d[0] for d in _DEF],
        [13.03, 18.42, 82.61, 523.8, 0.08983, 0.03766, 0.02562, 0.02923, 0.1467, 0.05863],
    )),
}


def criar_classificador_mama(models_dir: Path) -> ClassificadorSklearn:
    return ClassificadorSklearn(
        fluxo="mama",
        features=FEATURES_MAMA,
        caminho_modelo=Path(models_dir) / "mama.joblib",
        rotulo_positivo="Prioridade de investigação: alta",
        rotulo_negativo="Prioridade de investigação: baixa",
    )
