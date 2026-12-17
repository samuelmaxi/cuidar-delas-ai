"""Fluxo de DMG: prioridade de triagem de diabetes gestacional (CDC Natality 2023).

O modelo vem do estudo em `notebooks/01_dmg_eda_modelos.ipynb`: regressão logística com 15 variáveis
disponíveis antes da triagem (24ª a 28ª semana). O alvo do estudo é o DMG *diagnosticado* (`RF_GDIAB`).
"""

from pathlib import Path

import numpy as np

from cuidar_delas.ml.base import ClassificadorSklearn, Feature

# nome da API -> (coluna no estudo/CDC, label, mínimo, máximo, tipo). A ordem é a do formulário e a
# das colunas do modelo treinado. Faixas: limites plausíveis, de acordo com o que o CDC registra.
_DEF = [
    ("idade_mae", "MAGER", "Idade da mãe (anos)", 12, 55, "int"),
    ("imc_pregestacional", "BMI", "IMC pré-gestacional (kg/m²)", 12, 70, "float"),
    ("filhos_vivos_anteriores", "PRIORLIVE", "Filhos nascidos vivos anteriores (vivos)", 0, 30,
     "int"),
    ("outros_desfechos_anteriores", "PRIORTERM",
     "Outros desfechos gestacionais anteriores (perdas ou interrupções)", 0, 30, "int"),
    ("parto_prematuro_anterior", "RF_PPTERM", "Parto prematuro anterior", 0, 1, "bool"),
    ("hipertensao_pregestacional", "RF_PHYPE", "Hipertensão pré-gestacional", 0, 1, "bool"),
    ("tratamento_infertilidade", "RF_INFTR", "Tratamento de infertilidade", 0, 1, "bool"),
    ("medicamento_fertilidade", "RF_FEDRG", "Medicamento para fertilidade", 0, 1, "bool"),
    ("sem_prenatal", "SEM_PRENATAL", "Sem pré-natal", 0, 1, "bool"),
    ("mes_inicio_prenatal", "PRECARE", "Mês de início do pré-natal (ignorado se sem pré-natal)",
     1, 10, "int"),
    ("estado_civil_solteira", "EC_Solteira", "Estado civil: solteira (referência: casada)", 0, 1,
     "bool"),
    ("raca_asiatica", "RACA_Asiatica", "Raça: asiática (não hispânica)", 0, 1, "bool"),
    ("raca_negra", "RACA_Negra", "Raça: negra (não hispânica)", 0, 1, "bool"),
    ("raca_hispanica", "RACA_Hispanica", "Origem hispânica", 0, 1, "bool"),
    ("raca_indigena", "RACA_Indigena", "Raça: indígena americana ou nativa do Alasca", 0, 1,
     "bool"),
]
FEATURES_DMG = tuple(Feature(n, label, lo, hi, tipo) for n, _, label, lo, hi, tipo in _DEF)
# nome da API -> coluna do estudo; usado pelo treino para renomear as colunas
COLUNAS_ESTUDO_DMG: dict[str, str] = {n: col for n, col, *_ in _DEF}

_RACAS = ("raca_asiatica", "raca_negra", "raca_hispanica", "raca_indigena")  # referência: branca

# Perfis ilustrativos (não são registros reais): o alto lembra o "caso 1" do notebook (asiática,
# 41 anos, IMC 35, hipertensão crônica); o baixo, o falso negativo do estudo (25 anos, IMC 20).
EXEMPLOS_DMG: dict[str, dict] = {
    "prioridade_alta": {
        "idade_mae": 41, "imc_pregestacional": 35.4, "filhos_vivos_anteriores": 1,
        "outros_desfechos_anteriores": 1, "parto_prematuro_anterior": 1,
        "hipertensao_pregestacional": 1, "tratamento_infertilidade": 0,
        "medicamento_fertilidade": 0, "sem_prenatal": 0, "mes_inicio_prenatal": 2,
        "estado_civil_solteira": 0, "raca_asiatica": 1, "raca_negra": 0, "raca_hispanica": 0,
        "raca_indigena": 0,
    },
    "prioridade_baixa": {
        "idade_mae": 25, "imc_pregestacional": 20.4, "filhos_vivos_anteriores": 0,
        "outros_desfechos_anteriores": 0, "parto_prematuro_anterior": 0,
        "hipertensao_pregestacional": 0, "tratamento_infertilidade": 0,
        "medicamento_fertilidade": 0, "sem_prenatal": 0, "mes_inicio_prenatal": 2,
        "estado_civil_solteira": 0, "raca_asiatica": 0, "raca_negra": 0, "raca_hispanica": 0,
        "raca_indigena": 0,
    },
}


class ClassificadorDMG(ClassificadorSklearn):
    """Acrescenta ao contrato padrão as regras que o treino já assumia nos dados."""

    def validar(self, entrada: dict) -> list[str]:
        erros = super().validar(entrada)
        if erros:
            return erros
        if sum(bool(entrada[r]) for r in _RACAS) > 1:
            erros.append("raca_*: raça/origem é uma só categoria; marque no máximo uma")
        if entrada["medicamento_fertilidade"] and not entrada["tratamento_infertilidade"]:
            erros.append("medicamento_fertilidade: só se aplica com tratamento de infertilidade")
        return erros

    def _proba(self, X):
        # No treino, quem não fez pré-natal tem o mês de início ausente (imputado no pipeline).
        X = X.copy()
        X.loc[X["sem_prenatal"] == 1, "mes_inicio_prenatal"] = np.nan
        return super()._proba(X)


def criar_classificador_dmg(models_dir: Path) -> ClassificadorSklearn:
    return ClassificadorDMG(
        fluxo="dmg",
        features=FEATURES_DMG,
        caminho_modelo=Path(models_dir) / "dmg.joblib",
        rotulo_positivo="Prioridade de triagem de diabetes gestacional: alta",
        rotulo_negativo=("Prioridade de triagem de diabetes gestacional: baixa — "
                         "não dispensa a triagem universal"),
    )
