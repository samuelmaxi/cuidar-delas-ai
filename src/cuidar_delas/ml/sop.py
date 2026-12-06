"""Fluxo de SOP: achados compatíveis com síndrome dos ovários policísticos (features da Fase 2)."""

from pathlib import Path

from cuidar_delas.ml.base import ClassificadorSklearn, Feature

# Mapa snake_case -> coluna do dataset Kaggle (idêntico ao FEATURE_COLUMN_MAP da Fase 2;
# os espaços nas bordas são do arquivo original).
COLUNAS_CSV_SOP: dict[str, str] = {
    "follicle_no_r": "Follicle No. (R)",
    "follicle_no_l": "Follicle No. (L)",
    "skin_darkening": "Skin darkening (Y/N)",
    "hair_growth": "hair growth(Y/N)",
    "weight_gain": "Weight gain(Y/N)",
    "cycle": "Cycle(R/I)",
    "fast_food": "Fast food (Y/N)",
    "pimples": "Pimples(Y/N)",
    "amh": "AMH(ng/mL)",
    "bmi": "BMI",
    "cycle_length": "Cycle length(days)",
    "hair_loss": "Hair loss(Y/N)",
    "age": " Age (yrs)",
    "hip": "Hip(inch)",
    "avg_f_size_l": "Avg. F size (L) (mm)",
    "marriage_status": "Marraige Status (Yrs)",
    "endometrium": "Endometrium (mm)",
    "avg_f_size_r": "Avg. F size (R) (mm)",
    "pulse_rate": "Pulse rate(bpm) ",
    "hb": "Hb(g/dl)",
}

# nome -> (label da Fase 2, mínimo, máximo, tipo); faixa numérica = [min*0.5, max*1.5] dos dados.
# `cycle`: no dataset 2 = regular, 4 (e um 5) = irregular; aqui vira bool "ciclo irregular" (1).
_DEF = {
    "follicle_no_r": ("Número de folículos (ovário direito)", 0, 30, "float"),
    "follicle_no_l": ("Número de folículos (ovário esquerdo)", 0, 33, "float"),
    "skin_darkening": ("Acantose nigricans", 0, 1, "bool"),
    "hair_growth": ("Hirsutismo", 0, 1, "bool"),
    "weight_gain": ("Ganho de peso", 0, 1, "bool"),
    "cycle": ("Padrão do ciclo menstrual (1 = irregular)", 0, 1, "bool"),
    "fast_food": ("Consumo de fast food", 0, 1, "bool"),
    "pimples": ("Acne", 0, 1, "bool"),
    "amh": ("Hormônio Antimülleriano (AMH)", 0.05, 99, "float"),
    "bmi": ("IMC", 6.2, 58.4, "float"),
    "cycle_length": ("Duração do ciclo", 0, 18, "float"),
    "hair_loss": ("Alopecia androgenética", 0, 1, "bool"),
    "age": ("Idade", 10, 72, "float"),
    "hip": ("Circunferência do quadril", 13, 72, "float"),
    "avg_f_size_l": ("Tamanho médio dos folículos (esq.)", 0, 36, "float"),
    "marriage_status": ("Anos de casamento", 0, 45, "float"),
    "endometrium": ("Espessura do endométrio", 0, 27, "float"),
    "avg_f_size_r": ("Tamanho médio dos folículos (dir.)", 0, 36, "float"),
    "pulse_rate": ("Frequência cardíaca", 6.5, 123, "float"),
    "hb": ("Hemoglobina", 4.2, 22.2, "float"),
}
FEATURES_SOP = tuple(Feature(n, *d) for n, d in _DEF.items())

# Casos reais do dataset (linhas 0 e 2 do CSV; `cycle` já codificado, 1 = irregular).
EXEMPLOS_SOP: dict[str, dict] = {
    "compativel": dict(zip(_DEF, [
        15, 13, 0, 0, 0, 0, 1, 1, 6.63, 25.27, 5, 1, 33, 40, 18, 10, 10, 20, 72, 11.8])),
    "nao_compativel": dict(zip(_DEF, [
        3, 3, 0, 0, 0, 0, 1, 0, 2.07, 19.3, 5, 0, 28, 36, 18, 7, 8.5, 18, 78, 10.48])),
}


def criar_classificador_sop(models_dir: Path) -> ClassificadorSklearn:
    return ClassificadorSklearn(
        fluxo="sop",
        features=FEATURES_SOP,
        caminho_modelo=Path(models_dir) / "sop.joblib",
        rotulo_positivo="Achados compatíveis com SOP: sim — requer avaliação médica",
        rotulo_negativo="Achados compatíveis com SOP: não — requer avaliação médica",
    )
