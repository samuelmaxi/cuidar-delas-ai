"""Treina o classificador de DMG (CDC Natality 2023), compara modelos e salva artefatos em models/.

Reproduz as decisões do estudo em `notebooks/01_dmg_eda_modelos.ipynb`: amostra sistemática de
200 mil nascimentos, população sem diabetes pré-gestacional, 15 variáveis anteriores à triagem
(sem as que só existem no parto), pré-processamento dentro do pipeline e os hiperparâmetros que o
algoritmo genético do notebook escolheu. O notebook faz o estudo (EDA, seleção, vazamento, equidade);
este script só refaz o treino final, por um comando.

Uso: uv run python scripts/treinar_dmg.py [--arquivo CAMINHO_DO_TXT_DO_CDC]
Os dados vêm de `scripts/baixar_dmg.py` (data/dmg/) ou do `--arquivo`.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cuidar_delas.ml.dmg import COLUNAS_ESTUDO_DMG

RAIZ = Path(__file__).resolve().parent.parent
MODELS = RAIZ / "models"
PASTA_DADOS = RAIZ / "data" / "dmg" / "natality_2023"

SEMENTE = 42
N_LINHAS, PASSO_AMOSTRAGEM = 200_000, 18  # 1 a cada 18 nascimentos, ao longo do arquivo todo
TAMANHO_TESTE, CV_FOLDS = 0.20, 5

# (início, fim) no layout de largura fixa do CDC Natality 2023 (índice 0, fim exclusivo).
COLSPECS = {
    "MAGER": (74, 76), "MRACEHISP": (116, 117), "DMAR": (119, 120), "PRIORLIVE": (170, 172),
    "PRIORTERM": (174, 176), "PRECARE": (223, 225), "BMI": (282, 286), "RF_PDIAB": (312, 313),
    "RF_GDIAB": (313, 314), "RF_PHYPE": (314, 315), "RF_PPTERM": (317, 318),
    "RF_INFTR": (324, 325), "RF_FEDRG": (325, 326),
}
IGNORADOS = {"BMI": [99.9], "PRECARE": [99], "PRIORLIVE": [99], "PRIORTERM": [99]}  # "ignorado"
BINARIAS_YN = ["RF_PDIAB", "RF_GDIAB", "RF_PHYPE", "RF_PPTERM", "RF_INFTR", "RF_FEDRG"]
RACAS = {"1": "Branca", "2": "Negra", "3": "Indigena", "4": "Asiatica", "5": "Havaiana_PI",
         "6": "Mista", "7": "Hispanica", "8": "Ignorada"}  # referência do dummy: Branca
ESTADOS_CIVIS = {"1": "Casada", "2": "Solteira"}  # DMAR vazio vira "Ignorado"
ALVO = "RF_GDIAB"
BINARIAS_ESTUDO = ["RF_PPTERM", "RF_PHYPE", "RF_INFTR", "RF_FEDRG", "SEM_PRENATAL", "EC_Solteira",
                   "RACA_Asiatica", "RACA_Negra", "RACA_Hispanica", "RACA_Indigena"]

# Escolha do notebook (Seção 8.3): score do algoritmo genético, calculado na validação cruzada.
PESOS_SCORE = {"recall": 0.40, "roc_auc": 0.25, "f1": 0.20, "precision": 0.15}
PESO_GAP = 2.0


def localizar_arquivo(pasta: Path = PASTA_DADOS) -> Path | None:
    """Maior .txt/.dat/.asc da pasta: o arquivo de largura fixa do CDC."""
    achados = [p for p in pasta.rglob("*")
               if p.is_file() and p.suffix.lower() in (".txt", ".dat", ".asc")]
    return max(achados, key=lambda p: p.stat().st_size, default=None)


def carregar_dados(arquivo: Path, n_linhas: int = N_LINHAS,
                   passo: int = PASSO_AMOSTRAGEM) -> tuple[pd.DataFrame, pd.Series]:
    """Features com os nomes da API e alvo (1 = DMG diagnosticado), como na Seção 4 do notebook."""
    linhas = []
    with open(arquivo, "rb") as f:
        for i, linha in enumerate(f):
            if i % passo == 0:
                linhas.append(linha)
                if len(linhas) == n_linhas:
                    break
    bruto = pd.read_fwf(io.BytesIO(b"".join(linhas)), colspecs=list(COLSPECS.values()),
                        names=list(COLSPECS), header=None, dtype=str)

    df = pd.DataFrame(index=bruto.index)
    for col in ("MAGER", "BMI", "PRECARE", "PRIORLIVE", "PRIORTERM"):
        serie = pd.to_numeric(bruto[col], errors="coerce")
        df[col] = serie.mask(serie.isin(IGNORADOS.get(col, []))).astype("float32")
    for col in BINARIAS_YN:  # U e X (não se aplica) viram ausente
        df[col] = bruto[col].str.strip().map({"Y": 1.0, "N": 0.0}).astype("float32")
    df["RACA"] = pd.Categorical(bruto["MRACEHISP"].map(RACAS), categories=list(RACAS.values()))
    df["ESTADO_CIVIL"] = pd.Categorical(
        bruto["DMAR"].map(ESTADOS_CIVIS).fillna("Ignorado"),
        categories=[*ESTADOS_CIVIS.values(), "Ignorado"])

    # RF_FEDRG: "X = não se aplica" sem tratamento de infertilidade -> 0 (Seção 4.5)
    sem_infertilidade = df["RF_INFTR"] == 0
    df["RF_FEDRG"] = df["RF_FEDRG"].mask(df["RF_FEDRG"].isna() & sem_infertilidade, 0.0)
    # PRECARE: 0 = sem pré-natal -> flag própria e mês ausente (Seção 4.5)
    df["SEM_PRENATAL"] = (df["PRECARE"] == 0).astype("int8")
    df["PRECARE"] = df["PRECARE"].mask(df["PRECARE"] == 0)

    # População: sem diabetes pré-gestacional e com alvo conhecido (Seção 4.6)
    df = df[(df["RF_PDIAB"] != 1) & df[ALVO].notna()].copy()
    dummies = pd.get_dummies(df[["RACA", "ESTADO_CIVIL"]], prefix=["RACA", "EC"],
                             drop_first=True, dtype="int8")
    df = pd.concat([df.drop(columns=["RACA", "ESTADO_CIVIL"]), dummies], axis=1)

    y = df[ALVO].astype(int)
    X = df[list(COLUNAS_ESTUDO_DMG.values())]
    X.columns = list(COLUNAS_ESTUDO_DMG)  # nomes da API, na ordem do formulário
    return X, y


def montar_preprocessador() -> ColumnTransformer:
    """Numéricas: mediana + z-score; binárias: moda (Seção 7 do notebook)."""
    binarias = [n for n, col in COLUNAS_ESTUDO_DMG.items() if col in BINARIAS_ESTUDO]
    numericas = [n for n in COLUNAS_ESTUDO_DMG if n not in binarias]
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numericas),
        ("bin", SimpleImputer(strategy="most_frequent"), binarias),
    ])


def criar_modelos(ytr: pd.Series) -> dict[str, Pipeline]:
    """Hiperparâmetros otimizados pelo algoritmo genético do notebook (Seção 8.3)."""
    w_bal = (ytr == 0).sum() / (ytr == 1).sum()  # peso da classe positiva no modo "balanced"
    return {
        "regressao_logistica": Pipeline([
            ("preprocessor", montar_preprocessador()),
            ("model", LogisticRegression(max_iter=1000, C=0.001,
                                         class_weight={0: 1.0, 1: 1.25 * w_bal}))]),
        "random_forest": Pipeline([
            ("preprocessor", montar_preprocessador()),
            ("model", RandomForestClassifier(
                n_estimators=150, max_depth=6, min_samples_leaf=400, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1, random_state=SEMENTE))]),
    }


def validar_cruzado(modelo: Pipeline, Xtr: pd.DataFrame, ytr: pd.Series) -> dict:
    scoring = {"roc_auc": "roc_auc", "recall": "recall", "accuracy": "accuracy",
               "f1": make_scorer(f1_score, zero_division=0),
               "precision": make_scorer(precision_score, zero_division=0)}
    cv = cross_validate(clone(modelo), Xtr, ytr, scoring=scoring, return_train_score=True,
                        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEMENTE))
    return {**{k: float(cv[f"test_{k}"].mean()) for k in scoring},
            "gap": float(cv["train_roc_auc"].mean() - cv["test_roc_auc"].mean())}


def score_final(cv: dict, prevalencia: float) -> float:
    """Média ponderada (recall pesa mais) menos o gap de overfitting; abaixo do piso de precisão
    (1,5x a prevalência) o modelo fica em último, para não premiar 'sinalizar todo mundo'."""
    s = sum(p * cv[k] for k, p in PESOS_SCORE.items()) - PESO_GAP * max(cv["gap"], 0)
    return s if cv["precision"] >= 1.5 * prevalencia else s - 1


def treinar(arquivo: Path) -> dict:
    X, y = carregar_dados(arquivo)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TAMANHO_TESTE, stratify=y,
                                          random_state=SEMENTE)
    modelos, metricas, scores = criar_modelos(ytr), {}, {}
    for nome, m in modelos.items():
        cv = validar_cruzado(m, Xtr, ytr)
        m.fit(Xtr, ytr)
        p, prob = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        metricas[nome] = {
            "cv_recall": cv["recall"], "cv_f1": cv["f1"], "cv_precisao": cv["precision"],
            "cv_roc_auc": cv["roc_auc"], "cv_gap_overfitting": cv["gap"],
            "teste_recall": recall_score(yte, p), "teste_precisao": precision_score(yte, p),
            "teste_f1": f1_score(yte, p), "teste_acuracia": accuracy_score(yte, p),
            "teste_roc_auc": roc_auc_score(yte, prob),
        }
        scores[nome] = score_final(cv, float(ytr.mean()))
    vencedor = max(scores, key=scores.get)
    return {"modelos": modelos, "metricas": metricas, "vencedor": vencedor, "scores": scores,
            "n_registros": len(X), "prevalencia": float(y.mean()),
            "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}


def salvar(r: dict, models_dir: Path = MODELS) -> None:
    fig_dir = models_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    venc = r["modelos"][r["vencedor"]]
    fundo = r["Xtr"].sample(50, random_state=SEMENTE)
    joblib.dump({"modelo": venc, "fundo_shap": fundo}, models_dir / "dmg.joblib")
    (models_dir / "dmg_metrics.json").write_text(json.dumps({
        "vencedor": r["vencedor"], "metrica_central": "recall_dmg",
        "criterio_escolha": ("score do notebook na validação cruzada: 0,40·recall + 0,25·ROC-AUC "
                             "+ 0,20·F1 + 0,15·precisão − 2·gap"),
        "scores_cv": r["scores"], "n_registros": r["n_registros"], "prevalencia": r["prevalencia"],
        "modelos": r["metricas"]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for nome, m in r["modelos"].items():
        ConfusionMatrixDisplay.from_predictions(
            r["yte"], m.predict(r["Xte"]), display_labels=["sem DMG", "com DMG"], cmap="Blues")
        plt.title(f"Matriz de confusão: {nome}")
        plt.savefig(fig_dir / f"dmg_confusao_{nome}.png", dpi=120, bbox_inches="tight")
        plt.close()
    amostra = r["Xte"].iloc[:60]
    sv = shap.Explainer(lambda X: venc.predict_proba(X)[:, 1], fundo, seed=0)(amostra, silent=True)
    shap.plots.bar(sv, show=False)
    plt.savefig(fig_dir / "dmg_shap_global.png", dpi=120, bbox_inches="tight")
    plt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arquivo", type=Path, help="TXT de largura fixa do CDC (já extraído)")
    arquivo = ap.parse_args().arquivo or localizar_arquivo()
    if arquivo is None or not Path(arquivo).is_file():
        print("Arquivo do CDC não encontrado. Rode `uv run python scripts/baixar_dmg.py` "
              "ou passe --arquivo.", file=sys.stderr)
        return 1
    resultado = treinar(Path(arquivo))
    salvar(resultado)
    print(resultado["vencedor"], json.dumps(resultado["metricas"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
