"""Treina o classificador de mama (Wisconsin), compara modelos e salva artefatos em models/."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cuidar_delas.ml.mama import FEATURES_MAMA, NOMES_ORIGINAIS

MODELS = Path(__file__).resolve().parent.parent / "models"
NOMES = [f.nome for f in FEATURES_MAMA]


def carregar_dados() -> tuple[pd.DataFrame, pd.Series]:
    """10 features 'mean' com nomes snake_case; alvo 1 = maligno (inverte o target do sklearn)."""
    d = load_breast_cancer(as_frame=True)
    X = d.data[list(NOMES_ORIGINAIS)].rename(columns=NOMES_ORIGINAIS)
    return X, 1 - d.target


def criar_modelos() -> dict[str, Pipeline]:
    return {
        "regressao_logistica": Pipeline(
            [("escala", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "random_forest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42))]),
    }


def treinar() -> dict:
    X, y = carregar_dados()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    modelos, metricas = criar_modelos(), {}
    for nome, m in modelos.items():
        s = cross_validate(m, Xtr, ytr, cv=cv, scoring=["recall", "f1"])
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        metricas[nome] = {
            "cv_recall": float(s["test_recall"].mean()), "cv_f1": float(s["test_f1"].mean()),
            "teste_recall": recall_score(yte, p), "teste_precisao": precision_score(yte, p),
            "teste_f1": f1_score(yte, p), "teste_acuracia": accuracy_score(yte, p),
        }
    vencedor = max(metricas, key=lambda n: metricas[n]["cv_recall"])
    return {"modelos": modelos, "metricas": metricas, "vencedor": vencedor,
            "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}


def salvar(r: dict, models_dir: Path = MODELS) -> None:
    fig_dir = models_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    venc = r["modelos"][r["vencedor"]]
    fundo = r["Xtr"].sample(50, random_state=42)
    joblib.dump({"modelo": venc, "fundo_shap": fundo}, models_dir / "mama.joblib")
    (models_dir / "mama_metrics.json").write_text(json.dumps(
        {"vencedor": r["vencedor"], "metrica_central": "recall_maligno", "modelos": r["metricas"]},
        indent=2))
    for nome, m in r["modelos"].items():
        ConfusionMatrixDisplay.from_predictions(
            r["yte"], m.predict(r["Xte"]), display_labels=["baixa", "alta"], cmap="Blues")
        plt.title(f"Matriz de confusão: {nome}")
        plt.savefig(fig_dir / f"mama_confusao_{nome}.png", dpi=120, bbox_inches="tight")
        plt.close()
    amostra = r["Xte"].iloc[:60]
    sv = shap.Explainer(lambda X: venc.predict_proba(X)[:, 1], fundo, seed=0)(amostra, silent=True)
    shap.plots.bar(sv, show=False)
    plt.savefig(fig_dir / "mama_shap_global.png", dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    resultado = treinar()
    salvar(resultado)
    print(resultado["vencedor"], json.dumps(resultado["metricas"], indent=2))
