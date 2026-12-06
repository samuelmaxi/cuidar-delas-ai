"""Contrato dos classificadores clínicos (mama, SOP, ...) e implementação sklearn + SHAP."""

import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Literal, Protocol

import joblib
import pandas as pd
import shap


@dataclass(frozen=True)
class Feature:
    nome: str
    label: str
    minimo: float
    maximo: float
    tipo: Literal["float", "int", "bool"] = "float"


@dataclass
class Fator:
    feature: str
    label: str
    valor: float
    contribuicao: float


@dataclass
class ResultadoClassificacao:
    positivo: bool
    probabilidade: float
    rotulo: str
    fatores: list[Fator]


class ClassificadorClinico(Protocol):
    fluxo: str
    features: tuple[Feature, ...]

    def validar(self, entrada: dict) -> list[str]: ...

    def classificar(self, entrada: dict) -> ResultadoClassificacao: ...


class ClassificadorSklearn:
    """Pipeline sklearn salvo em joblib `{"modelo": pipeline, "fundo_shap": DataFrame}`.

    O artefato só é lido na primeira chamada (carga preguiçosa).
    """

    def __init__(
        self,
        fluxo: str,
        features: tuple[Feature, ...],
        caminho_modelo: Path,
        rotulo_positivo: str,
        rotulo_negativo: str,
        limiar: float = 0.5,
    ):
        self.fluxo = fluxo
        self.features = features
        self.caminho_modelo = Path(caminho_modelo)
        self.rotulo_positivo = rotulo_positivo
        self.rotulo_negativo = rotulo_negativo
        self.limiar = limiar
        self._artefato: dict | None = None
        self._explicador: shap.Explainer | None = None

    def _carregar(self) -> dict:
        if self._artefato is None:
            if not self.caminho_modelo.exists():
                raise FileNotFoundError(
                    f"Modelo do fluxo '{self.fluxo}' não encontrado em {self.caminho_modelo}. "
                    "Rode o script de treino correspondente em scripts/."
                )
            self._artefato = joblib.load(self.caminho_modelo)
        return self._artefato

    @property
    def _modelo(self):
        return self._carregar()["modelo"]

    def _proba(self, X: pd.DataFrame):
        return self._modelo.predict_proba(X)[:, 1]

    def validar(self, entrada: dict) -> list[str]:
        erros = []
        for f in self.features:
            v = entrada.get(f.nome)
            if v is None:
                erros.append(f"{f.nome}: campo obrigatório ausente")
            elif not isinstance(v, Real) or (isinstance(v, bool) and f.tipo != "bool"):
                erros.append(f"{f.nome}: valor não numérico ({v!r})")
            elif not math.isfinite(v):
                erros.append(f"{f.nome}: valor não finito ({v!r})")
            elif f.tipo == "bool" and v not in (0, 1):
                erros.append(f"{f.nome}: esperado verdadeiro/falso (0 ou 1), recebido {v!r}")
            elif f.tipo == "int" and v != int(v):
                erros.append(f"{f.nome}: esperado número inteiro, recebido {v!r}")
            elif f.tipo != "bool" and not f.minimo <= v <= f.maximo:
                erros.append(f"{f.nome}: {v} fora da faixa [{f.minimo}, {f.maximo}]")
        return erros

    def classificar(self, entrada: dict) -> ResultadoClassificacao:
        if erros := self.validar(entrada):
            raise ValueError("; ".join(erros))
        nomes = [f.nome for f in self.features]
        X = pd.DataFrame([{n: float(entrada[n]) for n in nomes}], columns=nomes)
        prob = float(self._proba(X)[0])
        if self._explicador is None:
            fundo = self._carregar()["fundo_shap"]
            self._explicador = shap.Explainer(self._proba, fundo, seed=0)
        contribs = self._explicador(X, silent=True).values[0]
        fatores = sorted(
            (Fator(f.nome, f.label, float(entrada[f.nome]), float(c))
             for f, c in zip(self.features, contribs)),
            key=lambda x: abs(x.contribuicao),
            reverse=True,
        )[:5]
        positivo = prob >= self.limiar
        return ResultadoClassificacao(
            positivo, prob, self.rotulo_positivo if positivo else self.rotulo_negativo, fatores
        )
