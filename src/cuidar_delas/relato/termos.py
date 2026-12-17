"""Detecção de termos críticos no relato (texto livre), sem Azure.

Limite conhecido: sem tratamento de negação. "Não tenho diabetes na família" ainda
sinaliza o termo; o `trecho` vai para a profissional, que decide.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml

from cuidar_delas.relato.normalizar import contains_phrase, normalize

Severidade = Literal["alta", "media", "baixa"]
_ORDEM = {"alta": 0, "media": 1, "baixa": 2}
_SENTENCAS = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class TermoDetectado:
    nome: str
    severidade: Severidade
    trecho: str  # sentença original onde o sinônimo casou
    fluxos: tuple[str, ...]


@lru_cache
def _carregar() -> tuple[dict, ...]:
    dados = yaml.safe_load((Path(__file__).parent / "termos_criticos.yaml").read_text("utf-8"))
    return tuple(dados["terms"])


def detectar_termos(texto: str, fluxo: str) -> list[TermoDetectado]:
    """Um item por termo (primeira ocorrência), ordenado alta->baixa e por posição."""
    sentencas = [(s.strip(), normalize(s)) for s in _SENTENCAS.split(texto or "") if s.strip()]
    achados: list[tuple[int, int, TermoDetectado]] = []
    for termo in _carregar():
        if fluxo not in termo["fluxos"]:
            continue
        sinonimos = sorted((normalize(s) for s in termo["synonyms"]), key=len, reverse=True)
        for pos, (original, norm) in enumerate(sentencas):
            if any(contains_phrase(norm, s) for s in sinonimos):
                achados.append((
                    _ORDEM[termo["severity"]],
                    pos,
                    TermoDetectado(termo["name"], termo["severity"], original, tuple(termo["fluxos"])),
                ))
                break
    return [t for _, _, t in sorted(achados, key=lambda a: a[:2])]
