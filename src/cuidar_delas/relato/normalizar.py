"""Normalização de texto para comparar termos: sem caixa, sem acento, espaços simples."""

import re
import unicodedata

_ESPACOS = re.compile(r"\s+")


def normalize(texto: str) -> str:
    """``"  Nódulo  NA mama "`` -> ``"nodulo na mama"``."""
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    return _ESPACOS.sub(" ", sem_acento.casefold()).strip()


def contains_phrase(texto_normalizado: str, frase_normalizada: str) -> bool:
    """A frase aparece como palavras inteiras (``"dor"`` não casa ``"dormir"``)."""
    if not frase_normalizada:
        return False
    padrao = rf"(?<!\w){re.escape(frase_normalizada)}(?!\w)"
    return re.search(padrao, texto_normalizado) is not None
