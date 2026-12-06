"""Guardrails pós-geração (Fase 3): sinaliza prescrição e anexa o aviso obrigatório."""

import re

DISCLAIMER = (
    "A Cuidar Delas AI é uma ferramenta de apoio. Não faz diagnóstico, não prescreve e "
    "não substitui a decisão da profissional responsável."
)
AVISO_PRESCRICAO = (
    "⚠ Trecho com aparência de prescrição foi sinalizado. Nenhuma conduta medicamentosa "
    "deve ser seguida sem avaliação médica."
)

_PADROES_PRESCRICAO_DIRETA = (
    r"\bprescrev\w*",
    r"\btomar\s+\d+\s*(mg|g|mcg|ui)\b",
    r"\bdose\s+(recomendada\s+de\s+\d+|de\s+\d+\s*(mg|g|mcg|ui))",
    r"\bposologia",
    r"\b\d+\s*(mg|mcg|ui)\b.*\b(ao dia|por dia|de \d+ em \d+)",
)


def detectar_prescricao(texto: str) -> bool:
    t = (texto or "").lower()
    return any(re.search(p, t) for p in _PADROES_PRESCRICAO_DIRETA)


def aplicar_guardrails(texto: str) -> tuple[str, list[str]]:
    alertas = []
    corpo = texto.removesuffix(DISCLAIMER).rstrip()
    if detectar_prescricao(corpo):
        alertas.append("prescricao_detectada")
        corpo += f"\n\n{AVISO_PRESCRICAO}"
    return f"{corpo}\n\n{DISCLAIMER}", alertas
