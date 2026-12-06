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
AVISO_DIAGNOSTICO = (
    "⚠ Trecho com linguagem diagnóstica foi sinalizado; o resultado é prioridade de "
    "investigação, não diagnóstico."
)

_PADROES_DIAGNOSTICO = (
    r"\bmalign\w*",
    r"\bbenign\w*",
    r"\b(tem|possui|confirma\w*)\s+(c[aâ]ncer|sop)\b",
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
    if any(re.search(p, corpo.lower()) for p in _PADROES_DIAGNOSTICO):
        alertas.append("diagnostico_detectado")
        corpo += f"\n\n{AVISO_DIAGNOSTICO}"
    return f"{corpo}\n\n{DISCLAIMER}", alertas
