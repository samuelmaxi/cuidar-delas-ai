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
    # medicamentos/classes usados em DMG e SOP; sem dose ainda são conduta medicamentosa
    (r"\b(progest[aá]genos?|anticoncepciona\w*|contraceptiv\w*|metformina|espironolactona"
     r"|ciproterona|clomifeno|letrozol|inositol|glibenclamida|insulinoterapia"
     r"|hipoglicemiantes?|antidiab[eé]ticos?)\b"),
    # "insulina" sozinha aparece em explicações ("resistência à insulina"); só a conduta é sinalizada
    r"\b(iniciar|usar|aplicar|tomar|uso\s+de|inje[cç][aã]o\s+de)\s+(a\s+)?insulina\b",
    r"\bindu(zir|ção|cao)\s+(de\s+|do\s+|o\s+)?sangramento",
    r"\btratamento\s+medicamentoso",
)
AVISO_DIAGNOSTICO = (
    "⚠ Trecho com linguagem diagnóstica foi sinalizado; o resultado é um escore de apoio "
    "(prioridade de triagem ou compatibilidade de achados), não diagnóstico nem "
    "probabilidade de doença."
)

_DOENCAS = r"(diabetes(\s+gestacional)?|dmg|sop)"
_PADROES_DIAGNOSTICO = (
    rf"\b(tem|possui|confirma\w*)\s+{_DOENCAS}\b",
    rf"\b(probabilidade|chance)\s+(\w+\s+){{0,2}}de\s+(ter\s+)?{_DOENCAS}\b",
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
