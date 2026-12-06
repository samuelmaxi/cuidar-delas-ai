"""Pseudonimização do identificador da paciente (HMAC-SHA256 com chave secreta).

Mesmo identificador gera o mesmo pseudônimo, mas sem a chave não há como voltar ao
original nem montar tabela de ataque, como seria com um hash puro.
"""

import hashlib
import hmac


def pseudonimizar(identificador: str | None, chave: str) -> str | None:
    if not chave:
        raise ValueError("chave de pseudonimização vazia")
    valor = (identificador or "").strip()
    if not valor:
        return None
    digest = hmac.new(chave.encode(), valor.encode(), hashlib.sha256).hexdigest()
    return f"pac_{digest[:16]}"
