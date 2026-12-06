"""Auditoria das análises no Postgres, com fallback em arquivo para nunca perder o registro."""
import json
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import structlog
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

log = structlog.get_logger()

ACOES = frozenset({"analise_ok", "analise_erro_llm", "entrada_rejeitada", "analise_erro"})
FALLBACK = Path("logs/auditoria_fallback.jsonl")


class Auditoria:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _conectar(self):
        return psycopg.connect(self.dsn, connect_timeout=3)

    def registrar(
        self, analise_id: str, acao: str, fluxo: str | None, paciente: str | None, detalhe: dict
    ) -> None:
        if acao not in ACOES:
            raise ValueError(f"acao inválida: {acao!r}")
        try:
            with self._conectar() as con:
                con.execute(
                    "INSERT INTO log_auditoria (analise_id, acao, fluxo, paciente, detalhe)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    (analise_id, acao, fluxo, paciente, Jsonb(detalhe, dumps=_dumps)),
                )
        except (psycopg.Error, OSError):
            log.exception("auditoria_banco_falhou", analise_id=analise_id, acao=acao)
            linha = {
                "analise_id": analise_id, "acao": acao, "fluxo": fluxo, "paciente": paciente,
                "detalhe": detalhe, "criado_em": datetime.now(UTC).isoformat(),
            }
            FALLBACK.parent.mkdir(parents=True, exist_ok=True)
            with FALLBACK.open("a", encoding="utf-8") as f:
                f.write(_dumps(linha) + "\n")

    def ultimas(self, n: int = 50) -> list[dict]:
        try:
            with self._conectar() as con, con.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    "SELECT analise_id::text AS analise_id, acao, fluxo, paciente, detalhe,"
                    " criado_em FROM log_auditoria ORDER BY criado_em DESC, id DESC LIMIT %s",
                    (n,),
                )
                return [{**r, "criado_em": r["criado_em"].isoformat()} for r in cur.fetchall()]
        except (psycopg.Error, OSError):
            log.warning("auditoria_leitura_fallback", exc_info=True)
            if not FALLBACK.exists():
                return []
            linhas = FALLBACK.read_text(encoding="utf-8").splitlines()
            return [json.loads(x) for x in reversed(linhas[-n:])] if n > 0 else []


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
