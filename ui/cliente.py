"""Cliente HTTP da API Cuidar Delas. Toda falha vira ErroAPI com mensagem legível."""

import httpx


class ErroAPI(Exception):
    def __init__(self, mensagem: str, status: int | None = None, analise_id: str | None = None):
        super().__init__(mensagem)
        self.mensagem, self.status, self.analise_id = mensagem, status, analise_id


def _formatar_detalhe(detalhe) -> str:
    if isinstance(detalhe, list):
        linhas = []
        for e in detalhe:
            campo = ".".join(str(p) for p in e.get("loc", [])[1:]) if isinstance(e, dict) else ""
            msg = e.get("msg", str(e)) if isinstance(e, dict) else str(e)
            linhas.append(f"- {campo}: {msg}" if campo else f"- {msg}")
        return "Dados inválidos:\n" + "\n".join(linhas)
    return str(detalhe)


class ClienteAPI:
    def __init__(self, base_url: str, timeout: float = 150):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _req(self, metodo: str, caminho: str, **kw):
        try:
            r = httpx.request(metodo, self.base_url + caminho, timeout=self.timeout, **kw)
        except httpx.TimeoutException as exc:
            raise ErroAPI("A análise está demorando mais que o esperado; "
                          "confira a aba Auditoria em instantes.", None, None) from exc
        except httpx.HTTPError as exc:
            raise ErroAPI(f"Não foi possível conectar à API em {self.base_url}.") from exc
        if r.is_success:
            return r.json()
        try:
            corpo = r.json()
        except ValueError:
            corpo = {}
        detalhe = corpo.get("detail", r.text) if isinstance(corpo, dict) else r.text
        analise_id = corpo.get("analise_id") if isinstance(corpo, dict) else None
        raise ErroAPI(_formatar_detalhe(detalhe), r.status_code, analise_id)

    def saude(self) -> dict:
        return self._req("GET", "/health")

    def features(self, fluxo: str) -> dict:
        return self._req("GET", f"/api/v1/{fluxo}/features")

    def analisar(self, fluxo: str, dados: dict, relato: str | None = None,
                 identificador: str | None = None) -> dict:
        corpo = {"dados": dados, "relato": relato or None, "identificador": identificador or None}
        return self._req("POST", f"/api/v1/{fluxo}/analise", json=corpo)

    def transcrever(self, arquivo) -> str:
        """arquivo: objeto com .name e .getvalue() (UploadedFile do Streamlit)."""
        return self._req("POST", "/api/v1/transcricao",
                         files={"audio": (arquivo.name, arquivo.getvalue())})["texto"]

    def auditoria(self, n: int = 50) -> list[dict]:
        return self._req("GET", "/api/v1/auditoria", params={"n": n})
