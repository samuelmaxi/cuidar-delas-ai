"""Baixa os PDFs públicos do catálogo (knowledge/metadados_fontes.json) para knowledge/.

Só grava o que começa com %PDF; falhas são avisadas sem interromper as demais fontes.
Uso: uv run python scripts/baixar_conhecimento.py [--forcar]
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
KNOWLEDGE = RAIZ / "knowledge"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"


def baixar_pdf(url: str, destino: Path, timeout: int = 120) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            dados = r.read()
    except (OSError, ValueError) as e:
        print(f"  falhou: {e}", file=sys.stderr)
        return False
    if not dados.startswith(b"%PDF"):
        print("  falhou: resposta não é PDF (%PDF ausente)", file=sys.stderr)
        return False
    destino.write_bytes(dados)
    return True


def main(pasta: Path = KNOWLEDGE, forcar: bool = False) -> int:
    fontes = json.loads((pasta / "metadados_fontes.json").read_text(encoding="utf-8"))["fontes"]
    ok = 0
    for arquivo, meta in fontes.items():
        destino = pasta / arquivo
        if destino.exists() and not forcar:
            print(f"= {arquivo} (já existe)")
            ok += 1
            continue
        print(f"> {arquivo}")
        ok += baixar_pdf(meta["url"], destino)
    print(f"{ok}/{len(fontes)} fontes disponíveis em {pasta}")
    return 0 if ok == len(fontes) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--forcar", action="store_true")
    sys.exit(main(forcar=ap.parse_args().forcar))
