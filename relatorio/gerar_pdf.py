"""Gera relatorio.pdf a partir de relatorio.md.

Uso: uv run --with weasyprint --with markdown python relatorio/gerar_pdf.py
"""

from pathlib import Path

import markdown
from weasyprint import HTML

AQUI = Path(__file__).parent
CSS = """
@page { size: A4; margin: 2cm; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
body { font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #222; }
h1, h2, h3 { color: #7B3FA0; }
h1 { font-size: 20pt; } h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #7B3FA0; }
h3 { font-size: 11.5pt; }
table { border-collapse: collapse; width: 100%; margin: 0.8em 0; font-size: 8.5pt; }
th, td { border: 1px solid #999; padding: 3px 5px; text-align: left; vertical-align: top; }
th { background: #efe6f5; }
blockquote { border-left: 3px solid #7B3FA0; margin: 1em 0; padding: 0.2em 1em; background: #f7f2fa; }
code { font-size: 8.5pt; background: #f2f2f2; }
img { max-width: 48%; height: auto; }
tr, img { page-break-inside: avoid; }
"""


def main() -> None:
    corpo = markdown.markdown((AQUI / "relatorio.md").read_text(encoding="utf-8"),
                              extensions=["tables", "attr_list"])
    html = f'<html lang="pt-BR"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{corpo}</body></html>'
    HTML(string=html, base_url=str(AQUI)).write_pdf(AQUI / "relatorio.pdf")


if __name__ == "__main__":
    main()
