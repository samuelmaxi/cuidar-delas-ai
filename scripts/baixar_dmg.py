"""Baixa o arquivo público de nascimentos do CDC (Natality 2023) e extrai em data/dmg/.

O ZIP (≈ 230 MB) usa compressão Deflate64, que o `zipfile` do Python não abre: a extração usa o
7-Zip (≈ 4,9 GB descompactados; precisa estar instalado). Uso: uv run python scripts/baixar_dmg.py
"""

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # treinar_dmg.py mora ao lado, fora do pacote
from treinar_dmg import localizar_arquivo  # mesma regra de busca do treino

URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality/Nat2023us.zip"
DESTINO = Path(__file__).resolve().parent.parent / "data" / "dmg"
ESPACO_MINIMO = 6 * 1024**3  # ZIP + arquivo extraído

CANDIDATOS_7Z = ("7z", "7zz", "7za", r"C:\Program Files\7-Zip\7z.exe")


def achar_7zip() -> str | None:
    for c in CANDIDATOS_7Z:
        exe = shutil.which(c) or (c if os.path.isabs(c) and os.path.exists(c) else None)
        if exe:
            return exe
    return None


def baixar(url: str, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + ".parte")
    with urllib.request.urlopen(url, timeout=300) as r, open(parcial, "wb") as f:
        shutil.copyfileobj(r, f, length=1024 * 1024)
    parcial.replace(destino)  # só vira .zip quando termina: um download cortado não passa por pronto


def extrair(zip_: Path, pasta: Path) -> None:
    exe = achar_7zip()
    if exe is None:
        raise RuntimeError("7-Zip não encontrado. Instale-o (https://www.7-zip.org/) e rode de novo.")
    r = subprocess.run([exe, "x", "-y", f"-o{pasta}", str(zip_)], capture_output=True, text=True,
                       check=False)
    if r.returncode != 0:
        raise RuntimeError(f"Não foi possível extrair o ZIP:\n{r.stderr}")


def main(destino: Path = DESTINO) -> int:
    pasta = destino / "natality_2023"
    if (arquivo := localizar_arquivo(pasta)) is not None:
        print(f"Já existe: {arquivo}")
        return 0
    destino.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destino).free < ESPACO_MINIMO:
        print("Espaço insuficiente: libere ≈ 6 GB.", file=sys.stderr)
        return 1
    zip_ = destino / "Nat2023us.zip"
    if not zip_.exists():
        print("Baixando (≈ 230 MB)...")
        baixar(URL, zip_)
    print("Extraindo com o 7-Zip (≈ 4,9 GB)...")
    pasta.mkdir(parents=True, exist_ok=True)
    extrair(zip_, pasta)
    print(f"Pronto: {localizar_arquivo(pasta)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
