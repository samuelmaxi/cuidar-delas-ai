"""Baixa o dataset PCOS do Kaggle (anônimo) e grava data/sop/pcos.csv com as 20 features + alvo."""

from pathlib import Path

import kagglehub
import pandas as pd

from cuidar_delas.ml.sop import COLUNAS_CSV_SOP

DESTINO = Path(__file__).resolve().parent.parent / "data" / "sop" / "pcos.csv"
ALVO = "PCOS (Y/N)"


def baixar(destino: Path = DESTINO) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    pasta = kagglehub.dataset_download("prasoonkottarathil/polycystic-ovary-syndrome-pcos")
    df = pd.read_excel(Path(pasta) / "PCOS_data_without_infertility.xlsx", sheet_name="Full_new")
    df[[ALVO, *COLUNAS_CSV_SOP.values()]].to_csv(destino, index=False)  # nomes originais, com espaços
    return destino


if __name__ == "__main__":
    print(baixar())
