import json
from pathlib import Path

import numpy as np
import pytest

from cuidar_delas.ml.base import ClassificadorSklearn, Feature
from cuidar_delas.ml.mama import EXEMPLOS_MAMA, criar_classificador_mama
from cuidar_delas.ml.registry import get_classificador


def test_contrato_features_batem_com_modelo():
    c = criar_classificador_mama(Path("models"))
    assert [f.nome for f in c.features] == list(c._modelo.feature_names_in_)


def test_exemplo_alto_tem_prioridade_alta():
    r = get_classificador("mama").classificar(EXEMPLOS_MAMA["prioridade_alta"])
    assert r.positivo and r.rotulo == "Prioridade de investigação: alta"
    assert 0.5 <= r.probabilidade <= 1 and len(r.fatores) == 5


def test_rotulo_nunca_diz_maligno():
    for ex in EXEMPLOS_MAMA.values():
        r = get_classificador("mama").classificar(ex)
        assert "malign" not in r.rotulo.lower() and "benign" not in r.rotulo.lower()


def test_validar_fora_de_faixa_e_ausente():
    c = get_classificador("mama")
    e = dict(EXEMPLOS_MAMA["prioridade_baixa"])
    e["raio_medio"] = -1
    del e["area_media"]
    erros = c.validar(e)
    assert any("raio_medio" in m for m in erros) and any("area_media" in m for m in erros)


def test_metricas_registram_recall():
    m = json.loads(Path("models/mama_metrics.json").read_text())
    assert m["metrica_central"] == "recall_maligno" and len(m["modelos"]) >= 2


def _erros_campo(c, nome, valor):
    e = dict(EXEMPLOS_MAMA["prioridade_baixa"])
    e[nome] = valor
    return [m for m in c.validar(e) if nome in m]


def test_validar_rejeita_string_nan_e_bool_em_float():
    c = get_classificador("mama")
    for ruim in ("abc", float("nan"), float("inf"), True):
        assert _erros_campo(c, "raio_medio", ruim), ruim


def test_validar_aceita_escalar_numpy():
    c = get_classificador("mama")
    assert not _erros_campo(c, "raio_medio", np.float64(13.0))
    assert not _erros_campo(c, "raio_medio", np.int64(13))


def test_validar_tipos_int_e_bool_sem_carregar_modelo(tmp_path):
    feats = (
        Feature("idade", "Idade", 0, 120, "int"),
        Feature("flag", "Flag", 0, 1, "bool"),
    )
    c = ClassificadorSklearn("x", feats, tmp_path / "nao_existe.joblib", "p", "n")
    assert c.validar({"idade": np.int64(30), "flag": True}) == []
    assert c.validar({"idade": 30.0, "flag": 0}) == []
    assert c.validar({"idade": 30.5, "flag": 1})
    assert c.validar({"idade": True, "flag": 1})
    assert c.validar({"idade": 30, "flag": 2})
    assert c.validar({"idade": 30, "flag": float("nan")})


def test_modelo_ausente_levanta_filenotfound(tmp_path):
    c = criar_classificador_mama(tmp_path)
    with pytest.raises(FileNotFoundError):
        c.classificar(EXEMPLOS_MAMA["prioridade_baixa"])
