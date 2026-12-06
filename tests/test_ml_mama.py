import json
from pathlib import Path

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
