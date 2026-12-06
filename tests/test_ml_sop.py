import json
from pathlib import Path

from cuidar_delas.ml.registry import get_classificador
from cuidar_delas.ml.sop import COLUNAS_CSV_SOP, EXEMPLOS_SOP, FEATURES_SOP, criar_classificador_sop


def test_contrato_features_batem_com_modelo():
    c = criar_classificador_sop(Path("models"))
    assert [f.nome for f in c.features] == list(c._modelo.feature_names_in_)
    assert list(COLUNAS_CSV_SOP) == [f.nome for f in FEATURES_SOP] and len(FEATURES_SOP) == 20


def test_exemplo_compativel_tem_sop_sim():
    r = get_classificador("sop").classificar(EXEMPLOS_SOP["compativel"])
    assert r.positivo and r.rotulo == "Achados compatíveis com SOP: sim — requer avaliação médica"
    assert 0.5 <= r.probabilidade <= 1 and len(r.fatores) == 5


def test_exemplo_nao_compativel_e_rotulo_pede_avaliacao():
    r = get_classificador("sop").classificar(EXEMPLOS_SOP["nao_compativel"])
    assert not r.positivo and r.rotulo.startswith("Achados compatíveis com SOP: não")
    assert "requer avaliação médica" in r.rotulo


def test_validar_fora_de_faixa_e_ausente():
    c = get_classificador("sop")
    e = dict(EXEMPLOS_SOP["nao_compativel"])
    e["bmi"] = -1
    del e["amh"]
    erros = c.validar(e)
    assert any("bmi" in m for m in erros) and any("amh" in m for m in erros)


def test_campo_bool_aceita_0_1_e_rejeita_2():
    c = get_classificador("sop")
    for valor, ok in ((0, True), (1, True), (2, False)):
        e = dict(EXEMPLOS_SOP["nao_compativel"], pimples=valor)
        assert (not [m for m in c.validar(e) if "pimples" in m]) is ok, valor


def test_metricas_registram_recall():
    m = json.loads(Path("models/sop_metrics.json").read_text())
    assert m["metrica_central"] == "recall_sop" and len(m["modelos"]) >= 2
