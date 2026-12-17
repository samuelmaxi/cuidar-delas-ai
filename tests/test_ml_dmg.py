import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cuidar_delas.ml.base import ClassificadorSklearn, Feature
from cuidar_delas.ml.dmg import (
    COLUNAS_ESTUDO_DMG,
    EXEMPLOS_DMG,
    FEATURES_DMG,
    criar_classificador_dmg,
)
from cuidar_delas.ml.registry import get_classificador

RAIZ = Path(__file__).parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
import treinar_dmg as treino


def test_contrato_features_batem_com_modelo():
    c = criar_classificador_dmg(Path("models"))
    assert [f.nome for f in c.features] == list(c._modelo.feature_names_in_)
    assert len(FEATURES_DMG) == 15 and list(COLUNAS_ESTUDO_DMG) == [f.nome for f in FEATURES_DMG]


def test_exemplo_alto_tem_prioridade_alta():
    r = get_classificador("dmg").classificar(EXEMPLOS_DMG["prioridade_alta"])
    assert r.positivo and r.rotulo == "Prioridade de triagem de diabetes gestacional: alta"
    assert 0.5 <= r.probabilidade <= 1 and len(r.fatores) == 5


def test_exemplo_baixo_nao_dispensa_a_triagem_universal():
    r = get_classificador("dmg").classificar(EXEMPLOS_DMG["prioridade_baixa"])
    assert not r.positivo and r.rotulo.startswith("Prioridade de triagem de diabetes gestacional: baixa")
    assert "não dispensa a triagem universal" in r.rotulo


def test_imc_e_idade_dominam_a_explicacao():
    # no estudo, IMC e idade respondem por ~2/3 da importância; o exemplo alto deve refletir isso
    r = get_classificador("dmg").classificar(EXEMPLOS_DMG["prioridade_alta"])
    assert {"IMC pré-gestacional (kg/m²)", "Idade da mãe (anos)"} <= {f.label for f in r.fatores}


def test_rotulo_nunca_afirma_diagnostico():
    for ex in EXEMPLOS_DMG.values():
        rotulo = get_classificador("dmg").classificar(ex).rotulo.lower()
        assert "diagnóstico" not in rotulo and "tem diabetes" not in rotulo


def test_validar_fora_de_faixa_e_ausente():
    c = get_classificador("dmg")
    e = dict(EXEMPLOS_DMG["prioridade_baixa"])
    e["imc_pregestacional"] = -1
    del e["idade_mae"]
    erros = c.validar(e)
    assert any("imc_pregestacional" in m for m in erros) and any("idade_mae" in m for m in erros)


def test_raca_e_uma_categoria_so():
    c = get_classificador("dmg")
    e = dict(EXEMPLOS_DMG["prioridade_alta"], raca_negra=1)  # o exemplo já é asiática
    assert any("raca_*" in m for m in c.validar(e))
    assert c.validar(dict(EXEMPLOS_DMG["prioridade_alta"], raca_asiatica=0, raca_negra=1)) == []
    with pytest.raises(ValueError, match="raca_"):
        c.classificar(e)


def test_medicamento_de_fertilidade_exige_tratamento():
    c = get_classificador("dmg")
    e = dict(EXEMPLOS_DMG["prioridade_baixa"], medicamento_fertilidade=1)
    assert any("medicamento_fertilidade" in m for m in c.validar(e))
    assert c.validar({**e, "tratamento_infertilidade": 1}) == []


def test_sem_prenatal_ignora_o_mes_de_inicio():
    # no treino quem não fez pré-natal tem o mês ausente: o mês digitado não pode mudar o escore
    c = get_classificador("dmg")
    base = dict(EXEMPLOS_DMG["prioridade_alta"], sem_prenatal=1)
    p1 = c.classificar({**base, "mes_inicio_prenatal": 1}).probabilidade
    p9 = c.classificar({**base, "mes_inicio_prenatal": 9}).probabilidade
    assert p1 == p9
    com = c.classificar({**EXEMPLOS_DMG["prioridade_alta"], "mes_inicio_prenatal": 9})
    assert com.probabilidade != p9


def test_metricas_registram_recall_e_modelo_escolhido():
    m = json.loads(Path("models/dmg_metrics.json").read_text(encoding="utf-8"))
    assert m["metrica_central"] == "recall_dmg" and len(m["modelos"]) >= 2
    assert m["vencedor"] in m["modelos"] and m["scores_cv"][m["vencedor"]] == max(m["scores_cv"].values())
    # o estudo escolhe a regressão logística: recall alto, precisão baixa, ROC-AUC ~0,70
    lr = m["modelos"]["regressao_logistica"]
    assert 0.6 < lr["teste_recall"] < 0.9 and lr["teste_precisao"] < 0.3
    assert 0.65 < lr["teste_roc_auc"] < 0.75


def _erros_campo(c, nome, valor):
    e = dict(EXEMPLOS_DMG["prioridade_baixa"])
    e[nome] = valor
    return [m for m in c.validar(e) if nome in m]


def test_validar_rejeita_string_nan_e_bool_em_float():
    c = get_classificador("dmg")
    for ruim in ("abc", float("nan"), float("inf"), True):
        assert _erros_campo(c, "imc_pregestacional", ruim), ruim


def test_validar_aceita_escalar_numpy():
    c = get_classificador("dmg")
    assert not _erros_campo(c, "imc_pregestacional", np.float64(23.0))
    assert not _erros_campo(c, "idade_mae", np.int64(30))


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
    c = criar_classificador_dmg(tmp_path)
    with pytest.raises(FileNotFoundError):
        c.classificar(EXEMPLOS_DMG["prioridade_baixa"])


# --- script de treino: leitura do layout de largura fixa do CDC e regras de limpeza do estudo ---

def _linha(**campos) -> bytes:
    linha = [" "] * 330
    for nome, valor in campos.items():
        ini, fim = treino.COLSPECS[nome]
        linha[ini:fim] = valor.rjust(fim - ini)
    return ("".join(linha) + "\n").encode()


def test_treino_le_largura_fixa_e_aplica_as_regras_do_estudo(tmp_path):
    base = {"MAGER": "41", "MRACEHISP": "4", "DMAR": "2", "PRIORLIVE": "01", "PRIORTERM": "00",
            "PRECARE": "00", "BMI": "35.4", "RF_PDIAB": "N", "RF_GDIAB": "Y", "RF_PHYPE": "Y",
            "RF_PPTERM": "N", "RF_INFTR": "N", "RF_FEDRG": "X"}
    linhas = [
        _linha(**base),                                                       # DMG, sem pré-natal
        _linha(**{**base, "RF_GDIAB": "N", "PRECARE": "03", "MRACEHISP": "1", "DMAR": "1",
                  "RF_INFTR": "Y", "RF_FEDRG": "Y", "BMI": "99.9"}),          # IMC ignorado
        _linha(**{**base, "RF_PDIAB": "Y", "RF_GDIAB": "N"}),                 # diabetes prévio: fora
        _linha(**{**base, "RF_GDIAB": "U"}),                                  # alvo ignorado: fora
    ]
    arquivo = tmp_path / "natalidade.txt"
    arquivo.write_bytes(b"".join(linhas))

    X, y = treino.carregar_dados(arquivo, n_linhas=10, passo=1)

    assert list(X.columns) == [f.nome for f in FEATURES_DMG] and list(y) == [1, 0]
    a, b = X.iloc[0], X.iloc[1]
    assert (a.idade_mae, a.imc_pregestacional, a.raca_asiatica, a.estado_civil_solteira) == (
        41, pytest.approx(35.4, abs=1e-5), 1, 1)
    assert a.sem_prenatal == 1 and np.isnan(a.mes_inicio_prenatal)  # 0 = sem pré-natal
    assert a.medicamento_fertilidade == 0                          # "X" sem tratamento vira 0
    assert b.sem_prenatal == 0 and b.mes_inicio_prenatal == 3 and b.medicamento_fertilidade == 1
    assert np.isnan(b.imc_pregestacional)                           # 99,9 = ignorado
    assert b.raca_asiatica == 0 and b.estado_civil_solteira == 0   # referência: branca e casada
