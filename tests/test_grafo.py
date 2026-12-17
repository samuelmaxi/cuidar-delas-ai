import json
from dataclasses import replace

from cuidar_delas.grafo import executar_analise
from cuidar_delas.guardrails import DISCLAIMER
from cuidar_delas.ml.dmg import EXEMPLOS_DMG
from cuidar_delas.ml.sop import EXEMPLOS_SOP


def test_jornada_ok(deps):
    e = executar_analise(deps, "dmg", EXEMPLOS_DMG["prioridade_alta"],
                         "tive diabetes gestacional na gravidez anterior", "123")
    assert e["resultado"].positivo and e["termos"] and e["documentos"]
    assert e["explicacao"].endswith(DISCLAIMER)
    (chamada,) = deps.auditoria.chamadas
    assert chamada["acao"] == "analise_ok" and chamada["paciente"].startswith("pac_")
    assert chamada["analise_id"] == e["analise_id"] and chamada["fluxo"] == "dmg"


def test_fatores_publicados_pelo_no_shap(deps):
    e = executar_analise(deps, "dmg", EXEMPLOS_DMG["prioridade_alta"])
    assert e["fatores"] == [
        {"label": f.label, "valor": f.valor, "contribuicao": f.contribuicao}
        for f in e["resultado"].fatores
    ]
    assert all(d.metadata["tema"] == "dmg" for d in e["documentos"])


def test_detalhe_da_auditoria_e_json_puro(deps):
    executar_analise(deps, "dmg", EXEMPLOS_DMG["prioridade_alta"],
                     "tive diabetes gestacional na gravidez anterior", "1")
    detalhe = deps.auditoria.chamadas[0]["detalhe"]
    assert json.loads(json.dumps(detalhe)) == detalhe  # sem default=str
    assert detalhe["resultado"]["rotulo"].endswith("alta") and detalhe["resultado"]["fatores"]
    assert detalhe["termos"][0]["nome"] and detalhe["llm"] == "ollama/qwen2.5:3b"
    assert detalhe["documentos"] and "trecho" not in detalhe["documentos"][0]
    assert detalhe["relato"] == "tive diabetes gestacional na gravidez anterior" and detalhe["explicacao"]


def test_entrada_invalida_pula_para_auditoria(deps):
    e = executar_analise(deps, "sop", {"age": 999})
    assert e["erros_validacao"] and "resultado" not in e
    assert deps.auditoria.chamadas[0]["acao"] == "entrada_rejeitada"
    assert len(deps.auditoria.chamadas) == 1


def test_fluxo_desconhecido_e_entrada_nao_dict(deps):
    assert executar_analise(deps, "tireoide", {})["erros_validacao"]
    assert executar_analise(deps, "dmg", [1, 2])["erros_validacao"]
    assert [c["acao"] for c in deps.auditoria.chamadas] == ["entrada_rejeitada"] * 2


def test_llm_fora_do_ar(deps_llm_quebrado):
    e = executar_analise(deps_llm_quebrado, "dmg", EXEMPLOS_DMG["prioridade_baixa"])
    assert e["resultado"] and e["erro"] and "indisponível" in e["explicacao"]
    assert e["explicacao"].endswith(DISCLAIMER)
    (chamada,) = deps_llm_quebrado.auditoria.chamadas
    assert chamada["acao"] == "analise_erro_llm" and chamada["paciente"] is None


def test_sem_documentos(deps_sem_vetores):
    e = executar_analise(deps_sem_vetores, "sop", EXEMPLOS_SOP["compativel"])
    assert e["documentos"] == [] and e["explicacao"]


def test_prescricao_do_llm_e_sinalizada(deps_llm_prescreve):
    e = executar_analise(deps_llm_prescreve, "sop", EXEMPLOS_SOP["compativel"])
    assert e["alertas_guardrail"]


class _ClassificadorQuebrado:
    def validar(self, entrada):
        return []

    def classificar(self, entrada):
        raise RuntimeError("modelo corrompido")


def test_erro_em_outro_no_audita_analise_erro(deps):
    d = replace(deps, classificadores=lambda fluxo: _ClassificadorQuebrado())
    e = executar_analise(d, "dmg", {"x": 1}, identificador="123")
    assert e["analise_id"] and "modelo corrompido" in e["erro"]
    (chamada,) = d.auditoria.chamadas
    assert chamada["acao"] == "analise_erro" and chamada["paciente"].startswith("pac_")
    assert chamada["detalhe"]["erro"] == e["erro"]
