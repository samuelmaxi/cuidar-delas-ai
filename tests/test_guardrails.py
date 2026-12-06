from cuidar_delas.guardrails import DISCLAIMER, aplicar_guardrails, detectar_prescricao


def test_prescricao_detectada():
    texto, alertas = aplicar_guardrails("Recomendo tomar 500 mg de metformina ao dia.")
    assert alertas and "sinalizado" in texto and texto.endswith(DISCLAIMER)


def test_dose_por_dia_detectada():
    assert detectar_prescricao("Use 10 mg por dia")


def test_texto_limpo_so_ganha_disclaimer():
    texto, alertas = aplicar_guardrails("Os fatores indicam investigação.")
    assert alertas == [] and texto.endswith(DISCLAIMER)


def test_disclaimer_idempotente():
    texto, _ = aplicar_guardrails("Os fatores indicam investigação.")
    assert aplicar_guardrails(texto)[0].count(DISCLAIMER) == 1


def test_garrafas_nao_sinaliza():
    assert not detectar_prescricao("Pode tomar 3 garrafas de água")


def test_linguagem_diagnostica_sinalizada():
    texto, alertas = aplicar_guardrails("O achado é maligno e ela tem câncer.")
    assert alertas == ["diagnostico_detectado"]
    assert "linguagem diagnóstica" in texto and texto.endswith(DISCLAIMER)


def test_texto_sem_diagnostico_nao_sinaliza_diagnostico():
    _, alertas = aplicar_guardrails("Prioridade de investigação alta; avaliar com exame.")
    assert "diagnostico_detectado" not in alertas
