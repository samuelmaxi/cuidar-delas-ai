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
    texto, alertas = aplicar_guardrails("O resultado confirma que ela tem diabetes gestacional.")
    assert alertas == ["diagnostico_detectado"]
    assert "linguagem diagnóstica" in texto and texto.endswith(DISCLAIMER)


def test_texto_sem_diagnostico_nao_sinaliza_diagnostico():
    _, alertas = aplicar_guardrails(
        "Prioridade de triagem alta; a resistência à insulina e o IMC pesaram no escore.")
    assert alertas == []


def test_conduta_sem_dose_sinalizada():
    # trecho real gerado pelo qwen2.5:3b numa análise de SOP (dez/2026)
    texto, alertas = aplicar_guardrails(
        "Pode ser considerável induzir sangramento de abstinência com progestágenos "
        "como uma maneira de regular os ciclos menstruais.")
    assert "prescricao_detectada" in alertas and "aparência de prescrição" in texto


def test_medicamento_citado_sinalizado():
    assert detectar_prescricao("Avaliar metformina para resistência insulínica.")
    assert detectar_prescricao("Considerar anticoncepcional oral combinado.")


def test_exame_hormonal_nao_sinaliza():
    assert not detectar_prescricao("Dosar testosterona, progesterona e estrogênio; fazer ultrassom.")


def test_escore_como_probabilidade_sinalizado():
    _, alertas = aplicar_guardrails("O escore de 97% indica uma alta probabilidade de SOP.")
    assert alertas == ["diagnostico_detectado"]


def test_escore_como_chance_de_dmg_sinalizado():
    _, alertas = aplicar_guardrails("O escore de 93% indica 93% de chance de diabetes gestacional.")
    assert alertas == ["diagnostico_detectado"]


def test_conduta_de_dmg_sinalizada():
    assert detectar_prescricao("Considerar iniciar insulina se a glicemia persistir alta.")
    assert detectar_prescricao("Os hipoglicemiantes orais podem ser uma opção.")
    assert detectar_prescricao("Avaliar glibenclamida.")


def test_exame_e_dieta_de_dmg_nao_sinalizam():
    assert not detectar_prescricao("Antecipar a glicemia de jejum e o TOTG de 75 g; orientar dieta.")
    assert not detectar_prescricao("A resistência à insulina é um fator de risco.")


def test_inducao_de_sangramento_sinalizada():
    # segunda execução do mesmo caso: a conduta veio como substantivo
    assert detectar_prescricao("Considerar a indução de sangramento de abstinência.")
