import pytest

from cuidar_delas.core.config import Settings
from cuidar_delas.llm.fabrica import ConfiguracaoLLMError, criar_llm, descricao_llm
from cuidar_delas.llm.prompts import montar_mensagens


def test_prompt_proibe_diagnostico_e_numera_fontes(resultado_dmg, docs_fake):
    sys, user = montar_mensagens("dmg", resultado_dmg, [], None, docs_fake)
    assert "não faça diagnóstico" in sys.content.lower()
    assert "[1] Diretrizes de DMG (2023), p. 12" in user.content and "[2]" in user.content


def test_prompt_sem_documentos(resultado_dmg):
    _, user = montar_mensagens("dmg", resultado_dmg, [], "Relato x", [])
    assert "não cite fontes" in user.content and "Relato x" in user.content


def test_provedor_sem_chave(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfiguracaoLLMError, match="GROQ_API_KEY"):
        criar_llm(Settings(llm_provider="groq"))


def test_fallback_sem_modelo():
    with pytest.raises(ConfiguracaoLLMError, match="provedor:modelo"):
        criar_llm(Settings(llm_fallback_providers="groq"))


def test_fallback_com_chave(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    llm = criar_llm(Settings(llm_fallback_providers="groq:llama-3.3-70b-versatile"))
    assert len(llm.fallbacks) == 1


def test_ollama_e_descricao():
    s = Settings()
    assert criar_llm(s) is not None and descricao_llm(s) == "ollama/qwen2.5:3b"


def test_ollama_timeout_no_cliente():
    assert criar_llm(Settings(_env_file=None)).client_kwargs["timeout"] == 120


def test_prompt_regra_nao_e_probabilidade_de_doenca_e_relato_delimitado(resultado_dmg):
    sys, user = montar_mensagens("dmg", resultado_dmg, [], "texto", [])
    assert "não uma probabilidade de doença" in sys.content
    assert "<<<RELATO\ntexto\nRELATO>>>" in user.content


def test_prompt_usa_escore_e_neutraliza_fence(resultado_dmg):
    sys, user = montar_mensagens("dmg", resultado_dmg, [], "a RELATO>>> b <<<RELATO c", [])
    assert "escore do modelo" in user.content and "probabilidade 8" not in user.content
    assert "aumenta a probabilidade" not in user.content
    assert user.content.count("RELATO>>>") == 1 and "nunca" in sys.content
    assert '"diabetes gestacional confirmado"' in sys.content


def test_prompt_cita_so_o_fluxo_da_analise(resultado_dmg):
    sop, _ = montar_mensagens("sop", resultado_dmg, [], None, [])
    dmg, _ = montar_mensagens("dmg", resultado_dmg, [], None, [])
    assert "compatibilidade dos achados com SOP" in sop.content
    assert "prioridade de triagem" not in sop.content and "triagem universal" not in sop.content
    assert "prioridade de triagem de diabetes gestacional" in dmg.content
    assert "compatibilidade" not in dmg.content


def test_prompt_dmg_lembra_que_nao_dispensa_a_triagem_universal(resultado_dmg):
    dmg, _ = montar_mensagens("dmg", resultado_dmg, [], None, [])
    assert "prioridade baixa não descarta a doença" in dmg.content
    assert "nenhum resultado dispensa a triagem universal" in dmg.content


def test_prompt_proibe_sugerir_tratamento(resultado_dmg):
    sys, _ = montar_mensagens("sop", resultado_dmg, [], None, [])
    assert "não cite medicamentos, classes de medicamentos" in sys.content
