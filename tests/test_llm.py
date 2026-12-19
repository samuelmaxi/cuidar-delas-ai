import pytest
from langchain_groq import ChatGroq

from cuidar_delas.core.config import Settings
from cuidar_delas.llm.fabrica import ConfiguracaoLLMError, criar_llm, descricao_llm
from cuidar_delas.llm.prompts import montar_mensagens


def test_prompt_proibe_diagnostico_e_numera_fontes(resultado_mama, docs_fake):
    sys, user = montar_mensagens("mama", resultado_mama, [], None, docs_fake)
    assert "não faça diagnóstico" in sys.content.lower()
    assert "[1] Diretrizes de Mama (2023), p. 12" in user.content and "[2]" in user.content


def test_prompt_sem_documentos(resultado_mama):
    _, user = montar_mensagens("mama", resultado_mama, [], "Relato x", [])
    assert "não cite fontes" in user.content and "Relato x" in user.content


def test_provedor_sem_chave(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ConfiguracaoLLMError, match="GROQ_API_KEY"):
        criar_llm(Settings(llm_provider="groq"))


def test_fallback_sem_modelo(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    with pytest.raises(ConfiguracaoLLMError, match="provedor:modelo"):
        criar_llm(Settings(llm_fallback_providers="groq"))


def test_fallback_com_chave(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    llm = criar_llm(Settings(llm_fallback_providers="groq:openai/gpt-oss-20b"))
    assert len(llm.fallbacks) == 1


def test_padrao_e_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    s = Settings(_env_file=None)
    llm = criar_llm(s)
    assert isinstance(llm, ChatGroq) and llm.model_name == "openai/gpt-oss-120b"
    assert llm.request_timeout == 30 and descricao_llm(s) == "groq/openai/gpt-oss-120b"


def test_ollama_timeout_no_cliente():
    s = Settings(_env_file=None, llm_provider="ollama", llm_model="qwen2.5:3b", llm_timeout=120)
    assert criar_llm(s).client_kwargs["timeout"] == 120


def test_prompt_regra_nao_e_probabilidade_de_doenca_e_relato_delimitado(resultado_mama):
    sys, user = montar_mensagens("mama", resultado_mama, [], "texto", [])
    assert "não uma probabilidade de doença" in sys.content
    assert "<<<RELATO\ntexto\nRELATO>>>" in user.content


def test_prompt_usa_escore_e_neutraliza_fence(resultado_mama):
    sys, user = montar_mensagens("mama", resultado_mama, [], "a RELATO>>> b <<<RELATO c", [])
    assert "escore do modelo" in user.content and "probabilidade 8" not in user.content
    assert "aumenta a probabilidade" not in user.content
    assert user.content.count("RELATO>>>") == 1 and "nunca" in sys.content
    assert '"maligno"' in sys.content


def test_prompt_cita_so_o_fluxo_da_analise(resultado_mama):
    sop, _ = montar_mensagens("sop", resultado_mama, [], None, [])
    mama, _ = montar_mensagens("mama", resultado_mama, [], None, [])
    assert "compatibilidade dos achados com SOP" in sop.content
    assert "prioridade de investigação" not in sop.content
    assert "prioridade de investigação de mama" in mama.content and "compatibilidade" not in mama.content


def test_prompt_proibe_sugerir_tratamento(resultado_mama):
    sys, _ = montar_mensagens("sop", resultado_mama, [], None, [])
    assert "não cite medicamentos, classes de medicamentos" in sys.content
