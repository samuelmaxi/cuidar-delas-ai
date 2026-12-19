from cuidar_delas.core.config import Settings


def test_padroes(monkeypatch):
    monkeypatch.delenv("CUIDAR_LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)
    assert s.llm_provider == "groq" and s.llm_model == "openai/gpt-oss-120b"
    assert s.embedding_model == "bge-m3" and s.llm_timeout == 30


def test_env_sobrescreve(monkeypatch):
    monkeypatch.setenv("CUIDAR_LLM_PROVIDER", "ollama")
    assert Settings().llm_provider == "ollama"
