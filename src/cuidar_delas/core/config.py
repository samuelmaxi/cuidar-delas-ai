from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CUIDAR_", env_file=".env", extra="ignore")

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_providers: str = ""
    llm_timeout: int = 30  # por tentativa; o cliente do Groq tenta até 3 vezes (UI espera 150 s)
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    pg_dsn: str = "postgresql://cuidar:cuidar_dev@localhost:5434/cuidar_delas"
    pseudonimo_chave: str = "troque-me"
    models_dir: Path = Path("models")
    knowledge_dir: Path = Path("knowledge")
    azure_speech_key: str = ""
    azure_speech_region: str = ""
    api_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
