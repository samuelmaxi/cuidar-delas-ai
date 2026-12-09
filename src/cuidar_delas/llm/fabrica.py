"""Fábrica de LLM (Fase 2): provedor principal + fallbacks, sem chamadas de rede na criação."""

import os

import structlog
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from cuidar_delas.core.config import Settings

log = structlog.get_logger()

_PROVEDOR_LC = {
    "ollama": "ollama",
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google_genai",
    "groq": "groq",
}
_VAR_CHAVE = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}


class ConfiguracaoLLMError(Exception):
    """Configuração de LLM inválida ou credencial ausente."""


def _criar_um(provedor: str, modelo: str, settings: Settings) -> BaseChatModel:
    provedor = provedor.strip().lower()
    if provedor not in _PROVEDOR_LC:
        raise ConfiguracaoLLMError(
            f"Provedor de LLM '{provedor}' não suportado. Valores válidos: "
            f"{', '.join(_PROVEDOR_LC)}."
        )
    var = _VAR_CHAVE.get(provedor)
    if var and not os.environ.get(var, "").strip():
        log.error("llm_credencial_ausente", provedor=provedor, variavel=var)
        raise ConfiguracaoLLMError(
            f"O provedor de LLM '{provedor}' está configurado, mas a credencial não foi "
            f"informada. Defina a variável de ambiente '{var}' no seu arquivo .env."
        )
    # ChatOllama ignora `timeout`; o limite vai para o cliente httpx.
    if provedor == "ollama":
        extra = {"base_url": settings.ollama_base_url, "num_predict": 1200,
                 "client_kwargs": {"timeout": settings.llm_timeout}}
    else:
        extra = {"timeout": settings.llm_timeout}
    return init_chat_model(modelo, model_provider=_PROVEDOR_LC[provedor], temperature=0.2, **extra)


def criar_llm(settings: Settings) -> BaseChatModel:
    principal = _criar_um(settings.llm_provider, settings.llm_model, settings)
    fallbacks = []
    for item in (i.strip() for i in settings.llm_fallback_providers.split(",") if i.strip()):
        provedor, sep, modelo = item.partition(":")
        if not sep or not modelo.strip():
            raise ConfiguracaoLLMError(
                f"Fallback '{item}' inválido: use o formato provedor:modelo "
                "(ex.: groq:llama-3.3-70b-versatile)."
            )
        fallbacks.append(_criar_um(provedor, modelo.strip(), settings))
    return principal.with_fallbacks(fallbacks) if fallbacks else principal


def descricao_llm(settings: Settings) -> str:
    return f"{settings.llm_provider}/{settings.llm_model}"
