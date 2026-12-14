"""Modular LLM provider factory."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config.settings import Settings, get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM provider is required but credentials are missing."""


def create_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Create the configured LangChain chat model instance.

    Raises:
        LLMConfigurationError: If Gemini credentials are missing or placeholder.
    """
    cfg = settings or get_settings()
    if not cfg.has_gemini_credentials():
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not configured. Add a valid key to .env or environment variables."
        )

    return ChatGoogleGenerativeAI(
        model=cfg.gemini_model,
        google_api_key=cfg.gemini_api_key,
        temperature=cfg.llm_temperature,
        timeout=cfg.request_timeout_seconds,
        max_retries=2,
    )
