"""Chat model setup. LLM_PROVIDER selects Gemini (free tier available) or OpenAI."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.rag.embeddings import require_key


def get_chat_model(settings: Settings) -> BaseChatModel:
    kwargs: dict = {"model": settings.chat_model_name}
    if settings.chat_temperature is not None:
        kwargs["temperature"] = settings.chat_temperature

    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            api_key=require_key(settings.google_api_key, "GOOGLE_API_KEY"),
            max_retries=6,  # backs off and retries when the free-tier rate limit is hit
            **kwargs,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(api_key=require_key(settings.openai_api_key, "OPENAI_API_KEY"), **kwargs)
