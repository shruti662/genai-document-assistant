"""Chat model setup (OpenAI by default; any LangChain chat model works in the chain)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.rag.embeddings import MissingAPIKeyError


def get_chat_model(settings: Settings) -> BaseChatModel:
    if not settings.openai_api_key or settings.openai_api_key == "your-api-key-here":
        raise MissingAPIKeyError("OPENAI_API_KEY is not set. Copy .env.example to .env.")
    kwargs = {"model": settings.chat_model, "api_key": settings.openai_api_key}
    if settings.chat_temperature is not None:
        kwargs["temperature"] = settings.chat_temperature
    return ChatOpenAI(**kwargs)
