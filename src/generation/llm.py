"""Build the LLM/embedding clients used by the agents.

Only OpenAI is implemented for now, per project decision - support for
another provider can be added back when actually needed, not before.
"""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config import Settings, get_settings

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def get_chat_llm(
    model: str | None = None,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> BaseChatModel:
    """model/temperature default from settings.yaml but can be overridden
    per call - e.g. the knowledge/report/drug agents pass
    model=settings.llm.clinical_model ("gpt-4o"), while the router can use
    the cheaper settings.llm.chat_model default.

    temperature defaults to 0.0: these are clinical agents that must stick
    to retrieved context, not vary phrasing or facts between calls.
    """
    settings = settings or get_settings()
    if settings.llm.provider != "openai":
        raise NotImplementedError(f"Only 'openai' is wired up right now, got {settings.llm.provider!r}")
    return ChatOpenAI(model=model or settings.llm.chat_model, temperature=temperature)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    settings = settings or get_settings()
    if settings.embedding.provider != "openai":
        raise NotImplementedError(f"Only 'openai' is wired up right now, got {settings.embedding.provider!r}")
    return OpenAIEmbeddings(model=settings.embedding.model)
