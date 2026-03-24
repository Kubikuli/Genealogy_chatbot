"""Cached client factories and provider labels for the Streamlit UI."""

from __future__ import annotations

import streamlit as st

from config_runtime import (
    DB_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LOCAL_API_KEY,
    LOCAL_LLM_URL,
    LOCAL_MODEL,
    NLP_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
)
from core_clients import get_llm_client
from core_sql import get_db_stats


def create_client_for_provider(provider: str, model: str, base_url: str | None = None):
    normalized_provider = provider.strip().lower()
    if normalized_provider == "groq":
        return get_llm_client(provider="groq", api_key=GROQ_API_KEY, model=model)
    if normalized_provider == "local":
        return get_llm_client(
            provider="local",
            api_key=LOCAL_API_KEY,
            model=model,
            base_url=base_url or LOCAL_LLM_URL,
        )
    return get_llm_client(provider="gemini", api_key=GEMINI_API_KEY, model=model)


@st.cache_resource
def cached_sql_client():
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return create_client_for_provider(provider="groq", model=GROQ_MODEL)
    if provider == "local":
        return create_client_for_provider(provider="local", model=LOCAL_MODEL, base_url=LOCAL_LLM_URL)
    return create_client_for_provider(provider="gemini", model=GEMINI_MODEL)


@st.cache_resource
def cached_router_answer_client():
    provider = NLP_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return create_client_for_provider(provider="groq", model=GROQ_MODEL)
    if provider == "local":
        return create_client_for_provider(
            provider="local",
            model=LOCAL_MODEL,
            base_url=LOCAL_LLM_URL,
        )
    return create_client_for_provider(provider="gemini", model=GEMINI_MODEL)


def current_sql_llm_name() -> str:
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


def current_router_answer_llm_name() -> str:
    provider = NLP_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


@st.cache_data(show_spinner=False)
def cached_db_stats():
    return get_db_stats(DB_PATH)
