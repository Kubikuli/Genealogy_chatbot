"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           ui/clients.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Cached LLM clients and helpers to get names of currently used models. 
"""


from __future__ import annotations
import streamlit as st

from config.runtime import (
    DB_PATH,
    NLP_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
    resolve_provider_api_key,
    resolve_provider_base_url,
    resolve_provider_model,
)
from core.clients import get_llm_client
from core.sql import get_db_stats


def _build_cached_client(provider: str):
    normalized_provider = provider.strip().lower()
    client_kwargs = {
        "provider": normalized_provider,
        "api_key": resolve_provider_api_key(provider),
        "model": resolve_provider_model(provider),
    }
    base_url = resolve_provider_base_url(provider)
    if base_url is not None:
        client_kwargs["base_url"] = base_url
    return get_llm_client(**client_kwargs)


@st.cache_resource
def cached_sql_client():
    """Factory for SQL generation LLM client, cached for the Streamlit session."""
    return _build_cached_client(SQL_LLM_PROVIDER)


@st.cache_resource
def cached_router_answer_client():
    """Factory for router and answer generation LLM client, cached for the Streamlit session."""
    return _build_cached_client(NLP_LLM_PROVIDER)


def current_sql_llm_name() -> str:
    """Returns a name of the currently selected SQL generation LLM provider and model."""
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({resolve_provider_model(provider)})"
    if provider in {"gpt", "openai"}:
        return f"OpenAI GPT ({resolve_provider_model(provider)})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({resolve_provider_model(provider)})"
    return f"Google Gemini ({resolve_provider_model(provider)})"


def current_router_answer_llm_name() -> str:
    """Returns a name of the currently selected natural language processing LLM provider and model."""
    provider = NLP_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({resolve_provider_model(provider)})"
    if provider in {"gpt", "openai"}:
        return f"OpenAI GPT ({resolve_provider_model(provider)})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({resolve_provider_model(provider)})"
    return f"Google Gemini ({resolve_provider_model(provider)})"


@st.cache_data(show_spinner=False)
def cached_db_stats():
    """Gets basic statistics about the database"""
    return get_db_stats(DB_PATH)
