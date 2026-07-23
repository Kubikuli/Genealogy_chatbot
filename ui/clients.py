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
    resolve_llm_provider,
)
from core.clients import get_llm_client
from core.sql import get_db_stats


@st.cache_resource
def cached_sql_client():
    """Factory for SQL generation LLM client, cached for the Streamlit session."""
    provider, model_name, api_key, base_url = resolve_llm_provider(SQL_LLM_PROVIDER)
    client_kwargs = {"provider": provider, "api_key": api_key, "model": model_name}
    if base_url:
        client_kwargs["base_url"] = base_url
    return get_llm_client(**client_kwargs)


@st.cache_resource
def cached_router_answer_client():
    """Factory for router and answer generation LLM client, cached for the Streamlit session."""
    provider, model_name, api_key, base_url = resolve_llm_provider(NLP_LLM_PROVIDER)
    client_kwargs = {"provider": provider, "api_key": api_key, "model": model_name}
    if base_url:
        client_kwargs["base_url"] = base_url
    return get_llm_client(**client_kwargs)

def current_sql_llm_name() -> str:
    """Returns a name of the currently selected SQL generation LLM provider and model."""
    provider, model_name, _, _ = resolve_llm_provider(SQL_LLM_PROVIDER)
    if provider == "groq":
        return f"Groq ({model_name})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({model_name})"
    if provider == "gpt":
        return f"GPT OpenAI ({model_name})"
    return f"Google Gemini ({model_name})"


def current_router_answer_llm_name() -> str:
    """Returns a name of the currently selected natural language processing LLM provider and model."""
    provider, model_name, _, _ = resolve_llm_provider(NLP_LLM_PROVIDER)
    if provider == "groq":
        return f"Groq ({model_name})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({model_name})"
    if provider == "gpt":
        return f"GPT OpenAI ({model_name})"
    return f"Google Gemini ({model_name})"


@st.cache_data(show_spinner=False)
def cached_db_stats():
    """Gets basic statistics about the database"""
    return get_db_stats(DB_PATH)
