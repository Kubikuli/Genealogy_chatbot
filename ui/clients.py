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
    GOOGLE_AI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LOCAL_API_KEY,
    LOCAL_LLM_URL,
    LOCAL_MODEL,
    NLP_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
)
from core.clients import get_llm_client
from core.sql import get_db_stats


@st.cache_resource
def cached_sql_client():
    """Factory for SQL generation LLM client, cached for the Streamlit session."""
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return get_llm_client(provider="groq", api_key=GROQ_API_KEY, model=GROQ_MODEL)
    if provider == "local":
        return get_llm_client(
            provider="local",
            api_key=LOCAL_API_KEY,
            model=LOCAL_MODEL,
            base_url=LOCAL_LLM_URL,
        )
    return get_llm_client(provider="google", api_key=GOOGLE_AI_API_KEY, model=GEMINI_MODEL)


@st.cache_resource
def cached_router_answer_client():
    """Factory for router and answer generation LLM client, cached for the Streamlit session."""
    provider = NLP_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return get_llm_client(provider="groq", api_key=GROQ_API_KEY, model=GROQ_MODEL)
    if provider == "local":
        return get_llm_client(
            provider="local",
            api_key=LOCAL_API_KEY,
            model=LOCAL_MODEL,
            base_url=LOCAL_LLM_URL,
        )
    return get_llm_client(provider="google", api_key=GOOGLE_AI_API_KEY, model=GEMINI_MODEL)

def current_sql_llm_name() -> str:
    """Returns a name of the currently selected SQL generation LLM provider and model."""
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


def current_router_answer_llm_name() -> str:
    """Returns a name of the currently selected natural language processing LLM provider and model."""
    provider = NLP_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


@st.cache_data(show_spinner=False)
def cached_db_stats():
    """Gets basic statistics about the database"""
    return get_db_stats(DB_PATH)
