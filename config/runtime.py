"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           config/runtime.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Contains general runtime settings for chatbot providers, models and data sources.
"""
from pathlib import Path
import streamlit as st


# Get project root dir
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Choose providers: "google", "groq", "gpt", "local"
SQL_LLM_PROVIDER = "gpt"     # for General agent and Specialized agents SQL generation
NLP_LLM_PROVIDER = "gpt"     # for Router, surname form fixing and final answer generation

# API keys are loaded from Streamlit secrets.
GOOGLE_AI_API_KEY = st.secrets["GEMINI_API_KEY"]
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
GPT_API_KEY = st.secrets["GPT_API_KEY"]
LOCAL_API_KEY = st.secrets.get("LOCAL_API_KEY", "")

# Choose model name for each provider. Only models for the selected providers will be used.
# GEMINI_MODEL = "gemini-2.5-flash"
# GEMINI_MODEL = "gemma-3-27b-it"
# GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
GEMINI_MODEL = "gemma-4-31b-it"
GROQ_MODEL = "llama-3.3-70b-versatile"
GPT_MODEL = "gpt-5.4-nano"
LOCAL_MODEL = "./model-gguf/XiYanSQL-QwenCoder-32B-2504.Q4_K_M.gguf"
# LOCAL_MODEL = "./model-gguf/SiriusAI-Text2SQL-32B-v3.Q4_K_M.gguf"

# Choose SQL generation mode based for General agent. Based on selected mode, different prompts are send to the model.
# Available modes:
# - "sql_only": model outputs SQL only
# - "reasoning": model outputs chain-of-thought + SQL
SQL_GENERATION_MODE = "sql_only"

# URL of locally running vLLM server
LOCAL_LLM_URL = "http://localhost:9876/v1"

# Path to the database with genealogy data. 
DB_PATH = str(PROJECT_ROOT / "databases" / "matriky_frelichov.db")


def resolve_provider_model(provider: str) -> str:
	"""Return the configured model name for the selected provider."""
	normalized_provider = provider.strip().lower()
	if normalized_provider == "google":
		return GEMINI_MODEL
	if normalized_provider == "groq":
		return GROQ_MODEL
	if normalized_provider in {"gpt", "openai"}:
		return GPT_MODEL
	if normalized_provider == "local":
		return LOCAL_MODEL
	raise ValueError(f"Unsupported LLM provider: {provider}")


def resolve_provider_api_key(provider: str) -> str:
	"""Return the configured API key for the selected provider."""
	normalized_provider = provider.strip().lower()
	if normalized_provider == "google":
		return GOOGLE_AI_API_KEY
	if normalized_provider == "groq":
		return GROQ_API_KEY
	if normalized_provider in {"gpt", "openai"}:
		return GPT_API_KEY
	if normalized_provider == "local":
		return LOCAL_API_KEY
	raise ValueError(f"Unsupported LLM provider: {provider}")


def resolve_provider_base_url(provider: str) -> str | None:
	"""Return the configured base URL for the selected provider, if needed."""
	normalized_provider = provider.strip().lower()
	if normalized_provider == "local":
		return LOCAL_LLM_URL
	return None
