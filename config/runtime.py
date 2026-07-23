"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           config/runtime.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Contains general runtime settings for chatbot providers, models and data sources.
"""


import os
from pathlib import Path
from dotenv import load_dotenv


# Load variables from .env in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Choose providers: "google", "groq", "gpt", "local"
SQL_LLM_PROVIDER = "gpt"     # for General agent and Specialized agents SQL generation
NLP_LLM_PROVIDER = "gpt"     # for Router, surname form fixing and final answer generation

# Load API Keys from .env file
GOOGLE_AI_API_KEY = os.getenv("GOOGLE_AI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GPT_API_KEY = os.getenv("GPT_API_KEY", "")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY", "")

# Choose model name for each provider. Only models for the selected providers will be used.
# GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = "gemma-3-27b-it"
# GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
# GEMINI_MODEL = "gemma-4-31b-it"
GROQ_MODEL = "llama-3.3-70b-versatile"
GPT_MODEL = "gpt-5.4"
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
DB_PATH = "./databases/matriky_frelichov.db"


def resolve_llm_provider(provider: str) -> tuple[str, str, str, str | None]:
	"""Resolve provider-specific runtime settings.

	Returns canonical provider id, model name, API key, and optional base URL.
	"""
	normalized_provider = provider.strip().lower()
	if normalized_provider in {"google", "gemini"}:
		canonical_provider = "google"
		model_name = GEMINI_MODEL
		api_key = GOOGLE_AI_API_KEY
		base_url = None
	elif normalized_provider == "groq":
		canonical_provider = "groq"
		model_name = GROQ_MODEL
		api_key = GROQ_API_KEY
		base_url = None
	elif normalized_provider in {"gpt", "openai"}:
		canonical_provider = "gpt"
		model_name = GPT_MODEL
		api_key = GPT_API_KEY
		base_url = None
	elif normalized_provider == "local":
		canonical_provider = "local"
		model_name = LOCAL_MODEL
		api_key = LOCAL_API_KEY
		base_url = LOCAL_LLM_URL
	else:
		raise ValueError(f"Unsupported LLM provider: {provider}")

	if canonical_provider != "local" and (not api_key or api_key == "YOUR_API_KEY_HERE"):
		raise ValueError(
			f"Missing API key for provider '{canonical_provider}'. "
			"Make sure to insert your API key in .env file."
		)

	return canonical_provider, model_name, api_key, base_url
