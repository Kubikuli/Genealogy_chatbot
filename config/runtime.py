"""General runtime settings for chatbot providers and data sources."""

import os
from pathlib import Path

from dotenv import load_dotenv


# Load variables from .env in the project root, regardless of current working directory.
load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))

# Choose providers: "gemini", "groq", or "local"
SQL_LLM_PROVIDER = "gemini"  # for SQL generation
NLP_LLM_PROVIDER = "gemini"   # for router and final answer generation

# API Keys are loaded from environment variables (.env)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY", "")

# Choose model name for each provider. Only models for the selected providers will be used.
# GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = "gemma-3-27b-it"
# GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
# GEMINI_MODEL = "gemma-4-31b-it"
GROQ_MODEL = "llama-3.3-70b-versatile"
LOCAL_MODEL = "./model-gguf/XiYanSQL-QwenCoder-32B-2504.Q4_K_M.gguf"
# LOCAL_MODEL = "./model-gguf/SiriusAI-Text2SQL-32B-v3.Q4_K_M.gguf"

# Based on selected mode, different prompts are send to the model
# - "sql_only": model outputs SQL only
# - "reasoning": model thinks step-by-step and outputs reasoning + SQL
SQL_GENERATION_MODE = "sql_only"

# URL of locally running vLLM server
LOCAL_LLM_URL = "http://localhost:9876/v1"

DB_PATH = "./databases/matriky_frelichov.db"
