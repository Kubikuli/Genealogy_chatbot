"""General runtime settings for chatbot providers and data sources."""

# Choose providers: "gemini", "groq", or "local"
SQL_LLM_PROVIDER = "local"  # for SQL generation
NLP_LLM_PROVIDER = "gemini"   # for router and final answer generation

# API Keys - Replace with your actual API keys
GEMINI_API_KEY = "AIzaSyDJCTLMOGPSn8NvG1Dx06d1oQwBMeLiyEE"
GROQ_API_KEY = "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"
LOCAL_API_KEY = ""

# Choose model name for each provider. Only models for the selected providers will be used.
# GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = "gemma-3-27b-it"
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
