"""
Core Text2SQL logic: LLM prompting, SQL execution, and result formatting.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Iterable, List, Optional, Protocol, Sequence, Tuple

from google import genai
from openai import OpenAI

from text2sql_config import (
    NL_ANSWER_PROMPT_TEMPLATE,
    SQL_GENERATION_MODE,
    SQL_FEW_SHOT_EXAMPLES,
    SQL_PROMPT_TEMPLATE,
    SQL_REASONING_PROMPT_TEMPLATE,
)


class LLMClient(Protocol):
    """Protocol for pluggable LLM clients."""

    def generate(self, prompt: str) -> str:
        """Generate a text response for the provided prompt."""


class GeminiClientAdapter:
    """Adapter for Google Gemini client."""

    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
        )
        return (response.text or "").strip()


class GroqClientAdapter:
    """Adapter for Groq client."""

    def __init__(self, api_key: str, model: str) -> None:
        from groq import Groq

        self._client = Groq(api_key=api_key)
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        return (content or "").strip()


class LocalVLLMClientAdapter:
    """Adapter for local vLLM server (OpenAI-compatible)."""

    def __init__(self, model: str, base_url: str) -> None:
        self._client = OpenAI(api_key="local-server", base_url=base_url)
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip()


def get_llm_client(
    provider: str,
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
) -> LLMClient:
    """Get a provider-specific LLM client adapter."""
    normalized_provider = provider.strip().lower()
    if normalized_provider == "gemini":
        return GeminiClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "groq":
        return GroqClientAdapter(api_key=api_key, model=model)
    if normalized_provider == "local":
        return LocalVLLMClientAdapter(model=model, base_url=base_url)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def get_gemini_client(api_key: str, model: str = "gemini-2.5-flash") -> LLMClient:
    """Backward-compatible Gemini client constructor."""
    return GeminiClientAdapter(api_key=api_key, model=model)


def _format_few_shot_block(examples: Sequence[dict]) -> str:
    """Format few-shot examples into a stable Question/SQL block."""
    blocks: List[str] = []
    for index, example in enumerate(examples, start=1):
        question = str(example.get("question", "")).strip()
        sql = str(example.get("sql", "")).strip()
        if not question or not sql:
            continue

        blocks.append(
            "\n".join(
                [
                    f"Example {index}:",
                    f"Question: {question}",
                    "SQL:",
                    sql,
                ]
            )
        )

    return "\n\n".join(blocks)


def _select_sql_prompt_template() -> str:
    mode = SQL_GENERATION_MODE.strip().lower()
    if mode == "reasoning":
        return SQL_REASONING_PROMPT_TEMPLATE
    return SQL_PROMPT_TEMPLATE


def _extract_sql_from_response(response_text: str) -> str:
    text = response_text.strip()

    sql_fenced_blocks = re.findall(r"```sql\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if sql_fenced_blocks:
        return sql_fenced_blocks[-1].strip()

    generic_fenced_blocks = re.findall(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
    for block in reversed(generic_fenced_blocks):
        candidate = block.strip()
        if re.search(r"\b(SELECT|WITH)\b", candidate, flags=re.IGNORECASE):
            return candidate

    statements = [statement.strip() for statement in text.split(";") if statement.strip()]
    sql_like = [
        statement
        for statement in statements
        if re.search(r"\b(SELECT|WITH)\b", statement, flags=re.IGNORECASE)
    ]
    if sql_like:
        return f"{sql_like[-1]};"

    return text


def generate_sql_query(question: str, schema: str, client: LLMClient) -> str:
    """Generate SQL query from a natural language question."""
    prompt = _select_sql_prompt_template().format(
        question=question,
        schema=schema,
        few_shot_block=_format_few_shot_block(SQL_FEW_SHOT_EXAMPLES),
    )

    sql_query = _extract_sql_from_response(client.generate(prompt))

    # Clean up the response - remove markdown code blocks and special tokens
    sql_query = sql_query.strip()

    if sql_query.startswith("```sql"):
        sql_query = sql_query[6:].strip()
    if sql_query.startswith("```"):
        sql_query = sql_query[3:].strip()
    if sql_query.endswith("```"):
        sql_query = sql_query[:-3].strip()

    return sql_query.strip()


def split_sql_queries(query: str) -> List[str]:
    """Split semicolon-separated SQL text into individual statements."""
    return [statement.strip() for statement in query.split(";") if statement.strip()]


def execute_sql_query(
    db_path: str, query: str
) -> Tuple[Optional[List[tuple]], Optional[List[str]], Optional[str]]:
    """Execute SQL query and return results."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        column_names = [description[0] for description in cursor.description]
        conn.close()
        return results, column_names, None
    except Exception as exc:
        return None, None, str(exc)


def format_results(results: Optional[Iterable[Sequence]], column_names: Sequence[str]) -> str:
    """Format SQL results into a readable text."""
    if not results:
        return "No records found."

    formatted_text = ""
    for row in results:
        formatted_text += "\n"
        for col_name, value in zip(column_names, row):
            if value is not None:
                formatted_text += f"{col_name}: {value}\n"

    return formatted_text.strip()


def generate_natural_answer(question: str, sql_results: str, client: LLMClient) -> str:
    """Generate natural language answer from SQL results."""
    prompt = NL_ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        sql_results=sql_results,
    )

    return client.generate(prompt)


def get_db_stats(db_path: str) -> dict:
    """Return counts for the main tables."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM narozeni")
    narozeni_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM svatby")
    svatby_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM umrti")
    umrti_count = cursor.fetchone()[0]
    conn.close()
    total = narozeni_count + svatby_count + umrti_count
    return {
        "total": total,
        "narozeni": narozeni_count,
        "svatby": svatby_count,
        "umrti": umrti_count,
    }
