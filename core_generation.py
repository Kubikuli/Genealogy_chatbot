"""Prompt-driven SQL and natural-answer generation helpers."""

from __future__ import annotations

import re
from typing import Iterable

from config_prompts_general_agents import (
    SQL_FEW_SHOT_BLOCK,
    SQL_PROMPT_TEMPLATE,
    SQL_REASONING_PROMPT_TEMPLATE,
    SQL_REPAIR_PROMPT_TEMPLATE,
)
from config_prompts_shared import (
    NL_ANSWER_PROMPT_TEMPLATE,
    SQL_SURNAME_FIX_PROMPT_TEMPLATE,
)
from config_runtime import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    SQL_GENERATION_MODE,
)
from core_clients import get_llm_client
from core_parsing import extract_sql_from_response
from core_sql import execute_multi_sql_query
from core_types import ChatHistory, LLMClient, ProgressCallback, SQLExecutionOutcome


def select_sql_prompt_template() -> str:
    mode = SQL_GENERATION_MODE.strip().lower()
    if mode == "reasoning":
        return SQL_REASONING_PROMPT_TEMPLATE
    return SQL_PROMPT_TEMPLATE


def generate_sql_query(
    question: str,
    schema: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> str:
    """Generate SQL query from a natural language question."""
    prompt = select_sql_prompt_template().format(
        question=question,
        schema=schema,
        few_shot_block=SQL_FEW_SHOT_BLOCK,
    )

    return extract_sql_from_response(client.generate(prompt, chat_history=chat_history)).strip()


def generate_fixed_sql_query(
    question: str,
    schema: str,
    failed_sql_query: str,
    failure_reason: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> str:
    """Generate a repaired SQL query based on a failed/empty-result attempt."""
    repair_prompt = SQL_REPAIR_PROMPT_TEMPLATE.format(
        question=question,
        schema=schema,
        failed_sql_query=failed_sql_query,
        failure_reason=failure_reason,
    )
    return extract_sql_from_response(
        client.generate(repair_prompt, chat_history=chat_history)
    ).strip()


def generate_surname_fixed_sql_query(question: str, sql_query: str) -> str:
    """Use the configured Gemini client to normalize surnames inside SQL."""
    prompt = SQL_SURNAME_FIX_PROMPT_TEMPLATE.format(
        sql=sql_query,
        question=question,
    )
    gemini_client = get_llm_client(
        provider="gemini",
        api_key=GEMINI_API_KEY,
        model=GEMINI_MODEL,
    )
    return extract_sql_from_response(gemini_client.generate(prompt)).strip()


def execute_with_single_reprompt(
    question: str,
    schema: str,
    db_path: str,
    sql_query: str,
    client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """Execute SQL, then on fail/empty perform one repair retry."""
    final_sql_query = sql_query
    if progress_callback:
        progress_callback("Executing SQL query")
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    final_total_rows = total_rows
    reprompt_used = False
    surname_fix_used = False

    if error or total_rows == 0:
        reprompt_used = True
        if progress_callback:
            progress_callback("Repairing SQL query after error/empty results")
        failure_reason = error or "Query executed successfully but returned 0 rows."
        final_sql_query = generate_fixed_sql_query(
            question=question,
            schema=schema,
            failed_sql_query=final_sql_query,
            failure_reason=failure_reason,
            client=client,
            chat_history=chat_history,
        )
        if progress_callback:
            progress_callback("Executing repaired SQL query")
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
        final_total_rows = total_rows

        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("Trying surname normalization fix")
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                surname_fix_used = True
                final_sql_query = extract_sql_from_response(surname_fixed_sql_query).strip()
                if progress_callback:
                    progress_callback("Executing surname-normalized SQL query")
                raw_results, error, final_total_rows = execute_multi_sql_query(db_path, final_sql_query)

    return {
        "sql_query": final_sql_query,
        "executed_sql_trace": final_sql_query,
        "raw_results": raw_results,
        "error": error,
        "no_results": not error and final_total_rows == 0,
        "reprompt_used": reprompt_used,
        "surname_fix_used": surname_fix_used,
    }


def generate_natural_answer_stream(
    question: str,
    sql_results: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> Iterable[str]:
    """Stream natural-language answer chunks from SQL results."""
    prompt = NL_ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        sql_results=sql_results,
    )

    generate_stream = getattr(client, "generate_stream", None)
    if callable(generate_stream):
        yield from generate_stream(prompt, chat_history=chat_history)
        return

    # Fallback keeps progressive UI updates even without provider-level streaming.
    full_answer = client.generate(prompt, chat_history=chat_history)
    for word_with_space in re.findall(r"\S+\s*", full_answer):
        yield word_with_space
