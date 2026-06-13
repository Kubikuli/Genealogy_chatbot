"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/generation.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    General agent SQL generation and natural language answer generation.
"""


from __future__ import annotations
from typing import Iterable

from config.prompts_general_agents import (
    SQL_FEW_SHOT_BLOCK,
    SQL_PROMPT_TEMPLATE,
    SQL_REASONING_PROMPT_TEMPLATE,
    SQL_REPAIR_PROMPT_TEMPLATE,
)
from config.prompts_shared import (
    NL_ANSWER_PROMPT_TEMPLATE,
    SQL_SURNAME_FIX_PROMPT_TEMPLATE,
)
from config.runtime import (
    SQL_GENERATION_MODE,
    NLP_LLM_PROVIDER,
    resolve_provider_api_key,
    resolve_provider_base_url,
    resolve_provider_model,
)
from .clients import get_llm_client
from .parsing import extract_sql_from_response
from .sql import execute_multi_sql_query
from .types import ChatHistory, LLMClient, ProgressCallback, SQLExecutionOutcome


def select_sql_prompt_template() -> str:
    """Return the SQL prompt template selected by runtime mode."""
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
    """Prompt a selected LLM client to generate a SQL statement from a natural-language question.

    Args:
        question: The natural language question to convert.
        schema: Database schema description to include in the prompt.
        client: LLM client implementing generate().
        chat_history: Optional chat history to pass to the LLM.

    Returns:
        A cleaned SQL string returned by the model.
    """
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
    """Prompt the LLM to repair a previously failing SQL query."""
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
    """Fix forms of surnames inside an SQL query."""
    prompt = SQL_SURNAME_FIX_PROMPT_TEMPLATE.format(
        sql=sql_query,
        question=question,
    )
    nlp_provider = NLP_LLM_PROVIDER.strip().lower()
    nlp_client = get_llm_client(
        provider=nlp_provider,
        api_key=resolve_provider_api_key(nlp_provider),
        model=resolve_provider_model(nlp_provider),
        base_url=resolve_provider_base_url(nlp_provider),
    )
    return extract_sql_from_response(nlp_client.generate(prompt)).strip()


def execute_with_single_reprompt(
    question: str,
    schema: str,
    db_path: str,
    sql_query: str,
    client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """
    Execute sql_query with single possible reprompt in case of failure or 0 results 
    and then possible surname normalization reprompt in case it still returns 0 results.
    """
    final_sql_query = sql_query
    # Initial execution attempt
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    final_total_rows = total_rows
    reprompt_used = False
    surname_fix_used = False

    # If execution failed or returned no rows, attempt a single repair cycle.
    if error or total_rows == 0:
        reprompt_used = True
        if progress_callback:
            progress_callback("specialized_repair")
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
            progress_callback("repaired_exec")
        # Execute repaired query
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
        final_total_rows = total_rows

        # If repaired query still yields no rows, try surname normalization.
        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("surname_fix")
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                surname_fix_used = True
                final_sql_query = extract_sql_from_response(surname_fixed_sql_query).strip()
                if progress_callback:
                    progress_callback("surname_exec")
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
    """
    Prompt selected client for natural language answer.
    And produce a stream of small text chunks forming a continuous natural answer.
    """
    prompt = NL_ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        sql_results=sql_results,
    )

    # If the client supports streaming, delegate to it directly.
    generate_stream = getattr(client, "generate_stream", None)
    if callable(generate_stream):
        yield from generate_stream(prompt, chat_history=chat_history)
        return

    # Fallback: if no streaming support, yield the full answer when finished.
    full_answer = client.generate(prompt, chat_history=chat_history)
    yield full_answer
