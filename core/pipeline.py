"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/pipeline.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Routing and Specialized agent orchestration for the chatbot.
                (General agent and final answer generation are in core/generation module.)
"""


from __future__ import annotations
import json
import re
from typing import Tuple

from config.prompts_shared import ROUTER_PROMPT_TEMPLATE
from config.prompts_specialized import (
    SQL_SPECIALIZED_REPAIR_PROMPT_TEMPLATE,
    SQL_SPECIALIZED_PROMPT_TEMPLATE,
)
from .generation import (
    execute_with_single_reprompt,
    generate_sql_query,
    generate_surname_fixed_sql_query,
)
from .parsing import (
    extract_json_from_response,
    extract_sql_from_response,
    extract_where_filters,
)
from .sql import execute_multi_sql_query
from config.specialized_templates_and_helpers import (
    OUT_OF_SCOPE_MESSAGE,
    SPECIALIZED_AGENT_RESULT_DESCRIPTIONS,
    SPECIALIZED_AGENT_SECTION_LABELS,
    SPECIALIZED_SQL_TEMPLATES,
)
from .types import (
    AgentRouteDecision,
    ChatHistory,
    LLMClient,
    ProgressCallback,
    RoutedPipelineOutcome,
    SQLExecutionOutcome,
)


def _rename_specialized_result_sections(agent_name: str, raw_results: str) -> str:
    """
    Renames generic multi-query result section headers to 
    more appropriate labels for model generating final answer.
    If no special labels are defined for the agent, returns the results unmodified.
    """
    section_labels = SPECIALIZED_AGENT_SECTION_LABELS.get(agent_name)
    if not section_labels:
        return raw_results

    def _replace_header(match: re.Match[str]) -> str:
        """
        Map a numbered result section a more appropriate label.
        For example: "Results 1 (Rows: 5):" -> "Parent person records (Rows: 5):"
        """
        section_index = int(match.group(1))
        section_label = section_labels.get(section_index, f"Results {section_index}")
        suffix = match.group(2) or ""
        return f"{section_label}{suffix}:"

    return re.sub(
        # Matches for example: Results 1 (Results + digit and any number of spaces)
        r"^Results\s+(\d+)\s*(\([^)]*\))?:\s*$",
        _replace_header,
        raw_results,
        flags=re.MULTILINE,
    )


def _format_specialized_results(agent_name: str, raw_results: str) -> str:
    """Attach semantic context of results so answer generation understands the results better."""
    cleaned_results = raw_results.strip()
    if not cleaned_results:
        return raw_results

    labeled_results = _rename_specialized_result_sections(agent_name, cleaned_results)
    description = SPECIALIZED_AGENT_RESULT_DESCRIPTIONS.get(
        agent_name,
        "The output contains records retrieved by a specialized genealogy agent.",
    )
    return (
        f"Specialized retrieval agent: {agent_name}\n"
        f"What the retrieved data represents: {description}\n\n"
        f"{labeled_results}"
    )


def _generate_specialized_sql_from_template(
    question: str,
    schema: str,
    sql_template: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> Tuple[str, str]:
    """
    Generates SQL filters and insert them into the specialized template.

    Args:
        question (str): user's question in natural language
        schema (str): database schema
        sql_template (str): selected specialized SQL template
        client (LLMClient): LLM client for generating SQL
        chat_history (ChatHistory | None, optional): chat history. Defaults to None.

    Returns:
        Tuple[str, str]: the full resulting SQL query and the separate extracted filters
    """
    prompt = SQL_SPECIALIZED_PROMPT_TEMPLATE.format(
        schema=schema,
        question=question,
        sql_template=sql_template,
    )
    generated = extract_sql_from_response(
        client.generate(prompt, chat_history=chat_history)
    ).strip()
    filters = extract_where_filters(generated)

    final_sql = sql_template.replace("__FILTERS__", filters)
    return final_sql, filters


def generate_fixed_specialized_filters(
    question: str,
    schema: str,
    failed_filters: str,
    failure_reason: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> str:
    """Tries to repair Specialized agent WHERE filters only."""
    repair_prompt = SQL_SPECIALIZED_REPAIR_PROMPT_TEMPLATE.format(
        question=question,
        schema=schema,
        failed_filters=failed_filters,
        failure_reason=failure_reason,
    )
    generated = extract_sql_from_response(
        client.generate(repair_prompt, chat_history=chat_history)
    ).strip()
    return extract_where_filters(generated)


def _run_specialized_sql_agent(
    agent_name: str,
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """
    Run a specialized agent with its template, repair filters if needed, and 
    try surname normalization as last resort.

    Args:
        agent_name (str): chosen specialized agent name
        question (str): user's question in natural language
        schema (str): database schema
        db_path (str): path to the SQLite database file
        sql_client (LLMClient): LLM client for generating SQL and repairs
        progress_callback (ProgressCallback, optional): progress callback function. Defaults to None.
        chat_history (ChatHistory | None, optional): chat history. Defaults to None.

    Returns:
        SQLExecutionOutcome: the outcome of the SQL execution, results or error etc with details
    """
    sql_template = SPECIALIZED_SQL_TEMPLATES[agent_name]
    if progress_callback:
        progress_callback("specialized_sql_gen")
    # Generate the initial specialized query using the agent-specific template
    final_sql_query, current_filters = _generate_specialized_sql_from_template(
        question=question,
        schema=schema,
        sql_template=sql_template,
        client=sql_client,
        chat_history=chat_history,
    )

    if progress_callback:
        progress_callback("sql_exec")
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    final_total_rows = total_rows
    reprompt_used = False
    surname_fix_used = False

    if error or total_rows == 0:
        reprompt_used = True
        if progress_callback:
            progress_callback("specialized_repair")
        failure_reason = error or "Query executed successfully but returned 0 rows."
        # Repair only the WHERE filters
        current_filters = generate_fixed_specialized_filters(
            question=question,
            schema=schema,
            failed_filters=current_filters,
            failure_reason=failure_reason,
            client=sql_client,
            chat_history=chat_history,
        )
        final_sql_query = sql_template.replace("__FILTERS__", current_filters)
        if not final_sql_query.endswith(";"):
            final_sql_query = f"{final_sql_query};"
        if progress_callback:
            progress_callback("repaired_exec")
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
        final_total_rows = total_rows

        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("surname_fix")
            # Try surname form fixing as another repair attempt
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
        "raw_results": _format_specialized_results(agent_name, raw_results),
        "error": error,
        "no_results": not error and final_total_rows == 0,
        "reprompt_used": reprompt_used,
        "surname_fix_used": surname_fix_used,
    }


def _route_question_to_agent(
    question: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> AgentRouteDecision:
    """
    Call the router LLM and return its decision.
    Necessary for testing.

    Args:
        question (str): user's question in natural language
        client (LLMClient): LLM client for generating the routing decision
        chat_history (ChatHistory | None, optional): chat history. Defaults to None.

    Returns:
        AgentRouteDecision: the chosen agent name, with details
    """
    prompt = ROUTER_PROMPT_TEMPLATE.format(question=question)
    response_text = client.generate(prompt, chat_history=chat_history)

    try:
        parsed = json.loads(extract_json_from_response(response_text))
    except Exception:
        return {
            "agent": "default_sql_agent",
            "confidence_score": 0.0,
            "reasoning": "Router response could not be parsed as JSON.",
            "args": {},
        }

    agent = str(parsed.get("agent", "default_sql_agent")).strip() or "default_sql_agent"
    confidence_raw = parsed.get("confidence_score", 0.0)
    try:
        confidence_score = float(confidence_raw)
    except (TypeError, ValueError):
        confidence_score = 0.0
    confidence_score = max(0.0, min(1.0, confidence_score))

    reasoning = str(parsed.get("reasoning", "")).strip()
    return {
        "agent": agent,
        "confidence_score": confidence_score,
        "reasoning": reasoning,
        "args": {},
    }


def _run_default_sql_agent(
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """Generate a general SQL query and execute the standard repair flow."""
    if progress_callback:
        progress_callback("sql_gen")
    initial_sql = generate_sql_query(
        question=question,
        schema=schema,
        client=sql_client,
        chat_history=chat_history,
    )
    if progress_callback:
        progress_callback("sql_exec")
    return execute_with_single_reprompt(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_query=initial_sql,
        client=sql_client,
        progress_callback=progress_callback,
        chat_history=chat_history,
    )


def run_routed_pipeline(
    question: str,
    schema: str,
    db_path: str,
    router_client: LLMClient,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> RoutedPipelineOutcome:
    """
    Routes the question, runs the selected agent, and returns detailed results. 
    If Specialized agent fails to get any results, falls back to General agent.


    Args:
        question (str): user's question in natural language
        schema (str): database schema
        db_path (str): path to the database
        router_client (LLMClient): LLM client for generating the routing decision
        sql_client (LLMClient): LLM client for generating SQL queries
        progress_callback (ProgressCallback, optional): callback function for progress updates. Defaults to None.
        chat_history (ChatHistory | None, optional): _description_. Defaults to None.

    Returns:
        RoutedPipelineOutcome: the outcome of the entire pipeline, including details about generating and execution.
    """
    if progress_callback:
        progress_callback("routing")
    route = _route_question_to_agent(
        question=question,
        client=router_client,
        chat_history=chat_history,
    )
    selected_agent = route["agent"].strip().lower()
    route_confidence = route["confidence_score"]
    route_reasoning = route["reasoning"]

    if selected_agent == "out_of_scope_agent":
        return {
            "agent_used": "out_of_scope_agent",
            "route_confidence_score": route_confidence,
            "route_reasoning": route_reasoning,
            "fallback_used": False,
            "sql_query": "",
            "executed_sql_trace": "",
            "raw_results": OUT_OF_SCOPE_MESSAGE,
            "error": "",
            "no_results": False,
            "reprompt_used": False,
            "surname_fix_used": False,
        }

    if selected_agent in SPECIALIZED_SQL_TEMPLATES:
        specialized_outcome = _run_specialized_sql_agent(
            agent_name=selected_agent,
            question=question,
            schema=schema,
            db_path=db_path,
            sql_client=sql_client,
            progress_callback=progress_callback,
            chat_history=chat_history,
        )
        if not specialized_outcome["error"] and not specialized_outcome["no_results"]:
            return {
                "agent_used": selected_agent,
                "route_confidence_score": route_confidence,
                "route_reasoning": route_reasoning,
                "fallback_used": False,
                "sql_query": specialized_outcome["sql_query"],
                "executed_sql_trace": specialized_outcome["executed_sql_trace"],
                "raw_results": specialized_outcome["raw_results"],
                "error": specialized_outcome["error"],
                "no_results": specialized_outcome["no_results"],
                "reprompt_used": specialized_outcome["reprompt_used"],
                "surname_fix_used": specialized_outcome["surname_fix_used"],
            }

    if progress_callback and selected_agent in SPECIALIZED_SQL_TEMPLATES:
        # Fall back to the general SQL agent when the specialized path fails.
        progress_callback("fallback")
        progress_callback("fallback_alt_agent")

    default_outcome = _run_default_sql_agent(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
        progress_callback=progress_callback,
        chat_history=chat_history,
    )
    return {
        "agent_used": "default_sql_agent",
        "route_confidence_score": route_confidence,
        "route_reasoning": route_reasoning,
        "fallback_used": selected_agent != "default_sql_agent",
        "sql_query": default_outcome["sql_query"],
        "executed_sql_trace": default_outcome["executed_sql_trace"],
        "raw_results": default_outcome["raw_results"],
        "error": default_outcome["error"],
        "no_results": default_outcome["no_results"],
        "reprompt_used": default_outcome["reprompt_used"],
        "surname_fix_used": default_outcome["surname_fix_used"],
    }
