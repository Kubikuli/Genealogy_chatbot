"""Routing and specialized-agent orchestration for the Text2SQL pipeline."""

from __future__ import annotations

import json
import re
from typing import Tuple

from config_prompts_shared import ROUTER_PROMPT_TEMPLATE
from config_prompts_specialized import (
    SQL_SPECIALIZED_REPAIR_PROMPT_TEMPLATE,
    SQL_SPECIALIZED_PROMPT_TEMPLATE,
)
from core_generation import (
    execute_with_single_reprompt,
    generate_sql_query,
    generate_surname_fixed_sql_query,
)
from core_parsing import (
    extract_json_from_response,
    extract_sql_from_response,
    extract_where_filters,
)
from core_sql import execute_multi_sql_query
from config_specialized_agents import (
    OUT_OF_SCOPE_AGENT,
    OUT_OF_SCOPE_MESSAGE,
    SPECIALIZED_AGENT_RESULT_DESCRIPTIONS,
    SPECIALIZED_AGENT_SECTION_LABELS,
    SPECIALIZED_SQL_TEMPLATES,
)
from core_types import (
    AgentRouteDecision,
    ChatHistory,
    LLMClient,
    ProgressCallback,
    RoutedPipelineOutcome,
    SQLExecutionOutcome,
)


def _rename_specialized_result_sections(agent_name: str, raw_results: str) -> str:
    """Rename generic multi-query section headers to agent-aware labels."""
    section_labels = SPECIALIZED_AGENT_SECTION_LABELS.get(agent_name)
    if not section_labels:
        return raw_results

    def _replace_header(match: re.Match[str]) -> str:
        section_index = int(match.group(1))
        section_label = section_labels.get(section_index, f"Results {section_index}")
        suffix = match.group(2) or ""
        return f"{section_label}{suffix}:"

    return re.sub(
        r"^Results\s+(\d+)\s*(\([^)]*\))?:\s*$",
        _replace_header,
        raw_results,
        flags=re.MULTILINE,
    )


def _format_specialized_results(agent_name: str, raw_results: str) -> str:
    """Attach semantic context so answer generation understands specialized retrieval intent."""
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
    """Repair specialized-agent WHERE filters only."""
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
    if progress_callback:
        progress_callback(f"Specialized agent selected: {agent_name}")

    sql_template = SPECIALIZED_SQL_TEMPLATES[agent_name]
    if progress_callback:
        progress_callback("specialized_sql_gen")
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


def run_specialized_sql_agent(
    agent_name: str,
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """Run one specialized agent directly, without routing."""
    normalized_agent = agent_name.strip().lower()
    if normalized_agent not in SPECIALIZED_SQL_TEMPLATES:
        raise ValueError(f"Unsupported specialized agent: {agent_name}")
    return _run_specialized_sql_agent(
        agent_name=normalized_agent,
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
        progress_callback=progress_callback,
        chat_history=chat_history,
    )


def _route_question_to_agent(
    question: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> AgentRouteDecision:
    """Needed for testing."""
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


def route_question_to_agent(
    question: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> AgentRouteDecision:
    """Return the router's agent decision for the given question."""
    return _route_question_to_agent(
        question=question,
        client=client,
        chat_history=chat_history,
    )


def _run_default_sql_agent(
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    if progress_callback:
        progress_callback("sql_gen")
    initial_sql = generate_sql_query(
        question=question,
        schema=schema,
        client=sql_client,
        chat_history=chat_history,
    )
    if progress_callback:
        progress_callback("Executing SQL query")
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
    """Run routed context retrieval and fallback to default SQL agent if needed."""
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

    if selected_agent == OUT_OF_SCOPE_AGENT:
        return {
            "agent_used": OUT_OF_SCOPE_AGENT,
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
