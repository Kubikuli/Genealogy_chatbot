"""Routing and specialized-agent orchestration for the Text2SQL pipeline."""

from __future__ import annotations

import json
import re
from typing import List, Tuple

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
    split_sql_queries,
)
from core_sql import execute_multi_sql_query, execute_sql_query, format_results
from config_specialized_agents import (
    OUT_OF_SCOPE_AGENT,
    OUT_OF_SCOPE_MESSAGE,
    SPECIALIZED_AGENT_RESULT_DESCRIPTIONS,
    SPECIALIZED_AGENT_SECTION_LABELS,
    SPECIALIZED_SQL_TEMPLATES,
)
from core_types import (
    AgentRouteDecision,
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
        return f"{section_label}:"

    return re.sub(r"^Results\s+(\d+):\s*$", _replace_header, raw_results, flags=re.MULTILINE)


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
) -> Tuple[str, str]:
    prompt = SQL_SPECIALIZED_PROMPT_TEMPLATE.format(
        schema=schema,
        question=question,
        sql_template=sql_template,
    )
    generated = extract_sql_from_response(client.generate(prompt)).strip()
    filters = extract_where_filters(generated)

    final_sql = sql_template.replace("__FILTERS__", filters)
    return final_sql, filters


def generate_fixed_specialized_filters(
    question: str,
    schema: str,
    failed_filters: str,
    failure_reason: str,
    client: LLMClient,
) -> str:
    """Repair specialized-agent WHERE filters only."""
    repair_prompt = SQL_SPECIALIZED_REPAIR_PROMPT_TEMPLATE.format(
        question=question,
        schema=schema,
        failed_filters=failed_filters,
        failure_reason=failure_reason,
    )
    generated = extract_sql_from_response(client.generate(repair_prompt)).strip()
    return extract_where_filters(generated)


def generate_rodokmen_initial_lookup(
    question: str,
    schema: str,
    db_path: str,
    client: LLMClient,
) -> SQLExecutionOutcome:
    """Generate and execute initial rodokmen lookup with repair and surname fix.
    Necessary mainly for testing purposes."""
    sql_template = SPECIALIZED_SQL_TEMPLATES["paternal_line_lookup_agent"]
    initial_sql, current_filters = _generate_specialized_sql_from_template(
        question=question,
        schema=schema,
        sql_template=sql_template,
        client=client,
    )

    queries_used = [initial_sql]
    reprompt_used = False

    results, column_names, error = execute_sql_query(db_path, initial_sql)

    if error or not results:
        reprompt_used = True
        failure_reason = error or "Query executed successfully but returned 0 rows."
        current_filters = generate_fixed_specialized_filters(
            question=question,
            schema=schema,
            failed_filters=current_filters,
            failure_reason=failure_reason,
            client=client,
        )
        repaired_sql = sql_template.replace("__FILTERS__", current_filters)
        if not repaired_sql.endswith(";"):
            repaired_sql = f"{repaired_sql};"
        queries_used.append(repaired_sql)
        results, column_names, error = execute_sql_query(db_path, repaired_sql)
        initial_sql = repaired_sql

        if not error and not results:
            surname_fixed_sql = generate_surname_fixed_sql_query(
                question=question,
                sql_query=repaired_sql,
            )
            if surname_fixed_sql:
                surname_filters = extract_where_filters(surname_fixed_sql)
                surname_fixed_sql = sql_template.replace("__FILTERS__", surname_filters)
                if not surname_fixed_sql.endswith(";"):
                    surname_fixed_sql = f"{surname_fixed_sql};"
                queries_used.append(surname_fixed_sql)
                results, column_names, error = execute_sql_query(db_path, surname_fixed_sql)
                initial_sql = surname_fixed_sql

    if error or not results:
        return {
            "sql_query": initial_sql,
            "executed_sql_trace": "\n".join(queries_used),
            "raw_results": "",
            "error": f"Failed to find person: {error or 'No results'}",
            "reprompt_used": reprompt_used,
        }

    column_names_result = list(column_names) if column_names else []
    return {
        "sql_query": initial_sql,
        "executed_sql_trace": "\n".join(queries_used),
        "raw_results": format_results(results, column_names_result),
        "error": "",
        "reprompt_used": reprompt_used,
        "initial_rows": list(results),
        "initial_columns": column_names_result,
    }


def _generate_rodokmen_lineage(
    question: str,
    schema: str,
    db_path: str,
    client: LLMClient,
) -> SQLExecutionOutcome:
    """Recursively find male-line ancestors using IDX_osoby = otec_IDX links."""
    initial_outcome = generate_rodokmen_initial_lookup(
        question=question,
        schema=schema,
        db_path=db_path,
        client=client,
    )
    if initial_outcome["error"]:
        return initial_outcome

    initial_results = initial_outcome.get("initial_rows", [])
    initial_columns = initial_outcome.get("initial_columns", [])
    if not initial_results:
        return {
            "sql_query": initial_outcome["sql_query"],
            "executed_sql_trace": initial_outcome["executed_sql_trace"],
            "raw_results": "",
            "error": "Failed to find person: No results",
            "reprompt_used": initial_outcome["reprompt_used"],
        }

    executed_queries = split_sql_queries(initial_outcome["executed_sql_trace"])
    result_sections: List[str] = [
        f"Starting person match:\n{initial_outcome['raw_results']}"
    ]

    if "otec_IDX" not in initial_columns:
        return {
            "sql_query": initial_outcome["sql_query"],
            "executed_sql_trace": "\n".join(executed_queries),
            "raw_results": "\n\n".join(result_sections),
            "error": "",
            "reprompt_used": initial_outcome["reprompt_used"],
        }

    father_idx_position = initial_columns.index("otec_IDX")
    current_idx_list = [
        row[father_idx_position]
        for row in initial_results
        if row[father_idx_position] is not None
    ]

    visited_idx: set[str] = set()
    max_depth = 25
    depth = 0
    while current_idx_list and depth < max_depth:
        depth += 1
        next_idx_list: List[str] = []

        for idx in current_idx_list:
            idx_text = str(idx).strip()
            if not idx_text or idx_text in visited_idx:
                continue
            visited_idx.add(idx_text)

            ancestor_query = f"SELECT otec_IDX, otec_jmeno, prijmeni, otec_povolani, rok FROM narozeni WHERE IDX_osoby = '{idx_text}';"
            executed_queries.append(ancestor_query)
            ancestor_results, ancestor_columns, ancestor_error = execute_sql_query(db_path, ancestor_query)
            if ancestor_error or not ancestor_results:
                continue

            ancestor_column_names = list(ancestor_columns) if ancestor_columns else []
            result_sections.append(
                f"Ancestor step {depth} (IDX_osoby = {idx_text}):\n"
                f"{format_results(ancestor_results, ancestor_column_names)}"
            )

            if "otec_IDX" in ancestor_column_names:
                parent_idx_position = ancestor_column_names.index("otec_IDX")
                for row in ancestor_results:
                    father_idx = row[parent_idx_position]
                    if father_idx is not None and str(father_idx).strip() not in visited_idx:
                        next_idx_list.append(str(father_idx).strip())

        current_idx_list = next_idx_list

    if len(result_sections) == 1:
        result_sections.append("Male-line ancestors: No records found.")

    return {
        "sql_query": initial_outcome["sql_query"],
        "executed_sql_trace": "\n".join(executed_queries),
        "raw_results": "\n\n".join(result_sections),
        "error": "",
        "reprompt_used": initial_outcome["reprompt_used"],
    }


def _run_specialized_sql_agent(
    agent_name: str,
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
) -> SQLExecutionOutcome:
    if progress_callback:
        progress_callback(f"Specialized agent selected: {agent_name}")

    # Special handling for paternal_line_lookup_agent (recursive ancestor search)
    if agent_name == "paternal_line_lookup_agent":
        if progress_callback:
            progress_callback("Rekurzivně vyhledávám všechny předky...")
        rodokmen_outcome = _generate_rodokmen_lineage(
            question=question,
            schema=schema,
            db_path=db_path,
            client=sql_client,
        )
        return {
            **rodokmen_outcome,
            "raw_results": _format_specialized_results(agent_name, rodokmen_outcome["raw_results"]),
        }

    sql_template = SPECIALIZED_SQL_TEMPLATES[agent_name]
    if progress_callback:
        progress_callback("specialized_sql_gen")
    final_sql_query, current_filters = _generate_specialized_sql_from_template(
        question=question,
        schema=schema,
        sql_template=sql_template,
        client=sql_client,
    )

    if progress_callback:
        progress_callback("sql_exec")
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    reprompt_used = False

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
        )
        final_sql_query = sql_template.replace("__FILTERS__", current_filters)
        if not final_sql_query.endswith(";"):
            final_sql_query = f"{final_sql_query};"
        if progress_callback:
            progress_callback("repaired_exec")
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)

        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("surname_fix")
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                final_sql_query = extract_sql_from_response(surname_fixed_sql_query).strip()
                if progress_callback:
                    progress_callback("surname_exec")
                raw_results, error, _ = execute_multi_sql_query(db_path, final_sql_query)

    return {
        "sql_query": final_sql_query,
        "executed_sql_trace": final_sql_query,
        "raw_results": _format_specialized_results(agent_name, raw_results),
        "error": error,
        "reprompt_used": reprompt_used,
    }


def run_specialized_sql_agent(
    agent_name: str,
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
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
    )


def _route_question_to_agent(question: str, client: LLMClient) -> AgentRouteDecision:
    """Needed for testing."""
    prompt = ROUTER_PROMPT_TEMPLATE.format(question=question)
    response_text = client.generate(prompt)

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


def route_question_to_agent(question: str, client: LLMClient) -> AgentRouteDecision:
    """Return the router's agent decision for the given question."""
    return _route_question_to_agent(question=question, client=client)


def _run_default_sql_agent(
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
) -> SQLExecutionOutcome:
    if progress_callback:
        progress_callback("sql_gen")
    initial_sql = generate_sql_query(question, schema, sql_client)
    if progress_callback:
        progress_callback("Executing SQL query")
    return execute_with_single_reprompt(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_query=initial_sql,
        client=sql_client,
        progress_callback=progress_callback,
    )


def run_routed_pipeline(
    question: str,
    schema: str,
    db_path: str,
    router_client: LLMClient,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
) -> RoutedPipelineOutcome:
    """Run routed context retrieval and fallback to default SQL agent if needed."""
    if progress_callback:
        progress_callback("routing")
    route = _route_question_to_agent(question=question, client=router_client)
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
            "reprompt_used": False,
        }

    if selected_agent in SPECIALIZED_SQL_TEMPLATES:
        specialized_outcome = _run_specialized_sql_agent(
            agent_name=selected_agent,
            question=question,
            schema=schema,
            db_path=db_path,
            sql_client=sql_client,
            progress_callback=progress_callback,
        )
        if not specialized_outcome["error"]:
            return {
                "agent_used": selected_agent,
                "route_confidence_score": route_confidence,
                "route_reasoning": route_reasoning,
                "fallback_used": False,
                "sql_query": specialized_outcome["sql_query"],
                "executed_sql_trace": specialized_outcome["executed_sql_trace"],
                "raw_results": specialized_outcome["raw_results"],
                "error": "",
                "reprompt_used": specialized_outcome["reprompt_used"],
            }

    if progress_callback and selected_agent in SPECIALIZED_SQL_TEMPLATES:
        progress_callback("fallback")

    default_outcome = _run_default_sql_agent(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
        progress_callback=progress_callback,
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
        "reprompt_used": default_outcome["reprompt_used"],
    }
