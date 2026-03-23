"""
Core Text2SQL logic: LLM prompting, SQL execution, and result formatting.
"""

from __future__ import annotations

import re
import sqlite3
import json
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, TypedDict

from google import genai
from openai import OpenAI

from text2sql_config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    NL_ANSWER_PROMPT_TEMPLATE,
    ROUTER_PROMPT_TEMPLATE,
    SQL_GENERATION_MODE,
    SQL_FEW_SHOT_BLOCK,
    SQL_PROMPT_TEMPLATE,
    SQL_REPAIR_PROMPT_TEMPLATE,
    SQL_REASONING_PROMPT_TEMPLATE,
    SQL_SPECIALIZED_FILTER_REPAIR_PROMPT_TEMPLATE,
    SQL_SPECIALIZED_TEMPLATE_PROMPT,
    SQL_SURNAME_FIX_PROMPT_TEMPLATE,
)


class LLMClient(Protocol):
    """Protocol for pluggable LLM clients."""

    def generate(self, prompt: str) -> str:
        """Generate a text response for the provided prompt."""

    def generate_stream(self, prompt: str) -> Iterable[str]:
        """Stream response chunks for the provided prompt."""


class SQLExecutionOutcome(TypedDict):
    """Structured output for SQL execution pipeline with one-time repair."""

    sql_query: str
    executed_sql_trace: str
    raw_results: str
    error: str
    reprompt_used: bool


class AgentRouteDecision(TypedDict):
    """Routing decision for selecting context retrieval agent."""

    agent: str
    args: Dict[str, str]


class RoutedPipelineOutcome(TypedDict):
    """End-to-end pipeline output with routing metadata."""

    agent_used: str
    fallback_used: bool
    sql_query: str
    executed_sql_trace: str
    raw_results: str
    error: str
    reprompt_used: bool


class RodokmenLineageOutcome(TypedDict):
    """Structured rodokmen execution details for easier testing."""

    sql_query: str
    executed_sql_trace: str
    raw_results: str
    error: str
    reprompt_used: bool


ProgressCallback = Optional[Callable[[str], None]]


OUT_OF_SCOPE_AGENT = "out_of_scope_agent"
OUT_OF_SCOPE_MESSAGE = (
    "Omlouvám se, ale umím odpovídat pouze na otázky tykající se genealogie "
    "a historie obcí na jižní Moravě."
)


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

    def generate_stream(self, prompt: str) -> Iterable[str]:
        stream = self._client.models.generate_content_stream(
            model=self._model,
            contents=prompt,
        )
        for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text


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

    def generate_stream(self, prompt: str) -> Iterable[str]:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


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

    def generate_stream(self, prompt: str) -> Iterable[str]:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            stream=True,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


SPECIALIZED_SQL_TEMPLATES: Dict[str, str] = {
    "person_lookup_agent": """
        SELECT narozeni.*, umrti.*, svatby.* FROM narozeni 
        LEFT JOIN umrti ON umrti.IDX_osoby = narozeni.IDX_osoby 
        LEFT JOIN svatby ON svatby.zenich_IDX = narozeni.IDX_osoby OR svatby.nevesta_IDX = narozeni.IDX_osoby 
        WHERE __FILTERS__;
    """,

    "siblings_lookup_agent": """
        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE (otec_IDX IN (SELECT otec_IDX FROM TargetParents WHERE otec_IDX IS NOT NULL)) 
           OR (matka_IDX IN (SELECT matka_IDX FROM TargetParents WHERE matka_IDX IS NOT NULL));
    """,

    "parents_lookup_agent": """
        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE IDX_osoby IN (SELECT otec_IDX FROM TargetParents) 
           OR IDX_osoby IN (SELECT matka_IDX FROM TargetParents);

        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM svatby 
        WHERE zenich_IDX IN (SELECT otec_IDX FROM TargetParents) 
          AND nevesta_IDX IN (SELECT matka_IDX FROM TargetParents);
    """,

    "children_lookup_agent": """
        WITH TargetParent AS (
            SELECT IDX_osoby 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE otec_IDX IN (SELECT IDX_osoby FROM TargetParent) 
           OR matka_IDX IN (SELECT IDX_osoby FROM TargetParent);
    """,

    "rodokmen_lookup_agent": """
        SELECT otec_IDX, otec_jmeno, prijmeni, otec_povolani, rok FROM narozeni 
        WHERE __FILTERS__;""",
}

SPECIALIZED_AGENT_RESULT_DESCRIPTIONS: Dict[str, str] = {
    "person_lookup_agent": (
        "The output contains records describing the target person and any linked marriage/death details "
        "for the same IDX_osoby."
    ),
    "siblings_lookup_agent": (
        "The output contains records of people sharing at least one parent (otec_IDX or matka_IDX) with the target person."
    ),
    "parents_lookup_agent": (
        "The output contains records of the target person's parents and, when available, their marriage record."
    ),
    "children_lookup_agent": (
        "The output contains records of the target person's children."
    ),
    "rodokmen_lookup_agent": (
        "The output is a male-line ancestry chain: starting person match and then ancestor steps in paternal order."
    ),
}

SPECIALIZED_AGENT_SECTION_LABELS: Dict[str, Dict[int, str]] = {
    "parents_lookup_agent": {
        1: "Parent person records",
        2: "Parent marriage records",
    },
}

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


def _select_sql_prompt_template() -> str:
    mode = SQL_GENERATION_MODE.strip().lower()
    if mode == "reasoning":
        return SQL_REASONING_PROMPT_TEMPLATE
    return SQL_PROMPT_TEMPLATE


def _extract_fenced_block(response_text: str, language: str) -> Optional[str]:
    text = response_text.strip()
    fenced_match = re.search(
        rf"```{re.escape(language)}\\s*(.*?)\\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_match:
        return fenced_match.group(1).strip()
    return None


def _extract_sql_from_response(response_text: str) -> str:
    text = response_text.strip()
    fenced_sql = _extract_fenced_block(text, "sql")
    if fenced_sql is not None:
        return fenced_sql

    # Robust fallback for malformed markdown fences.
    # Strip a leading fence (```sql / ```SQL / ```) even if closing fence is missing.
    text = re.sub(r"^\s*```\s*sql\b\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*```\s*", "", text)

    # Strip a trailing fence (```) even if opening fence is missing.
    text = re.sub(r"\s*```\s*$", "", text)

    return text.strip()


def _extract_json_from_response(response_text: str) -> str:
    text = response_text.strip()

    fenced_json = _extract_fenced_block(text, "json")
    if fenced_json is not None:
        return fenced_json

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()

    return text


def _extract_where_filters(sql_or_filters: str) -> str:
    """Extract a pure WHERE filter expression from model output."""
    text = sql_or_filters.strip().rstrip(";").strip()
    if not text:
        return "1 = 0"

    # Handles outputs like: WHERE x = 1 AND y = 2
    direct_where = re.sub(r"^\s*where\b", "", text, flags=re.IGNORECASE).strip()
    if direct_where != text:
        return direct_where or "1 = 0"

    # Handles full SQL outputs by extracting text after first WHERE.
    where_match = re.search(r"\bwhere\b(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if where_match:
        filters = where_match.group(1).strip()
        cutoff_match = re.search(
            r"\b(group\s+by|order\s+by|limit|having|union|intersect|except)\b",
            filters,
            flags=re.IGNORECASE,
        )
        if cutoff_match:
            filters = filters[:cutoff_match.start()].strip()
        return filters or "1 = 0"

    # If there are SQL statement keywords but no WHERE, avoid injecting invalid template content.
    if re.search(r"\b(select|from|join|with)\b", text, flags=re.IGNORECASE):
        return "1 = 0"

    # Assume model returned only a filter expression.
    return text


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
    prompt = SQL_SPECIALIZED_TEMPLATE_PROMPT.format(
        schema=schema,
        question=question,
        sql_template=sql_template,
    )
    generated = _extract_sql_from_response(client.generate(prompt)).strip()
    filters = _extract_where_filters(generated)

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
    repair_prompt = SQL_SPECIALIZED_FILTER_REPAIR_PROMPT_TEMPLATE.format(
        question=question,
        schema=schema,
        failed_filters=failed_filters,
        failure_reason=failure_reason,
    )
    generated = _extract_sql_from_response(client.generate(repair_prompt)).strip()
    return _extract_where_filters(generated)


def generate_rodokmen_initial_lookup(
    question: str,
    schema: str,
    db_path: str,
    client: LLMClient,
) -> SQLExecutionOutcome:
    """Generate and execute initial rodokmen lookup with repair and surname fix."""
    sql_template = SPECIALIZED_SQL_TEMPLATES["rodokmen_lookup_agent"]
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
                surname_filters = _extract_where_filters(surname_fixed_sql)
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
    }


def _generate_rodokmen_lineage(
    question: str,
    schema: str,
    db_path: str,
    client: LLMClient,
) -> RodokmenLineageOutcome:
    """Recursively find male-line ancestors using IDX_osoby = otec_IDX links."""
    initial_outcome = generate_rodokmen_initial_lookup(
        question=question,
        schema=schema,
        db_path=db_path,
        client=client,
    )
    if initial_outcome["error"]:
        return {
            "sql_query": initial_outcome["sql_query"],
            "executed_sql_trace": initial_outcome["executed_sql_trace"],
            "raw_results": initial_outcome["raw_results"],
            "error": initial_outcome["error"],
            "reprompt_used": initial_outcome["reprompt_used"],
        }

    initial_results, initial_columns_raw, initial_error = execute_sql_query(
        db_path,
        initial_outcome["sql_query"],
    )
    initial_columns = list(initial_columns_raw) if initial_columns_raw else []
    if initial_error or not initial_results:
        return {
            "sql_query": initial_outcome["sql_query"],
            "executed_sql_trace": initial_outcome["executed_sql_trace"],
            "raw_results": "",
            "error": f"Failed to find person: {initial_error or 'No results'}",
            "reprompt_used": initial_outcome["reprompt_used"],
        }

    executed_queries = split_sql_queries(initial_outcome["executed_sql_trace"])
    result_sections: List[str] = [
        f"Starting person match:\n{format_results(initial_results, initial_columns)}"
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
    max_depth = 50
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

    # Special handling for rodokmen_lookup_agent (recursive ancestor search)
    if agent_name == "rodokmen_lookup_agent":
        if progress_callback:
            progress_callback("Rekurzivně vyhledávám všechny předky...")
        rodokmen_outcome = _generate_rodokmen_lineage(
            question=question,
            schema=schema,
            db_path=db_path,
            client=sql_client,
        )
        return {
            "sql_query": rodokmen_outcome["sql_query"],
            "executed_sql_trace": rodokmen_outcome["executed_sql_trace"],
            "raw_results": _format_specialized_results(agent_name, rodokmen_outcome["raw_results"]),
            "error": rodokmen_outcome["error"],
            "reprompt_used": rodokmen_outcome["reprompt_used"],
        }

    sql_template = SPECIALIZED_SQL_TEMPLATES[agent_name]
    if progress_callback:
        progress_callback("Generating SQL from specialized template")
    final_sql_query, current_filters = _generate_specialized_sql_from_template(
        question=question,
        schema=schema,
        sql_template=sql_template,
        client=sql_client,
    )

    if progress_callback:
        progress_callback("Executing SQL query")
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    reprompt_used = False

    if error or total_rows == 0:
        reprompt_used = True
        if progress_callback:
            progress_callback("Repairing specialized WHERE filters after error/empty results")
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
            progress_callback("Executing repaired SQL query")
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)

        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("Trying surname normalization fix")
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                final_sql_query = _extract_sql_from_response(surname_fixed_sql_query).strip()
                if progress_callback:
                    progress_callback("Executing surname-normalized SQL query")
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
    prompt = ROUTER_PROMPT_TEMPLATE.format(question=question)
    response_text = client.generate(prompt)

    try:
        parsed = json.loads(_extract_json_from_response(response_text))
    except Exception:
        return {
            "agent": "default_sql_agent",
            "args": {},
        }

    agent = str(parsed.get("agent", "default_sql_agent")).strip() or "default_sql_agent"
    return {
        "agent": agent,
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
        progress_callback("Generating SQL query")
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
        progress_callback("Routing question to the best agent")
    route = _route_question_to_agent(question=question, client=router_client)
    selected_agent = route["agent"].strip().lower()

    if selected_agent == OUT_OF_SCOPE_AGENT:
        return {
            "agent_used": OUT_OF_SCOPE_AGENT,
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
                "fallback_used": False,
                "sql_query": specialized_outcome["sql_query"],
                "executed_sql_trace": specialized_outcome["executed_sql_trace"],
                "raw_results": specialized_outcome["raw_results"],
                "error": "",
                "reprompt_used": specialized_outcome["reprompt_used"],
            }

    if progress_callback and selected_agent in SPECIALIZED_SQL_TEMPLATES:
        progress_callback("Specialized agent failed, falling back to default SQL agent")

    default_outcome = _run_default_sql_agent(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
        progress_callback=progress_callback,
    )
    return {
        "agent_used": "default_sql_agent",
        "fallback_used": selected_agent != "default_sql_agent",
        "sql_query": default_outcome["sql_query"],
        "executed_sql_trace": default_outcome["executed_sql_trace"],
        "raw_results": default_outcome["raw_results"],
        "error": default_outcome["error"],
        "reprompt_used": default_outcome["reprompt_used"],
    }


def generate_sql_query(question: str, schema: str, client: LLMClient) -> str:
    """Generate SQL query from a natural language question."""
    prompt = _select_sql_prompt_template().format(
        question=question,
        schema=schema,
        few_shot_block=SQL_FEW_SHOT_BLOCK,
    )

    return _extract_sql_from_response(client.generate(prompt)).strip()


def generate_fixed_sql_query(
    question: str,
    schema: str,
    failed_sql_query: str,
    failure_reason: str,
    client: LLMClient,
) -> str:
    """Generate a repaired SQL query based on a failed/empty-result attempt."""
    repair_prompt = SQL_REPAIR_PROMPT_TEMPLATE.format(
        question=question,
        schema=schema,
        failed_sql_query=failed_sql_query,
        failure_reason=failure_reason,
    )
    return _extract_sql_from_response(client.generate(repair_prompt)).strip()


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
    return _extract_sql_from_response(gemini_client.generate(prompt)).strip()


def split_sql_queries(query: str) -> List[str]:
    """Split semicolon-separated SQL text into individual statements."""
    return [statement.strip() for statement in query.split(";") if statement.strip()]


def execute_sql_query(
    db_path: str, query: str
) -> Tuple[Optional[List[tuple]], Optional[List[str]], Optional[str]]:
    """Execute SQL query and return results."""
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(query)
            results = cursor.fetchall()
            column_names = [description[0] for description in cursor.description] if cursor.description else []
        return results, column_names, None
    except Exception as exc:
        return None, None, str(exc)


def execute_multi_sql_query(db_path: str, sql_query: str) -> Tuple[str, str, int]:
    """Execute one or more SQL statements and return formatted text, error and row count."""
    split_queries = split_sql_queries(sql_query)
    if not split_queries:
        return "", "No SQL statement found to execute.", 0

    query_outputs: List[str] = []
    total_rows = 0

    for index, single_query in enumerate(split_queries, start=1):
        results, column_names, single_error = execute_sql_query(db_path, single_query)
        if single_error:
            return "", f"Query {index} failed: {single_error}", 0

        row_count = len(results or [])
        total_rows += row_count
        formatted_result = format_results(results, column_names or [])
        query_outputs.append(f"Results {index}:\n{formatted_result}")

    return "\n\n".join(query_outputs), "", total_rows


def execute_with_single_reprompt(
    question: str,
    schema: str,
    db_path: str,
    sql_query: str,
    client: LLMClient,
    progress_callback: ProgressCallback = None,
) -> SQLExecutionOutcome:
    """Execute SQL, then on fail/empty perform one repair retry."""
    final_sql_query = sql_query
    if progress_callback:
        progress_callback("Executing SQL query")
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    reprompt_used = False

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
        )
        if progress_callback:
            progress_callback("Executing repaired SQL query")
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)

        if not error and total_rows == 0:
            if progress_callback:
                progress_callback("Trying surname normalization fix")
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                final_sql_query = _extract_sql_from_response(surname_fixed_sql_query).strip()
                if progress_callback:
                    progress_callback("Executing surname-normalized SQL query")
                raw_results, error, _ = execute_multi_sql_query(db_path, final_sql_query)

    return {
        "sql_query": final_sql_query,
        "executed_sql_trace": final_sql_query,
        "raw_results": raw_results,
        "error": error,
        "reprompt_used": reprompt_used,
    }


def format_results(results: Optional[Iterable[Sequence]], column_names: Sequence[str]) -> str:
    """Format SQL results into a readable text."""
    if not results:
        return "No records found."

    lines: List[str] = []
    for row in results:
        lines.append("")
        for col_name, value in zip(column_names, row):
            if value is not None:
                lines.append(f"{col_name}: {value}")

    return "\n".join(lines).strip()


def generate_natural_answer(question: str, sql_results: str, client: LLMClient) -> str:
    """Generate natural language answer from SQL results."""
    prompt = NL_ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        sql_results=sql_results,
    )

    return client.generate(prompt)


def generate_natural_answer_stream(
    question: str,
    sql_results: str,
    client: LLMClient,
) -> Iterable[str]:
    """Stream natural-language answer chunks from SQL results."""
    prompt = NL_ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        sql_results=sql_results,
    )

    generate_stream = getattr(client, "generate_stream", None)
    if callable(generate_stream):
        yield from generate_stream(prompt)
        return

    # Fallback keeps progressive UI updates even without provider-level streaming.
    full_answer = client.generate(prompt)
    for word_with_space in re.findall(r"\S+\s*", full_answer):
        yield word_with_space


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
