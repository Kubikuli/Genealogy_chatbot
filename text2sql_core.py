"""
Core Text2SQL logic: LLM prompting, SQL execution, and result formatting.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, TypedDict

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
    SQL_SURNAME_FIX_PROMPT_TEMPLATE,
    SURNAME_TRANSFORM_PROMPT_TEMPLATE,
)


class LLMClient(Protocol):
    """Protocol for pluggable LLM clients."""

    def generate(self, prompt: str) -> str:
        """Generate a text response for the provided prompt."""


class SQLExecutionOutcome(TypedDict):
    """Structured output for SQL execution pipeline with one-time repair."""

    sql_query: str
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
    raw_results: str
    error: str
    reprompt_used: bool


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


TEXT_ARG_TO_COLUMN = {
    "first_name": "jmeno",
    "surname": "prijmeni",
    "place": "obec",
    "father_first_name": "otec_jmeno",
    "father_profession": "otec_povolani",
    "mother_first_name": "matka_jmeno",
    "mother_surname": "matka_prijmeni",
    "godfather1_first_name": "kmotr1_jmeno",
    "godfather1_surname": "kmotr1_prijmeni",
    "godfather2_first_name": "kmotr2_jmeno",
    "godfather2_surname": "kmotr2_prijmeni",
}

INT_ARG_TO_COLUMN = {
    "birth_year": "rok",
    "birth_month": "mesic",
    "birth_day": "den",
}

NAME_COLUMNS = {
    "jmeno",
    "otec_jmeno",
    "otec_povolani",
    "matka_jmeno",
    "kmotr1_jmeno",
    "kmotr2_jmeno",
}

SURNAME_COLUMNS = {
    "prijmeni",
    "matka_prijmeni",
    "kmotr1_prijmeni",
    "kmotr2_prijmeni",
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
    return fenced_sql if fenced_sql is not None else text


def _extract_json_from_response(response_text: str) -> str:
    text = response_text.strip()

    fenced_json = _extract_fenced_block(text, "json")
    if fenced_json is not None:
        return fenced_json

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()

    return text


def _remove_diacritics(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value)
    return "".join(char for char in normalized if unicodedata.category(char) != "Mn")


def _normalize_to_db_token(value: str) -> str:
    return _remove_diacritics(value).upper().strip()


MORPHODITA_TAG_URL = "https://lindat.mff.cuni.cz/services/morphodita/api/tag"
MORPHODITA_TIMEOUT_SECONDS = 3.0
_MORPHODITA_LEMMA_CACHE: Dict[str, str] = {}
_GEMINI_SURNAME_CACHE: Dict[str, str] = {}
_GEMINI_CLIENT: Optional[LLMClient] = None


def _extract_primary_lemma(lemma: str) -> str:
    cleaned = lemma.split("_", 1)[0].strip()
    return cleaned


def _transform_surname_with_gemini(value: str, question: str = "") -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""

    cached = _GEMINI_SURNAME_CACHE.get(cleaned)
    if cached is not None:
        return cached

    transformed = cleaned
    try:
        global _GEMINI_CLIENT
        if _GEMINI_CLIENT is None:
            _GEMINI_CLIENT = get_llm_client(
                provider="gemini",
                api_key=GEMINI_API_KEY,
                model=GEMINI_MODEL,
            )

        prompt = SURNAME_TRANSFORM_PROMPT_TEMPLATE.format(
            question=question,
            surname=cleaned,
        )
        transformed = _GEMINI_CLIENT.generate(prompt).strip() or cleaned
    except Exception:
        transformed = cleaned

    _GEMINI_SURNAME_CACHE[cleaned] = transformed
    return transformed


def _lemmatize_with_morphodita(value: str) -> str:
    cleaned_value = value.strip()
    if not cleaned_value:
        return ""

    cached = _MORPHODITA_LEMMA_CACHE.get(cleaned_value)
    if cached is not None:
        return cached

    query = urlencode(
        {
            "data": cleaned_value,
            "output": "json",
            "model": "czech",
            "input": "untokenized",
            "convert_tagset": "strip_lemma_id",
        }
    )
    request_url = f"{MORPHODITA_TAG_URL}?{query}"

    lemma = cleaned_value
    try:
        with urlopen(request_url, timeout=MORPHODITA_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
        result = payload.get("result")
        if isinstance(result, list):
            lemmas: List[str] = []
            for sentence in result:
                if not isinstance(sentence, list):
                    continue
                for token_info in sentence:
                    if not isinstance(token_info, dict):
                        continue
                    raw_lemma = str(token_info.get("lemma", "")).strip()
                    if raw_lemma:
                        lemmas.append(_extract_primary_lemma(raw_lemma))
            if lemmas:
                lemma = " ".join(lemmas)
    except Exception:
        lemma = cleaned_value

    _MORPHODITA_LEMMA_CACHE[cleaned_value] = lemma
    return lemma


def _to_czech_male_surname(value: str) -> str:
    surname = value.strip()
    if not surname:
        return surname

    lowered = surname.lower()
    if lowered.endswith(("ová", "ova")):
        return surname[:-3]
    if lowered.endswith("á"):
        return surname[:-1] + "ý"
    return surname


def _normalize_name_or_surname(value: str, is_surname: bool, question: str = "") -> str:
    if is_surname:
        transformed = _transform_surname_with_gemini(value, question=question)
        male_form = _to_czech_male_surname(transformed)
        return _normalize_to_db_token(male_form)

    lemmatized = _lemmatize_with_morphodita(value)
    return _normalize_to_db_token(lemmatized)


def _parse_int(value: str) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _build_text_condition(
    table_alias: str,
    column_name: str,
    cleaned_value: str,
    question: str = "",
) -> str:
    if column_name in NAME_COLUMNS:
        normalized_value = _escape_sql_literal(
            _normalize_name_or_surname(cleaned_value, is_surname=False)
        )
        return f"{table_alias}.{column_name} = '{normalized_value}'"
    if column_name in SURNAME_COLUMNS:
        normalized_value = _escape_sql_literal(
            _normalize_name_or_surname(cleaned_value, is_surname=True, question=question)
        )
        return f"{table_alias}.{column_name} LIKE '{normalized_value}%'"

    normalized_value = _escape_sql_literal(_normalize_to_db_token(cleaned_value))
    return f"{table_alias}.{column_name} = '{normalized_value}'"


def _build_arg_conditions(
    route_args: Dict[str, str], table_alias: str, question: str = ""
) -> Optional[List[str]]:
    conditions: List[str] = []

    for arg_name, column_name in TEXT_ARG_TO_COLUMN.items():
        raw_value = route_args.get(arg_name)
        if raw_value is None:
            continue
        cleaned_value = str(raw_value).strip()
        if not cleaned_value:
            continue
        conditions.append(
            _build_text_condition(table_alias, column_name, cleaned_value, question=question)
        )

    for arg_name, column_name in INT_ARG_TO_COLUMN.items():
        raw_value = route_args.get(arg_name)
        if raw_value is None:
            continue
        cleaned_value = str(raw_value).strip()
        if not cleaned_value:
            continue
        numeric_value = _parse_int(cleaned_value)
        if numeric_value is None:
            return None
        conditions.append(f"{table_alias}.{column_name} = {numeric_value}")

    return conditions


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
    raw_args = parsed.get("args", {})
    args: Dict[str, str]
    if isinstance(raw_args, dict):
        args = {str(key): str(value) for key, value in raw_args.items() if value is not None}
    else:
        args = {}

    return {
        "agent": agent,
        "args": args,
    }


def _predefined_person_lookup_sql(route_args: Dict[str, str], question: str) -> Optional[str]:
    target_conditions = _build_arg_conditions(route_args, table_alias="n", question=question)
    if not target_conditions:
        return None

    return "SELECT * FROM narozeni AS n WHERE " + " AND ".join(target_conditions) + ";"


def _predefined_siblings_lookup_sql(route_args: Dict[str, str], question: str) -> Optional[str]:
    target_conditions = _build_arg_conditions(route_args, table_alias="cil", question=question)
    if not target_conditions:
        return None

    return (
        "SELECT sourozenec.* "
        "FROM narozeni AS cil "
        "JOIN narozeni AS sourozenec ON sourozenec.IDX_osoby != cil.IDX_osoby "
        "AND ((cil.otec_IDX IS NOT NULL AND sourozenec.otec_IDX = cil.otec_IDX) "
        "OR (cil.matka_IDX IS NOT NULL AND sourozenec.matka_IDX = cil.matka_IDX)) "
        f"WHERE {' AND '.join(target_conditions)};"
    )


def _predefined_parents_lookup_sql(route_args: Dict[str, str], question: str) -> Optional[str]:
    target_conditions = _build_arg_conditions(route_args, table_alias="cil", question=question)
    if not target_conditions:
        return None

    return (
        "SELECT rodic.* "
        "FROM narozeni AS cil "
        "JOIN narozeni AS rodic ON rodic.IDX_osoby = cil.otec_IDX OR rodic.IDX_osoby = cil.matka_IDX "
        f"WHERE {' AND '.join(target_conditions)};"
    )


def _predefined_grandparents_lookup_sql(route_args: Dict[str, str], question: str) -> Optional[str]:
    target_conditions = _build_arg_conditions(route_args, table_alias="cil", question=question)
    if not target_conditions:
        return None

    return (
        "SELECT DISTINCT prarodic.* "
        "FROM narozeni AS cil "
        "JOIN narozeni AS rodic ON rodic.IDX_osoby = cil.otec_IDX OR rodic.IDX_osoby = cil.matka_IDX "
        "JOIN narozeni AS prarodic ON prarodic.IDX_osoby = rodic.otec_IDX OR prarodic.IDX_osoby = rodic.matka_IDX "
        f"WHERE {' AND '.join(target_conditions)};"
    )


def _run_default_sql_agent(
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
) -> SQLExecutionOutcome:
    initial_sql = generate_sql_query(question, schema, sql_client)
    return execute_with_single_reprompt(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_query=initial_sql,
        client=sql_client,
    )


def run_routed_pipeline(
    question: str,
    schema: str,
    db_path: str,
    router_client: LLMClient,
    sql_client: LLMClient,
) -> RoutedPipelineOutcome:
    """Run routed context retrieval and fallback to default SQL agent if needed."""
    route = _route_question_to_agent(question=question, client=router_client)
    selected_agent = route["agent"].strip().lower()

    predefined_sql: Optional[str] = None
    if selected_agent == "person_lookup_agent":
        predefined_sql = _predefined_person_lookup_sql(route["args"], question=question)
    elif selected_agent == "siblings_lookup_agent":
        predefined_sql = _predefined_siblings_lookup_sql(route["args"], question=question)
    elif selected_agent == "parents_lookup_agent":
        predefined_sql = _predefined_parents_lookup_sql(route["args"], question=question)
    elif selected_agent == "grandparents_lookup_agent":
        predefined_sql = _predefined_grandparents_lookup_sql(route["args"], question=question)

    if selected_agent in {
        "person_lookup_agent",
        "siblings_lookup_agent",
        "parents_lookup_agent",
        "grandparents_lookup_agent",
    } and predefined_sql:
        raw_results, error, _ = execute_multi_sql_query(db_path, predefined_sql)
        if not error:
            return {
                "agent_used": selected_agent,
                "fallback_used": False,
                "sql_query": predefined_sql,
                "raw_results": raw_results,
                "error": "",
                "reprompt_used": False,
            }

    default_outcome = _run_default_sql_agent(
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
    )
    return {
        "agent_used": "default_sql_agent",
        "fallback_used": selected_agent != "default_sql_agent",
        "sql_query": default_outcome["sql_query"],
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
) -> SQLExecutionOutcome:
    """Execute SQL, then on fail/empty perform one repair retry."""
    final_sql_query = sql_query
    raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)
    reprompt_used = False

    if error or total_rows == 0:
        reprompt_used = True
        failure_reason = error or "Query executed successfully but returned 0 rows."
        final_sql_query = generate_fixed_sql_query(
            question=question,
            schema=schema,
            failed_sql_query=final_sql_query,
            failure_reason=failure_reason,
            client=client,
        )
        raw_results, error, total_rows = execute_multi_sql_query(db_path, final_sql_query)

        if not error and total_rows == 0:
            surname_fixed_sql_query = generate_surname_fixed_sql_query(
                question=question,
                sql_query=final_sql_query,
            )
            if surname_fixed_sql_query:
                final_sql_query = surname_fixed_sql_query
                raw_results, error, _ = execute_multi_sql_query(db_path, final_sql_query)

    return {
        "sql_query": final_sql_query,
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
