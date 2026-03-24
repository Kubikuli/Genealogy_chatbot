from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_runtime import (
    DB_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LOCAL_LLM_URL,
    LOCAL_API_KEY,
    LOCAL_MODEL,
    NLP_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
)
from core_clients import get_llm_client
from core_parsing import split_sql_queries
from core_sql import execute_sql_query


RESOURCE_RETRY_WAIT_SECONDS = 15
RESOURCE_RETRY_MAX_ATTEMPTS = 5


@dataclass
class EvalCase:
    index: int
    question: str
    gold_query: str
    difficulty: str


@dataclass
class EvalResult:
    index: int
    question: str
    difficulty: str
    passed: bool
    reason: str
    generated_sql: str
    gold_rows: int
    predicted_rows: int
    duration_sec: float
    generated_sql_error: Optional[str]
    reprompt_used: bool
    agent_used: str
    fallback_used: bool


@dataclass
class RoutingEvalCase:
    index: int
    question: str
    expected_agent: str
    difficulty: str


@dataclass
class SpecializedEvalCase:
    index: int
    question: str
    target_agent: str
    gold_query: str
    difficulty: str


def add_common_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help=(
            "Evaluate only selected dataset case numbers (1-based). "
            "Supports values like: 3 7 10-15 or comma-separated 3,7,10-15."
        ),
    )
    parser.add_argument(
        "--difficulty",
        nargs="*",
        default=None,
        help=(
            "Evaluate only selected difficulties (e.g. Easy Medium Hard). "
            "Case-insensitive."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for the output JSON file.",
    )


def parse_case_numbers(values: Optional[Sequence[str]]) -> Optional[set[int]]:
    if not values:
        return None

    selected: set[int] = set()

    for raw_value in values:
        for token in raw_value.split(","):
            item = token.strip()
            if not item:
                continue

            if "-" in item:
                start_text, end_text = item.split("-", 1)
                start = int(start_text.strip())
                end = int(end_text.strip())
                if start <= 0 or end <= 0:
                    raise ValueError("Case numbers must be positive integers.")
                if start > end:
                    raise ValueError(
                        f"Invalid case range '{item}': range start must be <= end."
                    )
                selected.update(range(start, end + 1))
            else:
                number = int(item)
                if number <= 0:
                    raise ValueError("Case numbers must be positive integers.")
                selected.add(number)

    return selected


def load_cases(
    dataset_path: str,
    difficulties: Optional[Sequence[str]],
    case_numbers: Optional[set[int]] = None,
) -> List[EvalCase]:
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    normalized_difficulties = None
    if difficulties:
        normalized_difficulties = {difficulty.strip().lower() for difficulty in difficulties}

    cases: List[EvalCase] = []
    for index, item in enumerate(raw_data, start=1):
        question = (item.get("question") or "").strip()
        gold_query = (item.get("query") or "").strip()
        difficulty = (item.get("difficulty") or "").strip() or "Unknown"

        if not question or not gold_query:
            continue

        if normalized_difficulties and difficulty.lower() not in normalized_difficulties:
            continue

        if case_numbers and index not in case_numbers:
            continue

        cases.append(
            EvalCase(
                index=index,
                question=question,
                gold_query=gold_query,
                difficulty=difficulty,
            )
        )

    return cases


def load_routing_cases(
    dataset_path: str,
    difficulties: Optional[Sequence[str]],
    case_numbers: Optional[set[int]] = None,
) -> List[RoutingEvalCase]:
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    normalized_difficulties = None
    if difficulties:
        normalized_difficulties = {difficulty.strip().lower() for difficulty in difficulties}

    cases: List[RoutingEvalCase] = []
    for index, item in enumerate(raw_data, start=1):
        question = (item.get("question") or "").strip()
        expected_agent = (item.get("expected_agent") or "").strip()
        difficulty = (item.get("difficulty") or "").strip() or "Unknown"

        if not question or not expected_agent:
            continue

        if normalized_difficulties and difficulty.lower() not in normalized_difficulties:
            continue

        if case_numbers and index not in case_numbers:
            continue

        cases.append(
            RoutingEvalCase(
                index=index,
                question=question,
                expected_agent=expected_agent,
                difficulty=difficulty,
            )
        )

    return cases


def load_specialized_cases(
    dataset_path: str,
    difficulties: Optional[Sequence[str]],
    case_numbers: Optional[set[int]] = None,
) -> List[SpecializedEvalCase]:
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    normalized_difficulties = None
    if difficulties:
        normalized_difficulties = {difficulty.strip().lower() for difficulty in difficulties}

    cases: List[SpecializedEvalCase] = []
    for index, item in enumerate(raw_data, start=1):
        question = (item.get("question") or "").strip()
        target_agent = (item.get("agent") or "").strip()
        gold_query = (item.get("query") or "").strip()
        difficulty = (item.get("difficulty") or "").strip() or "Unknown"

        if not question or not target_agent or not gold_query:
            continue

        if normalized_difficulties and difficulty.lower() not in normalized_difficulties:
            continue

        if case_numbers and index not in case_numbers:
            continue

        cases.append(
            SpecializedEvalCase(
                index=index,
                question=question,
                target_agent=target_agent,
                gold_query=gold_query,
                difficulty=difficulty,
            )
        )

    return cases


def resolve_model_and_key(provider: str) -> tuple[str, str]:
    normalized_provider = provider.strip().lower()

    if normalized_provider == "groq":
        model_name = GROQ_MODEL
    elif normalized_provider == "local":
        model_name = LOCAL_MODEL
    else:
        model_name = GEMINI_MODEL

    if normalized_provider == "groq":
        api_key = GROQ_API_KEY
    elif normalized_provider == "local":
        api_key = LOCAL_API_KEY
    else:
        api_key = GEMINI_API_KEY

    if normalized_provider != "local" and (not api_key or api_key == "YOUR_API_KEY_HERE"):
        raise ValueError(
            f"Missing API key for provider '{normalized_provider}'. "
            "Set it in config_runtime.py or pass --api-key."
        )

    return model_name, api_key


def build_client(provider: str):
    model_name, api_key = resolve_model_and_key(provider)
    client_kwargs = {
        "provider": provider,
        "api_key": api_key,
        "model": model_name,
    }
    if provider.strip().lower() == "local":
        client_kwargs["base_url"] = LOCAL_LLM_URL
    return get_llm_client(**client_kwargs), model_name


def run_sql_text(db_path: str, sql_text: str) -> tuple[Optional[List[tuple]], Optional[str]]:
    statements = split_sql_queries(sql_text)
    if not statements:
        return None, "No SQL statement found."

    all_rows: List[tuple] = []
    for statement_index, statement in enumerate(statements, start=1):
        rows, _, error = execute_sql_query(db_path, statement)
        if error:
            return None, f"Statement {statement_index} failed: {error}"
        if rows:
            all_rows.extend(rows)

    return all_rows, None


def is_resource_exhausted_text(error_text: str) -> bool:
    normalized = error_text.strip().lower()
    indicators = (
        "resource exhausted",
        "429",
        "too many requests",
        "rate limit",
        "quota",
        "retry later",
    )
    return any(indicator in normalized for indicator in indicators)


def call_with_resource_retry(
    operation: Callable[[], Any],
    result_error_getter: Optional[Callable[[Any], Optional[str]]] = None,
    wait_seconds: int = RESOURCE_RETRY_WAIT_SECONDS,
    max_attempts: int = RESOURCE_RETRY_MAX_ATTEMPTS,
) -> Any:
    last_error: Optional[Exception] = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = operation()
            if result_error_getter:
                result_error = result_error_getter(result) or ""
                if is_resource_exhausted_text(result_error):
                    if attempt == max_attempts:
                        raise RuntimeError(result_error)
                    sleep_for = wait_seconds if attempt == 1 else wait_seconds * 2
                    time.sleep(sleep_for)
                    continue
            return result
        except Exception as error:
            if is_resource_exhausted_text(str(error)) and attempt < max_attempts:
                sleep_for = wait_seconds if attempt == 1 else wait_seconds * 2
                time.sleep(sleep_for)
                last_error = error
                continue
            raise

    raise RuntimeError(str(last_error) if last_error else "Resource retry attempts exhausted")


def normalize_value(value: Any) -> str:
    if value is None:
        return "<NULL>"
    if isinstance(value, float):
        return f"{value:.8f}".rstrip("0").rstrip(".")
    return str(value).strip()


def normalize_rows(rows: Iterable[Sequence[Any]]) -> List[tuple[str, ...]]:
    return [tuple(normalize_value(value) for value in row) for row in rows]


def row_contains_all_values(candidate_row: Sequence[str], target_row: Sequence[str]) -> bool:
    candidate_counter = Counter(candidate_row)
    target_counter = Counter(target_row)
    for value, required_count in target_counter.items():
        if candidate_counter[value] < required_count:
            return False
    return True


def gold_subset_of_predicted(
    gold_rows: List[tuple[str, ...]],
    predicted_rows: List[tuple[str, ...]],
) -> bool:
    if not gold_rows:
        return len(predicted_rows) == 0

    used_predicted = [False] * len(predicted_rows)

    for gold_row in gold_rows:
        found_match = False
        for predicted_index, predicted_row in enumerate(predicted_rows):
            if used_predicted[predicted_index]:
                continue
            if row_contains_all_values(predicted_row, gold_row):
                used_predicted[predicted_index] = True
                found_match = True
                break

        if not found_match:
            return False

    return True


def validate_inputs(dataset_path: str, db_path: str = DB_PATH) -> None:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")


def print_summary(results: Sequence[EvalResult], evaluation_name: str) -> None:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    accuracy = (passed / total * 100.0) if total else 0.0

    print("\n" + "#" * 80)
    print(f"Text2SQL Evaluation Summary ({evaluation_name})")
    print("#" * 80)
    print(f"Total cases:   {total}")
    print(f"Passed:        {passed}")
    print(f"Failed:        {failed}")
    print(f"Accuracy:      {accuracy:.2f}%")

    by_difficulty: dict[str, list[EvalResult]] = defaultdict(list)
    for result in results:
        by_difficulty[result.difficulty].append(result)

    print("\nPer-difficulty:")
    for difficulty in sorted(by_difficulty.keys()):
        difficulty_results = by_difficulty[difficulty]
        difficulty_total = len(difficulty_results)
        difficulty_pass = sum(1 for result in difficulty_results if result.passed)
        difficulty_acc = (difficulty_pass / difficulty_total * 100.0) if difficulty_total else 0.0
        print(
            f"- {difficulty:10s}  {difficulty_pass:3d}/{difficulty_total:<3d} "
            f"({difficulty_acc:6.2f}%)"
        )

    print("\nAgent usage:")
    agent_counts = Counter(result.agent_used for result in results)
    for agent_name, count in sorted(agent_counts.items()):
        print(f"- {agent_name}: {count}/{total}")

    fallback_count = sum(1 for result in results if result.fallback_used)
    print(f"Fallbacks to default SQL agent: {fallback_count}")

    print("\nFailed cases:")
    any_failed = False
    for result in results:
        if not result.passed:
            any_failed = True
            print(
                f"- #{result.index} [{result.difficulty}] {result.question}\n"
                f"  Agent: {result.agent_used} | fallback: {'yes' if result.fallback_used else 'no'}\n"
                f"  Reason: {result.reason}"
            )

    if not any_failed:
        print("- None")


def save_results_json(
    path: str,
    evaluation_name: str,
    dataset_path: str,
    sql_model_name: str,
    router_model_name: str,
    results: Sequence[EvalResult],
    difficulty_filters: Optional[Sequence[str]],
) -> None:
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "config": {
            "evaluation": evaluation_name,
            "dataset": dataset_path,
            "db_path": DB_PATH,
            "difficulty": difficulty_filters,
            "sql_provider": SQL_LLM_PROVIDER,
            "sql_model": sql_model_name,
            "router_provider": NLP_LLM_PROVIDER,
            "router_model": router_model_name,
        },
        "summary": {
            "total": len(results),
            "passed": sum(1 for result in results if result.passed),
            "failed": sum(1 for result in results if not result.passed),
            "fallback_count": sum(1 for result in results if result.fallback_used),
        },
        "results": [
            {
                "index": result.index,
                "question": result.question,
                "difficulty": result.difficulty,
                "passed": result.passed,
                "reason": result.reason,
                "generated_sql": result.generated_sql,
                "gold_rows": result.gold_rows,
                "predicted_rows": result.predicted_rows,
                "duration_sec": result.duration_sec,
                "generated_sql_error": result.generated_sql_error,
                "reprompt_used": result.reprompt_used,
                "agent_used": result.agent_used,
                "fallback_used": result.fallback_used,
            }
            for result in results
        ],
    }

    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)
