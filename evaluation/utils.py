"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           evaluation/utils.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Shared helper functions for evaluation of text2sql and context retrieval capabilities
                and classes for representing evaluation cases and results.
"""


from __future__ import annotations
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.runtime import (
    DB_PATH,
    GOOGLE_AI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LOCAL_LLM_URL,
    LOCAL_API_KEY,
    LOCAL_MODEL,
    NLP_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
)
from core.clients import get_llm_client
from core.parsing import split_sql_queries
from core.sql import execute_sql_query


@dataclass
class EvalCase:
    """Class for a General agent evaluation case loaded from dataset file."""
    index: int
    question: str
    gold_query: str
    difficulty: str


@dataclass
class EvalResult:
    """Results of evaluating a single test case."""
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
    """Class for a routing evaluation case loaded from dataset file."""
    index: int
    question: str
    expected_agent: str


@dataclass
class RoutingEvalResult:
    """Results of evaluating a single routing test case."""
    index: int
    question: str
    passed: bool
    reason: str
    expected_agent: str
    predicted_agent: str
    route_confidence_score: float
    route_reasoning: str
    duration_sec: float


@dataclass
class SpecializedEvalCase:
    """Class for a Specialized agent evaluation case loaded from dataset file."""
    index: int
    question: str
    target_agent: str
    gold_query: str


def add_case_filter_args(parser: argparse.ArgumentParser) -> None:
    """Add command-line arguments for case filtering to argument parser."""
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help=(
            "Evaluate only selected dataset case numbers (starts from 1). "
            "Supports values like: 3 7 10-15 or comma-separated 3,7,10-15."
        ),
    )



def parse_case_numbers(values: Optional[Sequence[str]]) -> Optional[set[int]]:
    """Parse case number strings into a set of integer case indexes."""
    if not values:
        return None

    selected: set[int] = set()

    for raw_value in values:
        for token in raw_value.split(","):
            item = token.strip()
            if not item:
                continue

            if "-" in item:
                # Parse range like '10-15'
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
                # Parse single number
                number = int(item)
                if number <= 0:
                    raise ValueError("Case numbers must be positive integers.")
                selected.add(number)

    return selected


def _load_filtered_records(
    raw_data: Sequence[dict[str, Any]],
    case_numbers: Optional[set[int]],
    row_builder: Callable[[int, dict[str, Any]], Optional[Any]],
) -> List[Any]:
    """
    Load and filter dataset records using a custom builder function.
    Filters by case numbers if provided.
    """
    records: List[Any] = []
    for index, item in enumerate(raw_data, start=1):
        if case_numbers and index not in case_numbers:
            continue

        record = row_builder(index, item)
        if record is not None:
            records.append(record)

    return records


def load_cases(
    dataset_path: str,
    case_numbers: Optional[set[int]] = None,
) -> List[EvalCase]:
    """Loads evaluation cases from JSON dataset with optional filtering by case numbers."""
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    def build_case(index: int, item: dict[str, Any]) -> Optional[EvalCase]:
        question = (item.get("question") or "").strip()
        gold_query = (item.get("query") or "").strip()
        difficulty = (item.get("difficulty") or "").strip() or "Unknown"

        if not question or not gold_query:
            return None

        return EvalCase(
            index=index,
            question=question,
            gold_query=gold_query,
            difficulty=difficulty,
        )

    return _load_filtered_records(raw_data, case_numbers, build_case)


def load_routing_cases(
    dataset_path: str,
    case_numbers: Optional[set[int]] = None,
) -> List[RoutingEvalCase]:
    """Loads routing evaluation cases from JSON dataset."""
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    def build_case(index: int, item: dict[str, Any]) -> Optional[RoutingEvalCase]:
        question = (item.get("question") or "").strip()
        expected_agent = (item.get("expected_agent") or "").strip()

        if not question or not expected_agent:
            return None

        return RoutingEvalCase(
            index=index,
            question=question,
            expected_agent=expected_agent,
        )

    return _load_filtered_records(raw_data, case_numbers, build_case)


def load_specialized_cases(
    dataset_path: str,
    case_numbers: Optional[set[int]] = None,
) -> List[SpecializedEvalCase]:
    """Loads Specialized agents evaluation cases from JSON dataset."""
    with open(dataset_path, "r", encoding="utf-8") as file_handle:
        raw_data = json.load(file_handle)

    def build_case(index: int, item: dict[str, Any]) -> Optional[SpecializedEvalCase]:
        question = (item.get("question") or "").strip()
        target_agent = (item.get("agent") or "").strip()
        gold_query = (item.get("query") or "").strip()

        if not question or not target_agent or not gold_query:
            return None

        return SpecializedEvalCase(
            index=index,
            question=question,
            target_agent=target_agent,
            gold_query=gold_query,
        )

    return _load_filtered_records(raw_data, case_numbers, build_case)


def resolve_model_and_key(provider: str) -> tuple[str, str]:
    """Resolve LLM model name by selected provider, and API key configuration."""
    normalized_provider = provider.strip().lower()

    # Select model based on provider
    if normalized_provider == "groq":
        model_name = GROQ_MODEL
    elif normalized_provider == "local":
        model_name = LOCAL_MODEL
    elif normalized_provider == "google":
        model_name = GEMINI_MODEL
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    # Select API key based on provider
    if normalized_provider == "groq":
        api_key = GROQ_API_KEY
    elif normalized_provider == "local":
        api_key = LOCAL_API_KEY
    elif normalized_provider == "google":
        api_key = GOOGLE_AI_API_KEY
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    if normalized_provider != "local" and (not api_key or api_key == "YOUR_API_KEY_HERE"):
        raise ValueError(
            f"Missing API key for provider '{normalized_provider}'. "
            "Make sure to insert your API key in .env file."
        )

    return model_name, api_key


def build_client(provider: str):
    """Build and configure an LLM client for the specified provider."""
    model_name, api_key = resolve_model_and_key(provider)
    client_kwargs = {
        "provider": provider,
        "api_key": api_key,
        "model": model_name,
    }
    # Add base URL in case of using local LLM
    if provider.strip().lower() == "local":
        client_kwargs["base_url"] = LOCAL_LLM_URL
    return get_llm_client(**client_kwargs), model_name


def run_sql_text(db_path: str, sql_text: str) -> tuple[Optional[List[tuple]], Optional[str]]:
    """Execute SQL text against the database, handling multiple statements.
    
    Returns tuple of (rows, error_message). Returns (None, error_text) on failure.
    """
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


def normalize_value(value: Any) -> str:
    """Normalize a database value to a comparable string representation."""
    if value is None:
        return "<NULL>"
    return str(value).strip()


def normalize_rows(rows: Iterable[Sequence[Any]]) -> List[tuple[str, ...]]:
    """Normalize all values in result rows for comparison."""
    return [tuple(normalize_value(value) for value in row) for row in rows]


def row_contains_all_values(candidate_row: Sequence[str], target_row: Sequence[str]) -> bool:
    """Check if candidate row contains all values from target row."""
    candidate_counter = Counter(candidate_row)
    target_counter = Counter(target_row)
    # Verify candidate has at least as many of each value as target
    for value, required_count in target_counter.items():
        if candidate_counter[value] < required_count:
            return False
    return True


def gold_subset_of_predicted(
    gold_rows: List[tuple[str, ...]],
    predicted_rows: List[tuple[str, ...]],
) -> bool:
    """Check if all gold rows are present in predicted rows."""
    if not gold_rows:
        return len(predicted_rows) == 0

    used_predicted = [False] * len(predicted_rows)

    for gold_row in gold_rows:
        found_match = False
        for predicted_index, predicted_row in enumerate(predicted_rows):
            # Skip already matched predicted rows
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
    """Validate that dataset and database files exist."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")


def print_summary(results: Sequence[EvalResult], evaluation_name: str) -> None:
    """Print a formatted evaluation summary with per-difficulty breakdown and failed cases."""
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    accuracy = (passed / total * 100.0) if total else 0.0

    print("\n" + "#" * 80)
    print(f"{evaluation_name} Evaluation Summary")
    print("#" * 80)
    print(f"Total cases:   {total}")
    print(f"Passed:        {passed}")
    print(f"Failed:        {failed}")
    print(f"Accuracy:      {accuracy:.2f}%")

    by_difficulty: dict[str, list[EvalResult]] = defaultdict(list)
    for result in results:
        by_difficulty[result.difficulty].append(result)

    if set(by_difficulty) != {"Unknown"}:
        print("\nPer-difficulty:")
        for difficulty in sorted(by_difficulty.keys()):
            difficulty_results = by_difficulty[difficulty]
            difficulty_total = len(difficulty_results)
            difficulty_pass = sum(1 for result in difficulty_results if result.passed)
            difficulty_acc = (
                difficulty_pass / difficulty_total * 100.0 if difficulty_total else 0.0
            )
            print(
                f"- {difficulty:10s}  {difficulty_pass:3d}/{difficulty_total:<3d} "
                f"({difficulty_acc:6.2f}%)"
            )

    print("\nFailed cases:")
    any_failed = False
    for result in results:
        if not result.passed:
            any_failed = True
            print(
                f"- #{result.index} [{result.difficulty}] {result.question}\n"
                f"  Agent: {result.agent_used}\n"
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
) -> None:
    """Save evaluation results to a JSON file with detailed information and configuration metadata."""
    output_dir = os.path.dirname(path)
    # Create output directory if needed
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "config": {
            "evaluation": evaluation_name,
            "dataset": dataset_path,
            "sql_provider": SQL_LLM_PROVIDER,
            "sql_model": sql_model_name,
            "router_provider": NLP_LLM_PROVIDER,
            "router_model": router_model_name,
        },
        "summary": {
            "total": len(results),
            "passed": sum(1 for result in results if result.passed),
            "failed": sum(1 for result in results if not result.passed),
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
