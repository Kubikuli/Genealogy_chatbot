"""
Evaluate Text2SQL SQL generation by comparing SQL execution outputs.

This script intentionally evaluates only SQL query creation + execution output,
not natural-language answer generation.

Scoring rule:
- PASS when every row returned by the official (gold) SQL can be found in the
  model SQL output, allowing the model to return additional rows/columns.
- If the official SQL returns zero rows, model SQL must also return zero rows.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence

from text2sql_config import (
    DATABASE_SCHEMA,
    DB_PATH,
    GEMINI_MODEL,
    GEMINI_API_KEY,
    GROQ_MODEL,
    GROQ_API_KEY,
    LOCAL_API_KEY,
    LOCAL_BASE_URL,
    SQL_LLM_PROVIDER,
    LOCAL_MODEL,
)
from text2sql_core import (
    execute_with_single_reprompt,
    execute_sql_query,
    generate_sql_query,
    get_llm_client,
    split_sql_queries,
)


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
    generated_sql_error: Optional[str] = None
    reprompt_used: bool = False


RESOURCE_RETRY_WAIT_SECONDS = 15
RESOURCE_RETRY_MAX_ATTEMPTS = 5


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Text2SQL by comparing SQL execution outputs."
    )
    parser.add_argument(
        "--dataset",
        default="evaluation_dataset.json",
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--db-path",
        default=DB_PATH,
        help="Path to SQLite database.",
    )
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
        "--provider",
        default=SQL_LLM_PROVIDER,
        choices=["gemini", "groq", "local"],
        help="LLM provider to use.",
    )
    parser.add_argument(
        "--show-sql",
        action="store_true",
        help="Print gold and generated SQL per example.",
    )
    return parser.parse_args()


def _parse_case_numbers(values: Optional[Sequence[str]]) -> Optional[set[int]]:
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


def _load_cases(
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


def _resolve_model_and_key(provider: str) -> tuple[str, str]:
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
            "Set it in text2sql_config.py or pass --api-key."
        )

    return model_name, api_key


def _run_sql_text(db_path: str, sql_text: str) -> tuple[Optional[List[tuple]], Optional[str]]:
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


def _is_resource_exhausted_text(error_text: str) -> bool:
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


def _call_with_resource_retry(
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
                if _is_resource_exhausted_text(result_error):
                    if attempt == max_attempts:
                        raise RuntimeError(result_error)
                    sleep_for = wait_seconds if attempt == 1 else wait_seconds * 2
                    time.sleep(sleep_for)
                    continue
            return result
        except Exception as error:
            if _is_resource_exhausted_text(str(error)) and attempt < max_attempts:
                sleep_for = wait_seconds if attempt == 1 else wait_seconds * 2
                time.sleep(sleep_for)
                last_error = error
                continue
            raise

    raise RuntimeError(str(last_error) if last_error else "Resource retry attempts exhausted")


def _normalize_value(value: Any) -> str:
    if value is None:
        return "<NULL>"
    if isinstance(value, float):
        return f"{value:.8f}".rstrip("0").rstrip(".")
    return str(value).strip()


def _normalize_rows(rows: Iterable[Sequence[Any]]) -> List[tuple[str, ...]]:
    return [tuple(_normalize_value(value) for value in row) for row in rows]


def _row_contains_all_values(candidate_row: Sequence[str], target_row: Sequence[str]) -> bool:
    candidate_counter = Counter(candidate_row)
    target_counter = Counter(target_row)
    for value, required_count in target_counter.items():
        if candidate_counter[value] < required_count:
            return False
    return True


def _gold_subset_of_predicted(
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
            if _row_contains_all_values(predicted_row, gold_row):
                used_predicted[predicted_index] = True
                found_match = True
                break

        if not found_match:
            return False

    return True


def _evaluate_case(case: EvalCase, db_path: str, client, show_sql: bool) -> EvalResult:
    started_at = time.perf_counter()

    gold_rows_raw, gold_error = _run_sql_text(db_path, case.gold_query)
    if gold_error:
        duration = time.perf_counter() - started_at
        return EvalResult(
            index=case.index,
            question=case.question,
            difficulty=case.difficulty,
            passed=False,
            reason=f"Invalid gold SQL: {gold_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=None,
        )

    try:
        initial_sql = _call_with_resource_retry(
            operation=lambda: generate_sql_query(case.question, DATABASE_SCHEMA, client),
        )
        execution_outcome = _call_with_resource_retry(
            operation=lambda: execute_with_single_reprompt(
                question=case.question,
                schema=DATABASE_SCHEMA,
                db_path=db_path,
                sql_query=initial_sql,
                client=client,
            ),
            result_error_getter=lambda result: (
                str(result.get("error", "")) if isinstance(result, dict) else None
            ),
        )
    except Exception as llm_error:
        duration = time.perf_counter() - started_at
        return EvalResult(
            index=case.index,
            question=case.question,
            difficulty=case.difficulty,
            passed=False,
            reason=f"LLM request failed after retries: {llm_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=str(llm_error),
            reprompt_used=False,
        )
    generated_sql = execution_outcome["sql_query"]
    predicted_error = execution_outcome["error"] or None
    reprompt_used = execution_outcome["reprompt_used"]

    predicted_rows_raw: Optional[List[tuple]] = []
    if not predicted_error:
        predicted_rows_raw, rerun_error = _run_sql_text(db_path, generated_sql)
        if rerun_error:
            predicted_error = rerun_error

    gold_rows = _normalize_rows(gold_rows_raw or [])
    predicted_rows = _normalize_rows(predicted_rows_raw or [])

    if predicted_error:
        passed = False
        reason = f"Generated SQL execution error: {predicted_error}"
    else:
        passed = _gold_subset_of_predicted(gold_rows, predicted_rows)
        reason = "PASS" if passed else "Gold result rows are not contained in model result rows"

    duration = time.perf_counter() - started_at

    if show_sql:
        print("\n" + "=" * 80)
        print(f"Case #{case.index} | {case.difficulty}")
        print(f"Question: {case.question}")
        if reprompt_used:
            print("Auto-reprompt used: yes")
        print("Gold SQL:")
        print(case.gold_query)
        print("Generated SQL:")
        print(generated_sql)

    return EvalResult(
        index=case.index,
        question=case.question,
        difficulty=case.difficulty,
        passed=passed,
        reason=reason,
        generated_sql=generated_sql,
        gold_rows=len(gold_rows),
        predicted_rows=len(predicted_rows),
        duration_sec=duration,
        generated_sql_error=predicted_error,
        reprompt_used=reprompt_used,
    )


def _print_summary(results: Sequence[EvalResult]) -> None:
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    accuracy = (passed / total * 100.0) if total else 0.0

    print("\n" + "#" * 80)
    print("Text2SQL SQL-Only Evaluation Summary")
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

    print("\nFailed cases:")
    any_failed = False
    for result in results:
        if not result.passed:
            any_failed = True
            print(
                f"- #{result.index} [{result.difficulty}] {result.question}\n"
                f"  Reason: {result.reason}"
            )

    if not any_failed:
        print("- None")


def _save_results_json(
    path: str,
    args: argparse.Namespace,
    model_name: str,
    results: Sequence[EvalResult],
) -> None:
    payload = {
        "config": {
            "dataset": args.dataset,
            "db_path": args.db_path,
            "difficulty": args.difficulty,
            "provider": args.provider,
            "model": model_name,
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
            }
            for result in results
        ],
    }

    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = _parse_args()

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    if not os.path.exists(args.db_path):
        raise FileNotFoundError(f"Database not found: {args.db_path}")

    try:
        selected_case_numbers = _parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    model_name, api_key = _resolve_model_and_key(args.provider)
    client_kwargs = {
        "provider": args.provider,
        "api_key": api_key,
        "model": model_name,
    }
    if args.provider.strip().lower() == "local":
        client_kwargs["base_url"] = LOCAL_BASE_URL

    client = get_llm_client(**client_kwargs)

    cases = _load_cases(args.dataset, args.difficulty, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        "Running SQL-only evaluation "
        f"on {len(cases)} cases using {args.provider}/{model_name} ..."
    )

    results: List[EvalResult] = []
    for position, case in enumerate(cases, start=1):
        result = _evaluate_case(case, args.db_path, client, args.show_sql)
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{position:>3}/{len(cases)}] #{case.index:>3} {status} | "
            f"gold_rows={result.gold_rows}, model_rows={result.predicted_rows} | "
            f"{result.duration_sec:.2f}s"
        )

    _print_summary(results)

    output_json_path = "results.json"
    _save_results_json(output_json_path, args, model_name, results)
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()
