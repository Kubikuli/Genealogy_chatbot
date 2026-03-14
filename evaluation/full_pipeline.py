"""Evaluate the full routed Text2SQL pipeline end to end."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from text2sql_config import (
    DATABASE_SCHEMA,
    DB_PATH,
    ROUTER_ANSWER_LLM_PROVIDER,
    SQL_LLM_PROVIDER,
)
from text2sql_core import (
    run_routed_pipeline,
)

from utils import (
    EvalCase,
    EvalResult,
    add_common_filter_args,
    build_client,
    call_with_resource_retry,
    gold_subset_of_predicted,
    load_cases,
    normalize_rows,
    parse_case_numbers,
    print_summary,
    run_sql_text,
    save_results_json,
    validate_inputs,
)


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_JSON = str(EVALUATION_DIR / "results" / "full_pipeline_eval.json")
DEFAULT_DATASET = str(EVALUATION_DIR / "full_pipeline_dataset.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the full Text2SQL pipeline.")
    add_common_filter_args(parser)
    return parser.parse_args()


def evaluate_case(
    case: EvalCase,
    db_path: str,
    router_client,
    sql_client,
) -> EvalResult:
    started_at = time.perf_counter()

    gold_rows_raw, gold_error = run_sql_text(db_path, case.gold_query)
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
            reprompt_used=False,
            agent_used="unknown",
            fallback_used=False,
        )

    try:
        execution_outcome = call_with_resource_retry(
            operation=lambda: run_routed_pipeline(
                question=case.question,
                schema=DATABASE_SCHEMA,
                db_path=db_path,
                router_client=router_client,
                sql_client=sql_client,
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
            reason=f"Pipeline request failed after retries: {llm_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=str(llm_error),
            reprompt_used=False,
            agent_used="unknown",
            fallback_used=False,
        )

    generated_sql = execution_outcome["sql_query"]
    predicted_error = execution_outcome["error"] or None
    reprompt_used = execution_outcome["reprompt_used"]
    agent_used = execution_outcome["agent_used"]
    fallback_used = execution_outcome["fallback_used"]

    predicted_rows_raw = []
    if not predicted_error:
        predicted_rows_raw, rerun_error = run_sql_text(db_path, generated_sql)
        if rerun_error:
            predicted_error = rerun_error

    gold_rows = normalize_rows(gold_rows_raw or [])
    predicted_rows = normalize_rows(predicted_rows_raw or [])

    if predicted_error:
        passed = False
        reason = f"Generated SQL execution error: {predicted_error}"
    else:
        passed = gold_subset_of_predicted(gold_rows, predicted_rows)
        reason = "PASS" if passed else "Gold result rows are not contained in model result rows"

    duration = time.perf_counter() - started_at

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
        agent_used=agent_used,
        fallback_used=fallback_used,
    )


def main() -> None:
    args = parse_args()
    validate_inputs(DEFAULT_DATASET)

    try:
        selected_case_numbers = parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    sql_client, sql_model_name = build_client(SQL_LLM_PROVIDER)
    router_client, router_model_name = build_client(ROUTER_ANSWER_LLM_PROVIDER)
    cases = load_cases(DEFAULT_DATASET, args.difficulty, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        f"Running full-pipeline evaluation on {len(cases)} cases "
        f"from {DEFAULT_DATASET} using SQL={SQL_LLM_PROVIDER}/{sql_model_name}"
        + f" and Router={ROUTER_ANSWER_LLM_PROVIDER}/{router_model_name}"
        + " ..."
    )

    results: List[EvalResult] = []
    for position, case in enumerate(cases, start=1):
        result = evaluate_case(case, DB_PATH, router_client, sql_client)
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{position:>3}/{len(cases)}] #{case.index:>3} {status} | "
            f"agent={result.agent_used} | "
            f"gold_rows={result.gold_rows}, model_rows={result.predicted_rows} | "
            f"{result.duration_sec:.2f}s"
        )

    print_summary(results, "full-pipeline")

    output_json_path = args.output or DEFAULT_OUTPUT_JSON
    save_results_json(
        output_json_path,
        evaluation_name="full-pipeline",
        dataset_path=DEFAULT_DATASET,
        sql_model_name=sql_model_name,
        router_model_name=router_model_name,
        results=results,
        difficulty_filters=args.difficulty,
    )
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()
