"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           evaluation/general_sql_agent.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Evaluates the text2SQL capability of General agent.

Usage:          python general_sql_agent.py [--cases case_numbers]
"""


from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.runtime import DB_PATH, SQL_LLM_PROVIDER
from config.db_schema import DATABASE_SCHEMA
from core.generation import execute_with_single_reprompt, generate_sql_query

from utils import (
    EvalCase,
    EvalResult,
    add_case_filter_args,
    build_client,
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
DEFAULT_OUTPUT_JSON = str(EVALUATION_DIR / "results" / "general_sql_agent_eval.json")
DEFAULT_DATASET = str(EVALUATION_DIR / "general_sql_agent_dataset.json")
# Can be also run with full_pipeline_dataset.json to evaluate
# the General agent on all cases and compare to agentic system.


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for General agent evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate the text2SQL capability of General agent."
    )
    add_case_filter_args(parser)
    return parser.parse_args()


def evaluate_case(case: EvalCase, db_path: str, sql_client) -> EvalResult:
    """Evaluate a single General agent case and return its result record."""
    started_at = time.perf_counter()

    # Execute the gold query first then compare the model output against it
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
            agent_used="default_sql_agent",
            fallback_used=False,
        )

    try:
        initial_sql = generate_sql_query(case.question, DATABASE_SCHEMA, sql_client)
        execution_outcome = execute_with_single_reprompt(
            question=case.question,
            schema=DATABASE_SCHEMA,
            db_path=db_path,
            sql_query=initial_sql,
            client=sql_client,
        )
    except Exception as llm_error:
        duration = time.perf_counter() - started_at
        return EvalResult(
            index=case.index,
            question=case.question,
            difficulty=case.difficulty,
            passed=False,
            reason=f"Failed to generate SQL: {llm_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=str(llm_error),
            reprompt_used=False,
            agent_used="default_sql_agent",
            fallback_used=False,
        )

    generated_sql = execution_outcome["sql_query"]
    predicted_error = execution_outcome["error"] or None

    predicted_rows_raw = []
    if not predicted_error:
        predicted_rows_raw, rerun_error = run_sql_text(db_path, generated_sql)
        if rerun_error:
            predicted_error = rerun_error

    # Normalize rows before comparing the gold and predicted result sets
    gold_rows = normalize_rows(gold_rows_raw or [])
    predicted_rows = normalize_rows(predicted_rows_raw or [])

    if predicted_error:
        passed = False
        reason = f"Generated SQL execution error: {predicted_error}"
    else:
        passed = gold_subset_of_predicted(gold_rows, predicted_rows)
        reason = "PASS" if passed else "Expected results are not contained in retrieved rows"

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
        reprompt_used=execution_outcome["reprompt_used"],
        agent_used="default_sql_agent",
        fallback_used=False,
    )


def main() -> None:
    """Run the General agent evaluation pipeline."""
    args = parse_args()
    validate_inputs(DEFAULT_DATASET)

    try:
        selected_case_numbers = parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    sql_client, sql_model_name = build_client(SQL_LLM_PROVIDER)
    cases = load_cases(DEFAULT_DATASET, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        f"Running General agent evaluation on {len(cases)} cases "
        f"from {DEFAULT_DATASET} using SQL={SQL_LLM_PROVIDER}/{sql_model_name} ..."
    )

    results: List[EvalResult] = []
    for position, case in enumerate(cases, start=1):
        result = evaluate_case(case, DB_PATH, sql_client)
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{position:>3}/{len(cases)}] #{case.index:>3} {status} | "
            f"agent={result.agent_used} | "
            f"gold_rows={result.gold_rows}, model_rows={result.predicted_rows} | "
            f"{result.duration_sec:.2f}s"
        )

    print_summary(results, "General agent")

    output_json_path = DEFAULT_OUTPUT_JSON
    save_results_json(
        output_json_path,
        evaluation_name="General agent",
        dataset_path=DEFAULT_DATASET,
        sql_model_name=sql_model_name,
        router_model_name="N/A",
        results=results,
    )
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()
