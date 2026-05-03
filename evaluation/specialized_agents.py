"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           evaluation/specialized_agents.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Evaluation script for Specialized agents without routing.

Usage:          python specialized_agents.py [--cases case_numbers]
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
from core.public_api import run_specialized_sql_agent

from utils import (
    EvalResult,
    SpecializedEvalCase,
    add_case_filter_args,
    build_client,
    gold_subset_of_predicted,
    load_specialized_cases,
    normalize_rows,
    parse_case_numbers,
    print_summary,
    run_sql_text,
    save_results_json,
    validate_inputs,
)


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_JSON = str(EVALUATION_DIR / "results" / "specialized_agents_eval.json")
DEFAULT_DATASET = str(EVALUATION_DIR / "specialized_agents_dataset.json")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for specialized agents evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate specialized agents directly, without routing."
    )
    add_case_filter_args(parser)
    return parser.parse_args()


def evaluate_case(case: SpecializedEvalCase, db_path: str, sql_client) -> EvalResult:
    """
    Evaluate a single specialized agent case by comparing generated SQL to expected gold query.
    Returns evaluation result with pass/fail status and execution metrics.
    """
    started_at = time.perf_counter()

    # Execute gold standard query to get expected results
    gold_rows_raw, gold_error = run_sql_text(db_path, case.gold_query)
    if gold_error:
        # Gold query is invalid
        duration = time.perf_counter() - started_at
        return EvalResult(
            index=case.index,
            question=case.question,
            difficulty="Unknown",
            passed=False,
            reason=f"Invalid gold SQL: {gold_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=None,
            reprompt_used=False,
            agent_used=case.target_agent,
            fallback_used=False,
        )

    # Run the Specialized agent to generate SQL for this question
    try:
        execution_outcome = run_specialized_sql_agent(
            agent_name=case.target_agent,
            question=case.question,
            schema=DATABASE_SCHEMA,
            db_path=db_path,
            sql_client=sql_client,
        )
    except Exception as llm_error:
        duration = time.perf_counter() - started_at
        return EvalResult(
            index=case.index,
            question=case.question,
            difficulty="Unknown",
            passed=False,
            reason=f"Specialized agent request failed: {llm_error}",
            generated_sql="",
            gold_rows=0,
            predicted_rows=0,
            duration_sec=duration,
            generated_sql_error=str(llm_error),
            reprompt_used=False,
            agent_used=case.target_agent,
            fallback_used=False,
        )

    generated_sql = execution_outcome["sql_query"]
    predicted_error = execution_outcome["error"] or None

    predicted_rows_raw = []

    if not predicted_error:
        predicted_rows_raw, rerun_error = run_sql_text(db_path, generated_sql)
        if rerun_error:
            predicted_error = rerun_error

    # Normalize row data for comparison
    gold_rows = normalize_rows(gold_rows_raw or [])
    predicted_rows = normalize_rows(predicted_rows_raw or [])

    if predicted_error:
        passed = False
        reason = f"Generated SQL execution error: {predicted_error}"
    else:
        # Check if gold standard rows are subset of predicted rows
        passed = gold_subset_of_predicted(gold_rows, predicted_rows)
        reason = "PASS" if passed else "Expected results are not contained in retrieved rows"

    duration = time.perf_counter() - started_at
    return EvalResult(
        index=case.index,
        question=case.question,
        difficulty="Unknown",
        passed=passed,
        reason=reason,
        generated_sql=generated_sql,
        gold_rows=len(gold_rows),
        predicted_rows=len(predicted_rows),
        duration_sec=duration,
        generated_sql_error=predicted_error,
        reprompt_used=execution_outcome["reprompt_used"],
        agent_used=case.target_agent,
        fallback_used=False,
    )


def main() -> None:
    """Main evaluation pipeline for specialized agents."""
    args = parse_args()
    validate_inputs(DEFAULT_DATASET)

    try:
        selected_case_numbers = parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    sql_client, sql_model_name = build_client(SQL_LLM_PROVIDER)
    cases = load_specialized_cases(DEFAULT_DATASET, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        f"Running specialized-agent evaluation on {len(cases)} cases "
        f"from {DEFAULT_DATASET} using SQL={SQL_LLM_PROVIDER}/{sql_model_name} ..."
    )

    # Evaluate each case and collect results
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

    print_summary(results, "Specialized Agents")

    output_json_path = DEFAULT_OUTPUT_JSON
    save_results_json(
        output_json_path,
        evaluation_name="Specialized Agents",
        dataset_path=DEFAULT_DATASET,
        sql_model_name=sql_model_name,
        router_model_name="n/a",
        results=results,
    )
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()
