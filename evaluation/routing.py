"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           evaluation/routing.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Evaluates router decisions only, without running SQL generation.

Usage:          python routing.py [--cases case_numbers]
"""


from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.runtime import NLP_LLM_PROVIDER
from core.public_api import route_question_to_agent

from utils import (
    RoutingEvalCase,
    RoutingEvalResult,
    add_case_filter_args,
    build_client,
    load_routing_cases,
    parse_case_numbers,
    validate_inputs,
)


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_JSON = str(EVALUATION_DIR / "results" / "routing_eval.json")
DEFAULT_DATASET = str(EVALUATION_DIR / "routing_dataset.json")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for routing evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate routing decisions only.")
    add_case_filter_args(parser)
    return parser.parse_args()


def evaluate_case(case: RoutingEvalCase, router_client) -> RoutingEvalResult:
    """Evaluate a single routing case."""
    started_at = time.perf_counter()

    try:
        # Query the router and normalize its response
        route = route_question_to_agent(case.question, router_client)
        predicted_agent = str(route.get("agent", "")).strip()
        if not predicted_agent:
            predicted_agent = "default_sql_agent"
        confidence_raw = route.get("confidence_score", 0.0)
        try:
            route_confidence_score = float(confidence_raw)
        except (TypeError, ValueError):
            route_confidence_score = 0.0
        route_reasoning = str(route.get("reasoning", "")).strip()
        passed = predicted_agent == case.expected_agent
        reason = "PASS" if passed else f"Expected {case.expected_agent}, got {predicted_agent}"
    except Exception as error:
        predicted_agent = "<error>"
        route_confidence_score = 0.0
        route_reasoning = ""
        passed = False
        reason = f"Routing request failed: {error}"

    duration = time.perf_counter() - started_at
    return RoutingEvalResult(
        index=case.index,
        question=case.question,
        passed=passed,
        reason=reason,
        expected_agent=case.expected_agent,
        predicted_agent=predicted_agent,
        route_confidence_score=route_confidence_score,
        route_reasoning=route_reasoning,
        duration_sec=duration,
    )


def print_summary(results: Sequence[RoutingEvalResult]) -> None:
    """Print a summary of routing evaluation results."""
    total = len(results)
    passed = sum(1 for result in results if result.passed)
    failed = total - passed
    accuracy = (passed / total * 100.0) if total else 0.0

    print("\n" + "#" * 80)
    print("Routing Evaluation Summary")
    print("#" * 80)
    print(f"Total cases:   {total}")
    print(f"Passed:        {passed}")
    print(f"Failed:        {failed}")
    print(f"Accuracy:      {accuracy:.2f}%")

    # Summarize predicted versus expected agent counts
    print("\nAgent usage (Predicted/Expected):")
    predicted_counts = Counter(result.predicted_agent for result in results)
    expected_counts = Counter(result.expected_agent for result in results)
    all_agent_names = sorted(set(predicted_counts) | set(expected_counts))
    for agent_name in all_agent_names:
        predicted = predicted_counts.get(agent_name, 0)
        expected = expected_counts.get(agent_name, 0)
        print(f"- {agent_name}: {predicted}/{expected}")

    # List only the misrouted cases
    print("\nFailed cases:")
    any_failed = False
    for result in results:
        if not result.passed:
            any_failed = True
            print(
                f"- #{result.index} {result.question}\n"
                f"  Expected: {result.expected_agent} | Predicted: {result.predicted_agent}"
            )

    if not any_failed:
        print("- None")


def save_results_json(
    path: str,
    dataset_path: str,
    router_model_name: str,
    results: Sequence[RoutingEvalResult],
) -> None:
    """Save routing evaluation results to a JSON file."""
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "config": {
            "evaluation": "routing",
            "dataset": dataset_path,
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
                "passed": result.passed,
                "reason": result.reason,
                "expected_agent": result.expected_agent,
                "predicted_agent": result.predicted_agent,
                "route_confidence_score": result.route_confidence_score,
                "route_reasoning": result.route_reasoning,
                "duration_sec": result.duration_sec,
            }
            for result in results
        ],
    }

    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)


def main() -> None:
    """Run the routing-only evaluation pipeline."""
    args = parse_args()
    validate_inputs(DEFAULT_DATASET)

    try:
        selected_case_numbers = parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    router_client, router_model_name = build_client(NLP_LLM_PROVIDER)
    cases = load_routing_cases(DEFAULT_DATASET, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        f"Running routing-only evaluation on {len(cases)} cases "
        f"from {DEFAULT_DATASET} using Router={NLP_LLM_PROVIDER}/{router_model_name} ..."
    )

    results: List[RoutingEvalResult] = []
    for position, case in enumerate(cases, start=1):
        result = evaluate_case(case, router_client)
        results.append(result)

        status = "PASS" if result.passed else "FAIL"
        print(
            f"[{position:>3}/{len(cases)}] #{case.index:>3} {status} | "
            f"expected={result.expected_agent} | predicted={result.predicted_agent} | "
            f"{result.duration_sec:.2f}s"
        )

    print_summary(results)

    # Write the JSON report for later inspection
    output_json_path = DEFAULT_OUTPUT_JSON
    save_results_json(
        output_json_path,
        dataset_path=DEFAULT_DATASET,
        router_model_name=router_model_name,
        results=results,
    )
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()
