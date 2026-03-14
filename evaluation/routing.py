"""Evaluate router decisions only, without running SQL generation."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from text2sql_config import ROUTER_ANSWER_LLM_PROVIDER
from text2sql_core import route_question_to_agent

from utils import (
    RoutingEvalCase,
    add_common_filter_args,
    build_client,
    call_with_resource_retry,
    load_routing_cases,
    parse_case_numbers,
    validate_inputs,
)


EVALUATION_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_JSON = str(EVALUATION_DIR / "results" / "routing_eval.json")
DEFAULT_DATASET = str(EVALUATION_DIR / "routing_dataset.json")


@dataclass
class RoutingEvalResult:
    index: int
    question: str
    difficulty: str
    passed: bool
    reason: str
    expected_agent: str
    predicted_agent: str
    duration_sec: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate routing decisions only.")
    add_common_filter_args(parser)
    return parser.parse_args()


def evaluate_case(case: RoutingEvalCase, router_client) -> RoutingEvalResult:
    started_at = time.perf_counter()

    try:
        route = call_with_resource_retry(
            operation=lambda: route_question_to_agent(case.question, router_client),
        )
        predicted_agent = str(route.get("agent", "default_sql_agent")).strip() or "default_sql_agent"
        passed = predicted_agent == case.expected_agent
        reason = "PASS" if passed else f"Expected {case.expected_agent}, got {predicted_agent}"
    except Exception as error:
        predicted_agent = "<error>"
        passed = False
        reason = f"Routing request failed after retries: {error}"

    duration = time.perf_counter() - started_at
    return RoutingEvalResult(
        index=case.index,
        question=case.question,
        difficulty=case.difficulty,
        passed=passed,
        reason=reason,
        expected_agent=case.expected_agent,
        predicted_agent=predicted_agent,
        duration_sec=duration,
    )


def print_summary(results: Sequence[RoutingEvalResult]) -> None:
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

    by_difficulty: dict[str, list[RoutingEvalResult]] = defaultdict(list)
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

    print("\nPredicted agent usage:")
    predicted_counts = Counter(result.predicted_agent for result in results)
    for agent_name, count in sorted(predicted_counts.items()):
        print(f"- {agent_name}: {count}")

    print("\nExpected agent usage:")
    expected_counts = Counter(result.expected_agent for result in results)
    for agent_name, count in sorted(expected_counts.items()):
        print(f"- {agent_name}: {count}")

    print("\nFailed cases:")
    any_failed = False
    for result in results:
        if not result.passed:
            any_failed = True
            print(
                f"- #{result.index} [{result.difficulty}] {result.question}\n"
                f"  Expected: {result.expected_agent} | Predicted: {result.predicted_agent}\n"
                f"  Reason: {result.reason}"
            )

    if not any_failed:
        print("- None")


def save_results_json(
    path: str,
    dataset_path: str,
    router_model_name: str,
    results: Sequence[RoutingEvalResult],
    difficulty_filters,
) -> None:
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    payload = {
        "config": {
            "evaluation": "routing",
            "dataset": dataset_path,
            "difficulty": difficulty_filters,
            "router_provider": ROUTER_ANSWER_LLM_PROVIDER,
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
                "expected_agent": result.expected_agent,
                "predicted_agent": result.predicted_agent,
                "duration_sec": result.duration_sec,
            }
            for result in results
        ],
    }

    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    validate_inputs(DEFAULT_DATASET)

    try:
        selected_case_numbers = parse_case_numbers(args.cases)
    except ValueError as parse_error:
        raise ValueError(f"Invalid --cases value: {parse_error}") from parse_error

    router_client, router_model_name = build_client(ROUTER_ANSWER_LLM_PROVIDER)
    cases = load_routing_cases(DEFAULT_DATASET, args.difficulty, selected_case_numbers)

    if not cases:
        print("No evaluation cases matched filters.")
        return

    print(
        f"Running routing-only evaluation on {len(cases)} cases "
        f"from {DEFAULT_DATASET} using Router={ROUTER_ANSWER_LLM_PROVIDER}/{router_model_name} ..."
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

    output_json_path = args.output or DEFAULT_OUTPUT_JSON
    save_results_json(
        output_json_path,
        dataset_path=DEFAULT_DATASET,
        router_model_name=router_model_name,
        results=results,
        difficulty_filters=args.difficulty,
    )
    print(f"\nDetailed results saved to: {output_json_path}")


if __name__ == "__main__":
    main()