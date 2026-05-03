#!/usr/bin/env python3
"""Validate model surname transformation against a golden dataset."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = Path(__file__).resolve().with_name("surname_test_dataset.csv")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from core.clients import (  # pylint: disable=wrong-import-position
    get_llm_client,
)
from surname_fixing.prompts import (  # pylint: disable=wrong-import-position
    SURNAME_TRANSFORM_PROMPT_TEMPLATE,
)
from config.runtime import (  # pylint: disable=wrong-import-position
    GOOGLE_AI_API_KEY,
    GEMINI_MODEL,
)


@dataclass(frozen=True)
class DatasetRow:
    input_surname: str
    golden_results: Set[str]


_GOOGLE_SURNAME_CACHE: Dict[str, str] = {}
_GOOGLE_CLIENT = get_llm_client(provider="google", api_key=GOOGLE_AI_API_KEY, model=GEMINI_MODEL)


def _transform_surname_with_google(surname: str) -> str:
    cleaned = surname.strip()
    if not cleaned:
        return ""

    cached = _GOOGLE_SURNAME_CACHE.get(cleaned)
    if cached is not None:
        return cached

    prompt = SURNAME_TRANSFORM_PROMPT_TEMPLATE.format(question="", surname=cleaned)
    transformed = _GOOGLE_CLIENT.generate(prompt).strip()

    _GOOGLE_SURNAME_CACHE[cleaned] = transformed
    return transformed


def normalize_surname_pipeline(surname: str) -> str:
    """Use only model output for surname transformation evaluation."""
    return _transform_surname_with_google(surname).strip()


def load_dataset(dataset_path: Path) -> List[DatasetRow]:
    rows: List[DatasetRow] = []
    with dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(
            line for line in csv_file if line.strip() and not line.lstrip().startswith("#")
        )
        for index, row in enumerate(reader, start=2):
            input_surname = (row.get("input_surname") or "").strip()
            golden_raw = (row.get("golden_result") or "").strip()

            if not input_surname or not golden_raw:
                raise ValueError(
                    f"Invalid row {index}: both input_surname and golden_result are required."
                )

            golden_results = {golden_raw.strip()}
            if not golden_results:
                raise ValueError(f"Invalid row {index}: golden_result produced an empty set.")

            rows.append(DatasetRow(input_surname=input_surname, golden_results=golden_results))

    if not rows:
        raise ValueError("Dataset is empty. Add at least one data row.")

    return rows


def check_rows(rows: Sequence[DatasetRow]) -> int:
    failed = 0
    for row in rows:
        predicted = normalize_surname_pipeline(row.input_surname)
        is_subset = {predicted}.issubset(row.golden_results)

        if is_subset:
            print(
                f"PASS | input='{row.input_surname}' | predicted='{predicted}' "
                f"| golden={sorted(row.golden_results)}"
            )
        else:
            failed += 1
            print(
                f"FAIL | input='{row.input_surname}' | predicted='{predicted}' "
                f"| golden={sorted(row.golden_results)}"
            )

    print(f"\nSummary: {len(rows) - failed}/{len(rows)} passed, {failed} failed.")
    return failed


def main() -> int:
    rows = load_dataset(DATASET_PATH)
    return check_rows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
