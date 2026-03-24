"""SQL execution and result formatting utilities."""

from __future__ import annotations

import sqlite3
from typing import Iterable, List, Optional, Sequence, Tuple

from core_parsing import split_sql_queries


def execute_sql_query(
    db_path: str,
    query: str,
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
