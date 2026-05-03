"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/sql.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    SQL execution and result formatting utilities.
"""


from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import sqlparse

from .parsing import split_sql_queries


def _is_select_statement(statement: sqlparse.sql.Statement) -> bool:
    """Return True only when sqlparse classifies the statement as SELECT."""
    return statement.get_type().upper() == "SELECT"


def _open_read_only_connection(db_path: str) -> sqlite3.Connection:
    """Open SQLite database in read-only mode."""
    if db_path.startswith("file:"):
        uri = db_path
        if "mode=" not in uri:
            separator = "&" if "?" in uri else "?"
            uri = f"{uri}{separator}mode=ro"
        return sqlite3.connect(uri, uri=True)

    db_uri = Path(db_path).expanduser().resolve().as_uri()
    return sqlite3.connect(f"{db_uri}?mode=ro", uri=True)


def validate_select_only_query(query: str) -> Optional[str]:
    """
    Validate a SQL query string and return an error if it's not SELECT-only.
    Returns None if the query is valid, or an error message if invalid.
    """
    parsed_statements = [statement for statement in sqlparse.parse(query) if str(statement).strip()]
    if not parsed_statements:
        return "No SQL statement found to execute."

    for statement in parsed_statements:
        if not _is_select_statement(statement):
            return (
                "Only SELECT statements are allowed. "
                f"Received statement type: {statement.get_type().upper()}."
            )

    return None


def execute_sql_query(
    db_path: str,
    query: str,
) -> Tuple[Optional[List[tuple]], Optional[List[str]], Optional[str]]:
    """Execute SQL query and return results."""
    validation_error = validate_select_only_query(query)
    if validation_error:
        return None, None, validation_error

    try:
        with _open_read_only_connection(db_path) as conn:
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
        query_outputs.append(f"Results {index} (rows: {row_count}):\n{formatted_result}")

    # Counts are for LLMs, because they struggle to count the results
    summary_line = f"Retrieved records summary: total rows = {total_rows}; SQL statements = {len(split_queries)}"
    return "\n".join([summary_line, "", "\n\n".join(query_outputs)]), "", total_rows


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
    """Return counts of records for the main tables."""
    with _open_read_only_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM narozeni")
        narozeni_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM svatby")
        svatby_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM umrti")
        umrti_count = cursor.fetchone()[0]
    total = narozeni_count + svatby_count + umrti_count
    return {
        "total": total,
        "narozeni": narozeni_count,
        "svatby": svatby_count,
        "umrti": umrti_count,
    }
