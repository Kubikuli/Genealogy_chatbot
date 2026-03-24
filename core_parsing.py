"""Parsing helpers for model outputs and SQL snippets."""

from __future__ import annotations

import re
from typing import List, Optional


def extract_fenced_block(response_text: str, language: str) -> Optional[str]:
    text = response_text.strip()
    fenced_match = re.search(
        rf"```{re.escape(language)}\\s*(.*?)\\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_match:
        return fenced_match.group(1).strip()
    return None


def extract_sql_from_response(response_text: str) -> str:
    text = response_text.strip()
    fenced_sql = extract_fenced_block(text, "sql")
    if fenced_sql is not None:
        return fenced_sql

    # Robust fallback for malformed markdown fences.
    # Strip a leading fence (```sql / ```SQL / ```) even if closing fence is missing.
    text = re.sub(r"^\s*```\s*sql\b\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*```\s*", "", text)

    # Strip a trailing fence (```) even if opening fence is missing.
    text = re.sub(r"\s*```\s*$", "", text)

    return text.strip()


def extract_json_from_response(response_text: str) -> str:
    text = response_text.strip()

    fenced_json = extract_fenced_block(text, "json")
    if fenced_json is not None:
        return fenced_json

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(0).strip()

    return text


def extract_where_filters(sql_or_filters: str) -> str:
    """Extract a pure WHERE filter expression from model output."""
    text = sql_or_filters.strip().rstrip(";").strip()
    if not text:
        return "1 = 0"

    # Handles outputs like: WHERE x = 1 AND y = 2
    direct_where = re.sub(r"^\s*where\b", "", text, flags=re.IGNORECASE).strip()
    if direct_where != text:
        return direct_where or "1 = 0"

    # Handles full SQL outputs by extracting text after first WHERE.
    where_match = re.search(r"\bwhere\b(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if where_match:
        filters = where_match.group(1).strip()
        cutoff_match = re.search(
            r"\b(group\s+by|order\s+by|limit|having|union|intersect|except)\b",
            filters,
            flags=re.IGNORECASE,
        )
        if cutoff_match:
            filters = filters[:cutoff_match.start()].strip()
        return filters or "1 = 0"

    # If there are SQL statement keywords but no WHERE, avoid injecting invalid template content.
    if re.search(r"\b(select|from|join|with)\b", text, flags=re.IGNORECASE):
        return "1 = 0"

    # Assume model returned only a filter expression.
    return text


def split_sql_queries(query: str) -> List[str]:
    """Split semicolon-separated SQL text into individual statements."""
    return [statement.strip() for statement in query.split(";") if statement.strip()]
