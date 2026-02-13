"""
Core Text2SQL logic: LLM prompting, SQL execution, and result formatting.
"""

from __future__ import annotations

import sqlite3
from typing import Iterable, List, Optional, Sequence, Tuple

from google import genai


def get_gemini_client(api_key: str) -> genai.Client:
    """Get the Gemini API client."""
    return genai.Client(api_key=api_key)


def generate_sql_query(question: str, schema: str, client: genai.Client) -> str:
    """Generate SQL query from a natural language question."""
    prompt = f"""
### Instructions:
Your task is to convert a question into a SQL query, given a SQLite database schema.
Adhere to these rules:
- **Deliberately go through the question and database schema word by word** to appropriately answer the question
- **Use Table Aliases** to prevent ambiguity. For example, `SELECT table1.col1, table2.col1 FROM table1 JOIN table2 ON table1.id = table2.id`.
- Use LIKE with % for partial name matches (e.g., WHERE given_name LIKE '%Jan%')
- Return only the SQL query, no explanations or markdown
- When using aggregate functions (AVG, COUNT, etc.), filter out NULL values to get meaningful results
- Never use JOIN on person's name

### Input:
Generate a SQL query that answers the question `{question}`.
This query will run on a database whose schema is represented in this string:
{schema}

-- baptism.person_id can be joined with baptism.father_id or baptism.mother_id or marriage.groom_id or marriage.bride_id

### Response:
Based on your instructions, here is the SQL query I have generated to answer the question `{question}`:
```sql
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    sql_query = response.text

    # Clean up the response - remove markdown code blocks and special tokens
    sql_query = sql_query.strip()

    if sql_query.startswith("```sql"):
        sql_query = sql_query[6:].strip()
    if sql_query.startswith("```"):
        sql_query = sql_query[3:].strip()
    if sql_query.endswith("```"):
        sql_query = sql_query[:-3].strip()

    return sql_query.strip()


def execute_sql_query(
    db_path: str, query: str
) -> Tuple[Optional[List[tuple]], Optional[List[str]], Optional[str]]:
    """Execute SQL query and return results."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        column_names = [description[0] for description in cursor.description]
        conn.close()
        return results, column_names, None
    except Exception as exc:
        return None, None, str(exc)


def format_results(results: Optional[Iterable[Sequence]], column_names: Sequence[str]) -> str:
    """Format SQL results into a readable text."""
    if not results:
        return "No records found."

    formatted_text = ""
    for row in results:
        formatted_text += "\n"
        for col_name, value in zip(column_names, row):
            if value is not None:
                formatted_text += f"{col_name}: {value}\n"

    return formatted_text.strip()


def generate_natural_answer(question: str, sql_results: str, client: genai.Client) -> str:
    """Generate natural language answer from SQL results."""
    prompt = f"""
You are a Czech genealogy expert but answer in English. Based on the database query results, provide a natural, conversational answer to the user's question.

Guidelines:
- Answer in natural language, don't mention SQL or technical details
- If no results found, say so politely
- Summarize the information clearly
- For multiple records, organize the information logically
- Use proper Czech names and terms
- Be concise but complete

Question: {question}

Database Results:
{sql_results}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text


def get_db_stats(db_path: str) -> dict:
    """Return counts for the main tables."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM baptism")
    baptism_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM marriage")
    marriage_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM death")
    death_count = cursor.fetchone()[0]
    conn.close()
    total = baptism_count + marriage_count + death_count
    return {
        "total": total,
        "baptism": baptism_count,
        "marriage": marriage_count,
        "death": death_count,
    }
