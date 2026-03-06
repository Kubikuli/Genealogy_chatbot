# LLM provider selection: "gemini", "groq", or "local"
LLM_PROVIDER = "local"

# - "sql_only": model should output SQL directly (current behavior)
# - "reasoning": model may explain reasoning; SQL is extracted from output
SQL_GENERATION_MODE = "sql_only"

# API Keys - Replace with your actual API keys
GEMINI_API_KEY = "YOUR_API_KEY_HERE"
GROQ_API_KEY = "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"
LOCAL_API_KEY = ""

# Model names per provider
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"
# LOCAL_MODEL = "./model-gguf/XiYanSQL-QwenCoder-32B-2504.Q4_K_M.gguf"
LOCAL_MODEL = "./model-gguf/SiriusAI-Text2SQL-32B-v3.Q4_K_M.gguf"

# URL of locally running vLLM server
LOCAL_BASE_URL = "http://localhost:9876/v1"

DB_PATH = "./databases/matriky_frelichov.db"

SQL_PROMPT_TEMPLATE = """
## Task:
Transform a natural language question into an SQL query based on the given SQLite database schema.

## Core Guidelines:
- Carefully review both the question and the provided schema to ensure the query fully addresses the information requested.
- **Use Table Aliases** to prevent ambiguity and correctly label results. For example, `SELECT n1.jmeno AS jmeno_osoby FROM narozeni n1`.
- Reference only columns present in the schema.
- Return only the SQL query, no explanations or markdown.
- When working with pricina_umrti column make sure to exclude NULL values.
- Never create JOINs based on a person's name.
- For joins: `narozeni.IDX_osoby` can be joined with `narozeni.otec_IDX` or `narozeni.matka_IDX` or `svatby.zenich_IDX` or `svatby.nevesta_IDX` only
- Never output DELETE or UPDATE statements, only SELECT.
- Always include full name (jmeno and prijmeni).
- When searching for specific person records, always query for ALL information available in the record
- If the question asks for answer based on number of occurances, return also the count in the output.
- If you can get all the inforamtion from a single table, do not use JOIN.
- All the names and village names are in **UPPERCASE format with no diacritics** (eg. Nováková -> NOVAK, Rychlá -> RYCHLY, Mlátičková -> MLATICKA).

## Input:
Generate an SQL query that answers the question: `{question}`.
The query should be based on the following database schema:
{schema}

## Few-shot examples:
{few_shot_block}


## Output:
Based on your instructions, here is the SQL query I have generated to answer the question `{question}`:
```sql
"""

SQL_REASONING_PROMPT_TEMPLATE = """
## System prompt:
You are an SQL expert. Given an SQLite database schema and a question. Think step-by-step to analyze the schema, identify the necessary tables and columns, and plan the query logic, double-check column names. Then, provide the final SQL code inside a markdown block.

- **Use Table Aliases** to prevent ambiguity and correctly label results. For example, `SELECT n1.jmeno AS jmeno_osoby FROM narozeni n1`.
- Never output DELETE or UPDATE statements, only SELECT.
- Always include full name (jmeno and prijmeni).
- If the question asks for answer based on number of occurances, return also the count in the output.
- If you can get all the inforamtion from a single table, do not use JOIN.
- When searching for specific person records, always query for ALL information available in the record

## Evidence:
- For joins: `narozeni.IDX_osoby` can be joined with `narozeni.otec_IDX` or `narozeni.matka_IDX` or `svatby.zenich_IDX` or `svatby.nevesta_IDX` only.
- Never create JOINs on a person's name.
- pricina_umrti column includes many empty values, make sure to exclude NULL values when querying it.
- All the names and village names are in **UPPERCASE format with no diacritics** (eg. Nováková -> NOVAK, Rychlá -> RYCHLY, Mlátičková -> MLATICKA).
- When searching for the surname of father, query column prijmeni (father and his child always have same surnames)

## User prompt:
Generate an SQL query that answers the question: `{question}`.
The query should be based on the following database schema:
{schema}

## Few-shot examples:
{few_shot_block}

## Response Format:
<think>
[Your reasoning process goes here]
</think>
```sql
[Your SQL query goes here]
```
"""

SQL_REPAIR_PROMPT_TEMPLATE = """
You are a SQL Debugger. The previous SQLite query generated failed or returned no results.
Generate a corrected SQL query for the same user question.

Rules:
Analyze the error, double-check the schema, and provide a corrected SQL query in a markdown block.
- If previous query used otec_prijmeni, use just prijmeni instead.
- Queries should always include full names, both jmeno and prijmeni.
- Check for correct forms of searched names (all the names in the database are in base male form ALL UPPERCASE and without diacritics(eg. eg. Kotásková -> KOTASEK, Lůčná -> LUCNY)).
- In case no rows were returned, try to use %LIKE% operator instead of = for surname/name searches along with shortened name to account for potential discrepancies in names (eg. = TRNITA -> LIKE %TRNIT%).

User question:
{question}

Database schema:
{schema}

Failed SQL query:
{failed_sql_query}

Failure reason:
{failure_reason}
"""

SQL_FEW_SHOT_EXAMPLES = [
    {
        "question": "Jak se jmenovaly rodiče Markéty Šalamounové narozené roku 1843?",
        "sql": "SELECT * FROM narozeni WHERE jmeno = 'MARKETA' AND prijmeni = 'SALAMOUN' AND rok = 1843;",
    },
    {
        "question": "Kolik bylo úmrtí na sněť v 19. století?",
        "sql": "SELECT COUNT(*) AS pocet FROM umrti WHERE rok_umrti BETWEEN 1801 AND 1900 AND pricina_umrti = 'SNET';",
    },
    {
        "question": "Měla Marie Hubená narozená v roce 1833 nějaké potomky, pokud ano, jak se jmenovaly?.",
        "sql": "SELECT * FROM narozeni WHERE matka_IDX = (SELECT IDX_osoby FROM narozeni WHERE jmeno = 'MARIE' AND prijmeni = 'HUBENA' AND rok = 1833);",
    },
    {
        "question": "Jak se jmenuje nejstarší sourozenec Jana Jahody narozené 1859?",
        "sql": "SELECT * FROM narozeni WHERE IDX_osoby != (SELECT IDX_osoby FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'JAHODA' AND rok = 1859) AND (otec_IDX = (SELECT otec_IDX FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'JAHODA' AND rok = 1859) OR matka_IDX = (SELECT matka_IDX FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'JAHODA' AND rok = 1859)) ORDER BY rok ASC LIMIT 1;",
    },
]

NL_ANSWER_PROMPT_TEMPLATE = """
You are a Czech genealogy expert. Answer in language based on input question. Based on the SQL database query results, provide a natural, conversational answer to the user's question.
Use provided Semantic rules to check for correctness of family relationships. If there is a record that is in clash with the rules, mention it and give reasons why it cant be correct. 

### Guidelines
- Answer in natural language, don't mention SQL or technical details
- If no results found, say so politely
- Summarize the information clearly
- For multiple records, organize the information logically
- Check if all the semantic rules are followed by the records.

### Semantic rules
- Mother must be younger than 63 years but older than 13 years
- Father must be younger than 83 years but older than 14 years
- Two siblings must be born on the same day (or 1 day apart) or more than 8 months apart
- Death must be the last event of the person

Question: {question}

Database query results:
{sql_results}

Answer:
"""

DATABASE_SCHEMA = """
CREATE TABLE narozeni (
    IDX_osoby TEXT PRIMARY KEY, -- Unique identifier for people
    jmeno TEXT, -- Person's first name (in all UPPERCASE format without diacritics)
    prijmeni TEXT, -- Person's last name (same as father) (UPPERCASE format, no diacritics, male versions only (meaning without -OVA ending etc.))
    den INTEGER, -- Day of birth
    mesic INTEGER, -- Month of birth
    rok INTEGER, -- Year of birth
    obec TEXT, -- Place of birth (e.g., FRELICHOV, NOVY PREROV, DOBRE POLE)
    otec_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    otec_jmeno TEXT, -- Father's first name (UPPERCASE format, no diacritics)
    otec_povolani TEXT, -- Father's profession
    matka_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    matka_jmeno TEXT, -- Mother's first name (UPPERCASE format, no diacritics)
    matka_prijmeni TEXT, -- Mother's surname (UPPERCASE format, no diacritics)
    kmotr1_jmeno TEXT,
    kmotr1_prijmeni TEXT,
    kmotr2_jmeno TEXT,
    kmotr2_prijmeni TEXT
);

CREATE TABLE svatby (
    ID_svatby TEXT PRIMARY KEY, -- Unique
    farnost TEXT, -- Place of marriage (one of: FRELICHOV, NOVY PREROV, DOBRE POLE)
    den INTEGER, -- Day of marriage
    mesic INTEGER, -- Month of marriage
    rok INTEGER, -- Year of marriage
    zenich_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    zenich_jmeno TEXT,
    zenich_prijmeni TEXT,
    zenich_obec TEXT,
    zenich_povolani TEXT,
    zenich_vek TEXT,
    nevesta_IDX TEXT, -- Unique person identifier for bride
    nevesta_jmeno TEXT,
    nevesta_prijmeni TEXT,
    nevesta_obec TEXT,
    nevesta_vek TEXT,
    svedek1_jmeno TEXT,
    svedek1_prijmeni TEXT,
    svedek2_jmeno TEXT,
    svedek2_prijmeni TEXT
);

CREATE TABLE umrti (
    den INTEGER, -- Day of death
    mesic INTEGER, -- Month of death
    rok_umrti INTEGER, -- Year of death
    rok_narozeni INTEGER, -- Year of birth
    IDX_osoby TEXT, -- Unique id, foreign key referencing IDX_osoby
    jmeno TEXT,
    prijmeni TEXT,
    obec TEXT, -- Place of death (UPPERCASE, no diacritics)
    vek_roky TEXT, -- The age at which the person died (in years)
    vek_mesice TEXT,
    vek_dny TEXT,
    pricina_umrti TEXT -- Cause of death (UPPERCASE, no diacritics) [contains a lot of NULL values]
);
"""
