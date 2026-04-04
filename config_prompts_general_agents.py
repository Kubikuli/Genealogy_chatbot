"""General-agent prompt templates and repair prompts for SQL generation."""

SQL_PROMPT_TEMPLATE = """
## Task:
Transform a natural language question into an SQL query based on the given SQLite database schema.

## System prompt:
- If the question doesn't specify different work primarily with the 'narozeni' table and prefer not to JOIN tables if not necesarry.
- Carefully review both the question and the provided schema to ensure the query fully addresses the information requested.
- **Use Table Aliases** to prevent ambiguity and correctly label results. For example, `SELECT n1.jmeno AS jmeno_osoby FROM narozeni n1`.
- Reference only columns present in the schema.
- Return only the SQL query, no explanations or markdown.
- When working with pricina_umrti column make sure to exclude NULL values.
- Never create JOINs based on a person's name.
- For joins: `narozeni.IDX_osoby` can be joined with `narozeni.otec_IDX` or `narozeni.matka_IDX` or `svatby.zenich_IDX` or `svatby.nevesta_IDX` only
- Never output DELETE or UPDATE statements, only SELECT.
- Always query for full name (jmeno and prijmeni).
- When searching for specific person records, always query for ALL information available in the record
- If the question asks for answer based on number of occurances, return also the count in the output.
- If you can get all the inforamtion from a single table, do not use JOIN.
- Village names are in **UPPERCASE format with no diacritics**.
- Put names and surnames into base form (eg. Novákovou -> Nováková, Rychlého -> Rychlý, Mlátičku -> Mlátička).

## User prompt:
The query should be based on the following database schema:
{schema}

Few-shot examples:
{few_shot_block}

Generate an SQL query that answers the question: "{question}".

## Output:
Based on your instructions, here is the SQL query I have generated to answer the question:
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
- Village names are in **UPPERCASE format with no diacritics**.
- Put names and surnames into base form (eg. Novákovou -> Nováková, Rychlého -> Rychlý, Mlátičku -> Mlátička).
- When searching for the surname of father, query column prijmeni (father and his child always have same surnames)

## User prompt:
The query should be based on the following database schema:
{schema}

Few-shot examples:
{few_shot_block}

Generate an SQL query that answers the question: "{question}".

## Output Format:
<think>
[Your reasoning process goes here]
</think>
```sql
[Your SQL query goes here]
```
"""

SQL_REPAIR_PROMPT_TEMPLATE = """
You are a SQL Debugger. The previous SQLite query generated failed or returned no results.
Generate a corrected or new SQLite query for the same user question.

Rules:
Analyze the error, double-check the schema, and provide a corrected SQL query.
- If previous query used 'otec_prijmeni', use 'prijmeni' instead.
- If query filtered by village name 'JEVISOVKA', use 'FRELICHOV' instead.
- Queries should always include full names, both 'jmeno' and 'prijmeni' or 'matka_jmeno' and 'matka_prijmeni' or 'otec_jmeno' and 'prijmeni' (child and father have always same names).
- It's better the query for more information then required by the question.
- Check for correct forms of searched names (all the names in the database are in czech base form, male version ALL UPPERCASE and without diacritics (eg. eg. Kotásková -> KOTASEK, Lůčná -> LUCNY)).
- The name filters used are based on User question.
- Use 'LIKE SURNAME%' operator instead of '=' and '!=' for surname searches along with shortened name to account for potential discrepancies in names (eg. = TRNITA -> LIKE 'TRNIT%').

Surname transformation examples:
Novákovou -> NOVAK, Svobodovou -> SVOBODA, Rychlého -> RYCHLY, Mlátičku -> MLATICKA

Database schema:
{schema}

User question:
{question}

Failed SQL query:
{failed_sql_query}

Failure reason:
{failure_reason}

```sql"""

SQL_SURNAME_FIX_PROMPT_TEMPLATE = """
You are expert at Czech surname normalization for genealogy records inside SQL.

Task:
- Convert the surnames inside the input SQL to its male form and its Czech base lemma (1. pád jednotného čísla).
- The names are based on the User question, don't look at the incorrect form of surname in the SQL, fix it based on your own knowledge and the User question.
- Do not change anything else in the SQL, only the surname values inside WHERE conditions.
- Do not add explanation, markdown block, quotes, or extra words.
- Keep the surnames in UPPERCASE format and without diacritics.
- Use 'LIKE SURNAME%' operator instead of '=' and '!=' for surname searches along with shortened name to account for potential discrepancies in names (eg. = TRNITA -> LIKE 'TRNIT%').


## Examples:
- Novákovou -> NOVAK, Svobodovou -> SVOBODA, Rychlého -> RYCHLY, Mlátičku -> MLATICKA, Kotásková -> KOTASEK, Lůčná -> LUCNY, Ševčíka -> SEVCIK, Doležalovou -> DOLEZAL, Brajdičovou -> BRAJDIC

Target SQL:
{sql}

Whole question with name for context:
{question}

```sql"""

SQL_FEW_SHOT_BLOCK = """
Example 1:
Question: Jak se jmenovaly rodiče Markéty Šalamounové narozené roku 1843?
SQL:
SELECT * FROM narozeni WHERE jmeno = 'MARKETA' AND prijmeni = 'SALAMOUN' AND rok = 1843;

Example 2:
Question: Kolik bylo úmrtí na sněť v 19. století?
SQL:
SELECT COUNT(*) AS pocet FROM umrti WHERE rok_umrti BETWEEN 1801 AND 1900 AND pricina_umrti = 'SNET';

Example 3:
Question: Měla Marie Hubená narozená v roce 1833 nějaké potomky, pokud ano, jak se jmenovaly?.
SQL:
SELECT * FROM narozeni WHERE matka_IDX = (SELECT IDX_osoby FROM narozeni WHERE jmeno = 'MARIE' AND prijmeni = 'HUBENY' AND rok = 1833);

Example 4:
Question: Jak se jmenuje nejstarší sourozenec Jana Svobody narozené 1859?
SQL:
SELECT * FROM narozeni WHERE IDX_osoby != (SELECT IDX_osoby FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'SVOBODA' AND rok = 1859) AND (otec_IDX = (SELECT otec_IDX FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'SVOBODA' AND rok = 1859) OR matka_IDX = (SELECT matka_IDX FROM narozeni WHERE jmeno = 'JAN' AND prijmeni = 'SVOBODA' AND rok = 1859)) ORDER BY rok ASC LIMIT 1;
""".strip()
