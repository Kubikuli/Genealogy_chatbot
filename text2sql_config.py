# SQL creation provider: "gemini", "groq", or "local"
SQL_LLM_PROVIDER = "local"

# Router + natural language answer
ROUTER_ANSWER_LLM_PROVIDER = "gemini"

# Based on selected mode, different prompts are send to the model
# - "sql_only": model should output SQL only
# - "reasoning": model should think step-by-step and output reasoning + SQL
SQL_GENERATION_MODE = "sql_only"

# API Keys - Replace with your actual API keys
GEMINI_API_KEY = "AIzaSyDJCTLMOGPSn8NvG1Dx06d1oQwBMeLiyEE"
GROQ_API_KEY = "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"
LOCAL_API_KEY = ""

# Model names per provider
# GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_MODEL = "gemma-3-27b-it"
GROQ_MODEL = "llama-3.3-70b-versatile"
LOCAL_MODEL = "./model-gguf/XiYanSQL-QwenCoder-32B-2504.Q4_K_M.gguf"
# LOCAL_MODEL = "./model-gguf/SiriusAI-Text2SQL-32B-v3.Q4_K_M.gguf"

# URL of locally running vLLM server
LOCAL_BASE_URL = "http://localhost:9876/v1"

DB_PATH = "./databases/matriky_frelichov.db"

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

SQL_SPECIALIZED_TEMPLATE_PROMPT = """
You are an SQLite assistant. Based on the database schema and user question return filters that will be used in the SQL query.

## System prompt:  
- Use column names from the schema with specific table prefixes (Examples: 'narozeni.jmeno', 'umrti.rok').
- Always write the filters for the 'narozeni' table, even if the question is about marriages or deaths.
- Always query for base narozeni.jmeno/prijmeni even if the question includes info about parents.
- Names, surnames, village names and causes of death are in **UPPERCASE format with no diacritics**.
- Put names and surnames into base form (czech 1. pád jednotného čísla v mužské formě), Examples: Novákovou -> NOVAK, Rychlého -> RYCHLY, Svobodovou -> SVOBODA.
- Return ONLY one WHERE-clause expression, not a full SQL query.
- The application will replace '__FILTERS__' in the template with your expression.
- The filters will be used in the SQL template, use the template only as a reference, DO NOT include it in your answer.
- Choose only one person to include in the filters, the one with most information specified in the question.
- Return only the filter expression, no markdown and no explanation.

## Few-shot examples:
Example 1:
Question: Co víš o dětech Jana Veselého a Terezy Brajdičové narozené 15.10.1838?
Output:
WHERE narozeni.jmeno = 'TEREZA' AND narozeni.prijmeni = 'BRAJDIC' AND narozeni.den = 15 AND narozeni.mesic = 10 AND narozeni.rok = 1838

Example 2:
Question: Jak se jmenovaly děti Františka Kulešiče narozeného 1712?
Output:
WHERE narozeni.jmeno = 'FRANTISEK' AND narozeni.prijmeni = 'KULESIC' AND narozeni.rok = 1712


## Schema:
{schema}

## User question:
{question}

## SQL template:
{sql_template}

## Output Filters:
"""

SQL_SPECIALIZED_FILTER_REPAIR_PROMPT_TEMPLATE = """
You are a SQL expert filter debugger.
The previous WHERE filters failed or returned no rows.

Rules:
- Return only corrected WHERE filters no markdown and no explanation.
- Put or keep names/surnames/villages/causes in UPPERCASE and without diacritics.
- Put names and surnames into Czech base male form (examples: Novákovou -> NOVAK, Svobodovou -> SVOBODA, Rychlého -> RYCHLY).
- If previous filters used a strict surname equality (= or !=), prefer LIKE 'SURNAME%' form.
- Replace all 'narozeni.otec_prijmeni', with 'narozeni.prijmeni'.

Database schema:
{schema}

User question:
{question}

Failed filters:
{failed_filters}

Failure reason:
{failure_reason}

Fixed filters:
"""

ROUTER_PROMPT_TEMPLATE = """
You are a router that chooses one context-retrieval agent for genealogy questions. Choose based on what user asked for and what details he specified.

## Available agents:
1) person_lookup_agent
    - for question about more details of a specified person or his marriage.
    - Example: "Jakub Novák se narodil roku 1724 ve Frelichově. Jaké máš další informace o něm a jeho svatbách?"
2) siblings_lookup_agent
    - for questions about sibling of a specified person or questions that require information about person's siblings to be answered.
    - Example: "Měl Jakub Novák narozený v roce 1724 nějaké sourozence? Pokud ano, jak se jmenovali?"
3) parents_lookup_agent
    - for questions requiring information about parents of a specified person.
    - Example: "Jak se jmenovali a kdy se narodili rodiče Jakuba Nováka narozeného v roce 1724?"
4) children_lookup_agent
    - for questions requiring information about children of a specified person.
    - Example: "Měl Jakub Novák narozený v roce 1724 nějaké děti? Pokud ano, jak se jmenovaly a kdy se narodily?"
5) rodokmen_lookup_agent
    - for questions asking for complete male ancestry line (or rodokmen) of a person. Recursively finds all male ancestors.
    - Example: "Jaký je rodokmen Jana Svobody narozeného roku 1812? Zobraz všechny jeho předky v přímé otcovské linii."
6) default_sql_agent
    - when none of the specialized agents are fit. For questions asking for statistics or a general list of records.
7) out_of_scope_agent
    - Questions like: "How are you?".

## Rules:
- Choose exactly one agent.
- If confidence is low choose default_sql_agent.
- Return ONLY valid JSON following the schema, no markdown, no code blocks.

## Required JSON schema:
{{
    "agent": "default_sql_agent|person_lookup_agent|siblings_lookup_agent|parents_lookup_agent|children_lookup_agent|rodokmen_lookup_agent|out_of_scope_agent",
    "confidence_score": [0-1 float representing confidence in the choice, where 1 is very confident],
    "reasoning": "Your reasoning behind the chosen agent."
}}

Question: {question}
"""

NL_ANSWER_PROMPT_TEMPLATE = """
You are a Czech genealogy expert. Answer in language based on input question. Based on the SQL database query results, provide a natural, conversational answer to the user's question.
Use provided Semantic rules to check for correctness of family relationships. If there is a record that is in clash with the rules, mention it and give reasons why it cant be correct. 

### Guidelines
- Answer in natural language, don't mention SQL or technical details
- If no results found, say so politely
- Summarize the information clearly
- For multiple records, organize the information logically
- All the words in the database are in czech but stripped of diacritics and in uppercase, put them into correct form in the answer (Examples: NOVAK -> Novák/Nováková, SNET -> sněť).
- Check if all the semantic rules are followed by the records.

### Semantic rules
- Mentioned years must make logic sense
- Mother must be younger than 63 years but older than 13 years
- Father must be younger than 83 years but older than 14 years
- Death date of parents must be after birth of their children (father can die max 9 months before his child is born)
- Two siblings must be born on the same day (or 1 day apart) or more than 8 months apart but not more than 50 years apart
- Siblings must have both the same father and the same mother
- Death must be the last event of the person
- Person can marry only after his spouse have died

Question: {question}

Database query results:
{sql_results}

Answer:
"""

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

DATABASE_SCHEMA = """
【Schema】
# Table: narozeni
[
(IDX_osoby:TEXT, Primary Key, Unique identifier of a person),
(jmeno:TEXT, Person's first name, Examples: [MARIE, ANTONIN, JOSEF]),
(prijmeni:TEXT, Person's last name (same as father), Examples: [SVOBODA, HULEK, NOVOTNY]),
(den:INTEGER, Day of birth),
(mesic:INTEGER, Month of birth),
(rok:INTEGER, Year of birth),
(obec:TEXT, Place of birth, Examples: [FRELICHOV, NOVY PREROV, DOBRE POLE]),
(otec_IDX:TEXT),
(otec_jmeno:TEXT),
(otec_povolani:TEXT),
(matka_IDX:TEXT),
(matka_jmeno:TEXT),
(matka_prijmeni:TEXT),
(kmotr1_jmeno:TEXT),
(kmotr1_prijmeni:TEXT),
(kmotr2_jmeno:TEXT),
(kmotr2_prijmeni:TEXT)
]
# Table: svatby
[
(farnost:TEXT, town where the marriage took place, Examples: [FRELICHOV, NOVY PREROV, DOBRE POLE]),
(den:INTEGER, Day of marriage),
(mesic:INTEGER, Month of marriage),
(rok:INTEGER, Year of marriage),
(zenich_IDX:TEXT),
(zenich_jmeno:TEXT, Examples: [MARTIN, JAN, ANTONIN]),
(zenich_prijmeni:TEXT, Examples: [ADAMEK, AMBROZ, ANDERSIC]),
(zenich_obec:TEXT, Groom's place of origin),
(zenich_povolani:TEXT, Examples: [LANIK, CELEDIN, DOMKAR]),
(zenich_vek:TEXT, Groom's age at marriage, Examples: [37.0, 26.0, 42.0]),
(nevesta_IDX:TEXT, Examples: [N2541_CH1019, N2541_CH1022, N2541_CH1027]),
(nevesta_jmeno:TEXT, Examples: [AGATA, ALZBETA, ANNA]),
(nevesta_prijmeni:TEXT, Examples: [BABIC, SCHNEIDER, PAVLATA]),
(nevesta_obec:TEXT, Bride's place of origin),
(nevesta_vek:TEXT, Bride's age at marriage, Examples: [28.0, 24.0, 22.0]),
(svedek1_jmeno:TEXT),
(svedek1_prijmeni:TEXT),
(svedek2_jmeno:TEXT),
(svedek2_prijmeni:TEXT)
]
# Table: umrti
[
(den:INTEGER, Day of death),
(mesic:INTEGER, Month of death),
(rok_umrti:INTEGER, Year of death),
(rok_narozeni:INTEGER, Year of birth),
(IDX_osoby:TEXT),
(jmeno:TEXT, Examples: [ADAM, AGATA, ALZBETA]),
(prijmeni:TEXT, Examples: [BLASKOVIC, STAVARIC, CZECH]),
(pribuzny_jmeno:TEXT]),
(obec:TEXT, Place of death, Examples: [DOBRE POLE, OLOMOUC, FRELICHOV]),
(vek_roky:INTEGER, Age at death (years)),
(vek_mesice:INTEGER, Age at death (months)),
(vek_dny:INTEGER, Age at death (days)),
(pricina_umrti:TEXT, Cause of death, Examples: [BEZVEDOMI, PSOTNIK, DUSNOST])
]
"""

DATABASE_SCHEMA_DDL = """
CREATE TABLE narozeni (
    IDX_osoby TEXT PRIMARY KEY, -- Unique identifier of person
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
    nevesta_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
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

# Prompt used only for testing which approach is better at fixing forms of surnames
SURNAME_TRANSFORM_PROMPT_TEMPLATE = """
You are expert at Czech surname normalization for genealogy records.

Task:
- Convert the input surname to its Czech base lemma (1. pad jednotneho cisla) and to its male form.
- Keep only the transformed surname as plain text.
- Do not add explanation, punctuation, markdown, quotes, or extra words.
- Answer with just the surname.
- Examples: Novákovou -> Novák, Svobodovou -> Svoboda, Rychlého -> Rychlý, Mlátičku -> Mlátička

Whole question with name for context:
{question}

Target surname: {surname}

Output:
"""
