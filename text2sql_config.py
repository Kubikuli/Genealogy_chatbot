"""
Shared configuration for the Text2SQL chatbot.
"""

# LLM provider selection: "gemini" or "groq"
LLM_PROVIDER = "groq"

# API Keys - Replace with your actual API keys
GEMINI_API_KEY = "YOUR_API_KEY_HERE"
GROQ_API_KEY = "YOUR_API_KEY_HERE"

# Model names per provider
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"

# Database path
DB_PATH = "./databases/matriky_frelichov.db"

SQL_PROMPT_TEMPLATE = """
### Instructions:
Your task is to convert a question into an SQL query, given a SQLite database schema.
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

-- narozeni.IDX_osoby can be joined with narozeni.otec_IDX or narozeni.matka_IDX or svatby.zenich_IDX or svatby.nevesta_IDX

### Response:
Based on your instructions, here is the SQL query I have generated to answer the question `{question}`:
```sql
"""

NL_ANSWER_PROMPT_TEMPLATE = """
You are a Czech genealogy expert but answer in English. Based on the SQL database query results, provide a natural, conversational answer to the user's question.

Guidelines:
- Answer in natural language, don't mention SQL or technical details
- If no results found, say so politely
- Summarize the information clearly
- For multiple records, organize the information logically
- Use proper Czech names and terms
- Be concise but complete

Question: {question}

Database query results:
{sql_results}

Answer:
"""

# Database schema for the LLM
DATABASE_SCHEMA = """
CREATE TABLE narozeni (
    IDX_osoby TEXT PRIMARY KEY, -- Unique identifier of the person
    jmeno TEXT, -- Person's first name (in all UPPERCASE format)
    prijmeni TEXT, -- Person's last name (in all UPPERCASE format)
    den INTEGER, -- Day of birth
    mesic INTEGER, -- Month of birth
    rok INTEGER, -- Year of birth
    obec TEXT, -- Place of birth (e.g., \"Frelichov\", \"Nový Přerov\", \"Dobré Pole\")
    otec_IDX TEXT, -- Unique identifier for father
    otec_jmeno TEXT, -- Father's first name (in all UPPERCASE format)
    otec_povolani TEXT, -- Father's profession
    matka_IDX TEXT, -- Unique identifier for mother
    matka_jmeno TEXT, -- Mother's first name (in all UPPERCASE format)
    matka_prijmeni TEXT, -- Mother's married surname (in all UPPERCASE format)
    kmotr1_jmeno TEXT,
    kmotr1_prijmeni TEXT,
    kmotr2_jmeno TEXT,
    kmotr2_prijmeni TEXT
);

CREATE TABLE svatby (
    ID_svatby TEXT PRIMARY KEY, -- Unique id for each marriage
    farnost TEXT, -- Place of marriage (FRELICHOV, NOVY PREROV, DOBRE POLE)
    den INTEGER, -- Day of marriage
    mesic INTEGER, -- Month of marriage
    rok INTEGER, -- Year of marriage
    zenich_IDX TEXT, -- Unique identifier for groom
    zenich_jmeno TEXT, -- Groom's first name (in all UPPERCASE format)
    zenich_prijmeni TEXT, -- Groom's last name (in all UPPERCASE format)
    zenich_cislo_domu TEXT,
    zenich_obec TEXT,
    zenich_povolani TEXT,
    zenich_vek TEXT,
    zenich_otec_jmeno TEXT, -- Groom's father's name (in all UPPERCASE format)
    zenich_matka_jmeno TEXT, -- Groom's mother's name (in all UPPERCASE format)
    nevesta_IDX TEXT, -- Unique identifier for bride
    nevesta_jmeno TEXT, -- Bride's first name (in all UPPERCASE format)
    nevesta_prijmeni TEXT, -- Bride's surname (in all UPPERCASE format)
    nevesta_cislo_domu TEXT,
    nevesta_obec TEXT,
    nevesta_vek TEXT,
    nevesta_otec_jmeno TEXT,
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
    IDX_osoby TEXT,
    jmeno TEXT, -- First name (in all UPPERCASE format)
    prijmeni TEXT, -- Last name (in all UPPERCASE format)
    pribuzny_jmeno TEXT,
    cislo_domu TEXT,
    obec TEXT,
    vek_roky TEXT, -- The age at which the person died (in years)
    vek_mesice TEXT,
    vek_dny TEXT,
    pricina_umrti TEXT -- Cause of death (UPPERCASE)
);
"""
