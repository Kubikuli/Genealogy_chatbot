"""
Shared configuration for the Text2SQL chatbot.
"""

# Google Gemini API Key - Replace with your actual API key
GEMINI_API_KEY = "YOUR_API_KEY_HERE"

# Database path
DB_PATH = "./databases/matriky_frelichov.db"

# Quick-start examples for one-click prompts
QUICK_QUESTIONS = [
    "How many people were born in Frelichov in 18th century?",
    "What did father of Jan Novak do for a living?",
    "How many deaths were caused by cholera each ten years?",
    "Who were the parents of Marie Valentin?",
    "What do you know about family of Antonin Hubeny born 1741?",
    "Did any woman marry more than 3 times?",
]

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
