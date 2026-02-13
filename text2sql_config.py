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
CREATE TABLE baptism (
    person_id TEXT PRIMARY KEY, -- Unique identifier for the person
    given_name TEXT, -- Person's first name (in all UPPERCASE format)
    surname TEXT, -- Person's last name (in all UPPERCASE format)
    birth_day INTEGER, -- Day of birth
    birth_month INTEGER, -- Month of birth
    birth_year INTEGER, -- Year of birth
    birth_place TEXT, -- Place of birth (e.g., \"Frelichov\", \"Nový Přerov\", \"Dobré Pole\")
    father_id TEXT, -- Unique identifier for father
    father_given_name TEXT, -- Father's first name (in all UPPERCASE format)
    father_surname TEXT, -- Father's last name (in all UPPERCASE format)
    father_profession TEXT, -- Father's profession
    mother_id TEXT, -- Unique identifier for mother
    mother_given_name TEXT, -- Mother's first name (in all UPPERCASE format)
    mother_surname TEXT, -- Mother's married surname (in all UPPERCASE format)
    mother_maiden_name TEXT -- Mother's maiden name (in all UPPERCASE format)
)

CREATE TABLE marriage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, -- Unique id for each marriage
    groom_id TEXT, -- Unique identifier for groom
    groom_given_name TEXT, -- Groom's first name (in all UPPERCASE format)
    groom_surname TEXT, -- Groom's last name (in all UPPERCASE format)
    groom_father_name TEXT, -- Groom's father's name (in all UPPERCASE format)
    groom_mother_name TEXT, -- Groom's mother's name (in all UPPERCASE format)
    bride_id TEXT, -- Unique identifier for bride
    bride_given_name TEXT, -- Bride's first name (in all UPPERCASE format)
    bride_surname TEXT, -- Bride's surname (in all UPPERCASE format)
    marriage_day INTEGER, -- Day of marriage
    marriage_month INTEGER, -- Month of marriage
    marriage_year INTEGER, -- Year of marriage
    marriage_place TEXT -- Place of marriage (e.g., \"Frelichov\", \"Nový Přerov\", \"Dobré Pole\")
)

CREATE TABLE death (
    id INTEGER PRIMARY KEY AUTOINCREMENT, -- Unique id for each death record
    given_name TEXT, -- First name (in all UPPERCASE format)
    surname TEXT, -- Last name (in all UPPERCASE format)
    death_day INTEGER, -- Day of death
    death_month INTEGER, -- Month of death
    death_year INTEGER, -- Year of death
    age_years INTEGER, -- The age at which the person died (in years)
    cause_of_death TEXT -- Cause of death (UPPERCASE)
)
"""
