"""
Build SQL database from genealogy Excel data.
Creates three tables: baptism, marriage, and death records.
"""

import os
import sqlite3
import pandas as pd

# Database path
DB_PATH = "./databases/genealogy.db"

# Simple mapping of village codes to full names
PLACE_CODE_MAP = {
    "PRV": "Nový Přerov",
    "FRL": "Frelichov",
    "GTF": "Dobré Pole",
}

def map_place(value):
    """Map place codes to full names."""
    if pd.isna(value):
        return None
    raw = str(value).strip()
    return PLACE_CODE_MAP.get(raw.upper(), raw if raw else None)

def safe_int(value):
    """Convert value to int, handling NaN and whitespace strings."""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None

def safe_str(value):
    """Convert value to string, handling NaN."""
    if pd.isna(value):
        return None
    return str(value).strip() if str(value).strip() else None

# Remove existing database if it exists
if os.path.exists(DB_PATH):
    print(f"Removing existing database at {DB_PATH}...")
    os.remove(DB_PATH)

# Create connection
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

print("Creating database schema...")

################
# BAPTISM TABLE
################
cursor.execute("""
CREATE TABLE baptism (
    person_id TEXT PRIMARY KEY,
    given_name TEXT,
    surname TEXT,
    birth_day INTEGER,
    birth_month INTEGER,
    birth_year INTEGER,
    birth_place TEXT,
    father_id TEXT,
    father_given_name TEXT,
    father_surname TEXT,
    father_profession TEXT,
    mother_id TEXT,
    mother_given_name TEXT,
    mother_surname TEXT,
    mother_maiden_name TEXT
)
""")

print("Loading baptism data from Excel...")
df_bap = pd.read_excel("genealogy_data.xlsm", sheet_name="N", nrows=13199, skiprows=[1, 3251, 3372, 8843, 1993, 3747])

baptism_records = []
for _, row in df_bap.iterrows():
    baptism_records.append((
        safe_str(row['IDX']),  # person_id
        safe_str(row['Jmeno STD']),  # given_name
        safe_str(row['Prijmeni STD']),  # surname
        safe_int(row['DEN']),  # birth_day
        safe_int(row['MNT']),  # birth_month
        safe_int(row['YR']),  # birth_year
        map_place(row['Kde']),  # birth_place
        safe_str(row['O IDX']),  # father_id
        safe_str(row['OtecJmSTD']),  # father_given_name
        safe_str(row['Prijmeni STD']),  # father_surname (same as person's surname)
        safe_str(row['Povolani Std']),  # father_profession
        safe_str(row['M IDX']),  # mother_id
        safe_str(row['M MN STD']),  # mother_given_name
        safe_str(row['Prijmeni STD']),  # mother_surname (after marriage, same as person's)
        safe_str(row['M PR STD']),  # mother_maiden_name
    ))

cursor.executemany("""
    INSERT INTO baptism (
        person_id, given_name, surname, birth_day, birth_month, birth_year, 
        birth_place, father_id, father_given_name, father_surname, father_profession,
        mother_id, mother_given_name, mother_surname, mother_maiden_name
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", baptism_records)

print(f"Inserted {len(baptism_records)} baptism records")

###################
# MARRIAGE TABLE
###################
cursor.execute("""
CREATE TABLE marriage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    groom_id TEXT,
    groom_given_name TEXT,
    groom_surname TEXT,
    groom_father_name TEXT,
    groom_mother_name TEXT,
    bride_id TEXT,
    bride_given_name TEXT,
    bride_surname TEXT,
    marriage_day INTEGER,
    marriage_month INTEGER,
    marriage_year INTEGER,
    marriage_place TEXT
)
""")

print("Loading marriage data from Excel...")
df_mar = pd.read_excel("genealogy_data.xlsm", sheet_name="ONew", nrows=2690, skiprows=[1889])

marriage_records = []
for _, row in df_mar.iterrows():
    marriage_records.append((
        safe_str(row['ZN IDX']),  # groom_id
        safe_str(row['ZN JM ST']),  # groom_given_name
        safe_str(row['ZN PR ST']),  # groom_surname
        safe_str(row['ZN FT ST']),  # groom_father_name
        safe_str(row['Z MT ST']),  # groom_mother_name
        safe_str(row['N OBC ST']),  # bride_id
        safe_str(row['N M JM STD']),  # bride_given_name
        safe_str(row['N M PR ST']),  # bride_surname
        safe_int(row['DEN']),  # marriage_day
        safe_int(row['MESIC']),  # marriage_month
        safe_int(row['ROK']),  # marriage_year
        safe_str(row['ZN OBEC STD']),  # marriage_place
    ))

cursor.executemany("""
    INSERT INTO marriage (
        groom_id, groom_given_name, groom_surname, groom_father_name, groom_mother_name,
        bride_id, bride_given_name, bride_surname, marriage_day, marriage_month, 
        marriage_year, marriage_place
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
""", marriage_records)

print(f"Inserted {len(marriage_records)} marriage records")

#################
# DEATH TABLE
#################
cursor.execute("""
CREATE TABLE death (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    given_name TEXT,
    surname TEXT,
    death_day INTEGER,
    death_month INTEGER,
    death_year INTEGER,
    age_years INTEGER,
    cause_of_death TEXT
)
""")

print("Loading death data from Excel...")
df_death = pd.read_excel("genealogy_data.xlsm", sheet_name="Z", nrows=4539, skiprows=[23, 44, 52, 66, 78, 79, 110, 233, 247])

death_records = []
for _, row in df_death.iterrows():
    death_records.append((
        safe_str(row['JMENO STD']),  # given_name
        safe_str(row['PRIJMENI STD']),  # surname
        safe_int(row['DAY']),  # death_day
        safe_int(row['MNT']),  # death_month
        safe_int(row['YR']),  # death_year
        safe_int(row['VEK R']),  # age_years
        safe_str(row['UMRTI']),  # cause_of_death
    ))

cursor.executemany("""
    INSERT INTO death (
        given_name, surname, death_day, death_month, death_year, 
        age_years, cause_of_death
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
""", death_records)

print(f"Inserted {len(death_records)} death records")

# Create indexes for better query performance
print("\nCreating indexes...")
cursor.execute("CREATE INDEX idx_baptism_person ON baptism(given_name, surname, birth_year)")
cursor.execute("CREATE INDEX idx_baptism_father ON baptism(father_id)")
cursor.execute("CREATE INDEX idx_baptism_mother ON baptism(mother_id)")
cursor.execute("CREATE INDEX idx_baptism_place ON baptism(birth_place)")
cursor.execute("CREATE INDEX idx_baptism_year ON baptism(birth_year)")
# Note: No separate index on person_id needed since it's the PRIMARY KEY

cursor.execute("CREATE INDEX idx_marriage_groom ON marriage(groom_given_name, groom_surname)")
cursor.execute("CREATE INDEX idx_marriage_bride ON marriage(bride_given_name, bride_surname)")
cursor.execute("CREATE INDEX idx_marriage_year ON marriage(marriage_year)")
cursor.execute("CREATE INDEX idx_marriage_place ON marriage(marriage_place)")

cursor.execute("CREATE INDEX idx_death_person ON death(given_name, surname, death_year)")
cursor.execute("CREATE INDEX idx_death_year ON death(death_year)")

# Commit and close
conn.commit()

# Print statistics
print("\n" + "="*60)
print("DATABASE STATISTICS")
print("="*60)

cursor.execute("SELECT COUNT(*) FROM baptism")
baptism_count = cursor.fetchone()[0]
print(f"Baptism records: {baptism_count}")

cursor.execute("SELECT COUNT(*) FROM marriage")
marriage_count = cursor.fetchone()[0]
print(f"Marriage records: {marriage_count}")

cursor.execute("SELECT COUNT(*) FROM death")
death_count = cursor.fetchone()[0]
print(f"Death records: {death_count}")

print(f"\nTotal records: {baptism_count + marriage_count + death_count}")
print("="*60)

conn.close()
print(f"\n✓ Database created successfully at {DB_PATH}")
