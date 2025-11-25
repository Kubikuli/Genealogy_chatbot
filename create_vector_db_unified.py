# Create unified vector database for self-querying across all record types
import os
import shutil
import pandas as pd
import unicodedata

# Toggle: wipe existing DB before rebuilding
RESET_DB = True

# Persist directory for unified collection
PERSIST_DIR_UNIFIED = "./databases/chroma_db_unified"

################
# SHARED UTILITIES
################

# Simple mapping of village codes to full names
PLACE_CODE_MAP = {
    "PRV": "Nový Přerov",
    "FRL": "Frelichov",
    "GTF": "Dobré Pole",
}

def map_place(value):
    """Map village codes to full names."""
    if pd.isna(value):
        return "unknown"
    raw = str(value).strip()
    return PLACE_CODE_MAP.get(raw.upper(), raw if raw else "unknown")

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

def normalize_text(value):
    """Return lowercase, accent-stripped version for robust matching.
    
    - Returns None for NaN/empty.
    - Uses casefold for better lowercasing.
    - Strips diacritics via NFKD normalization.
    """
    if pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    s = s.casefold()
    # Remove combining marks (accents)
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if unicodedata.category(c) != 'Mn')
    return s

################
# BAPTISM DATA
################

def row_to_text_baptism(row):
    """Convert baptism row to textual summary."""
    place = map_place(row['Kde'])

    father_part = ""
    if pd.notna(row['OtecJmSTD']):
        father_part = f"{row['OtecJmSTD']} {row['Prijmeni STD']}"
        if pd.notna(row['O IDX']):
            father_part += f" [ID: {row['O IDX']}]"
        if pd.notna(row['Povolani Std']):
            father_part += f", profession: {row['Povolani Std']}"
    else:
        father_part = "unknown"

    mother_second_part = ""
    if pd.notna(row['M IDX']):
        mother_second_part = f" [ID: {row['M IDX']}]"
    if pd.notna(row['M PR STD']):
        mother_second_part += f", her maiden name: {row['M PR STD']}"

    return (
        f"This record is about {row['Jmeno STD']} {row['Prijmeni STD']} [ID: {row['IDX']}]. "
        f"Was born {row['DEN']}. {row['MNT']}. {row['YR']} in {place} village. "
        f"Father: {father_part}, Mother: {row['M MN STD']}{mother_second_part}. "
    )

print("Loading baptism data...")
df_bap = pd.read_excel("genealogy_data.xlsm", sheet_name="N", nrows=13199, skiprows=[1])

docs_baptism = []
for _, row in df_bap.iterrows():
    text = row_to_text_baptism(row)
    place_full = map_place(row['Kde'])
    
    # For unified DB, we need common fields across all record types
    # Use given_name and surname for baptisms
    given = str(row['Jmeno STD']).strip() if pd.notna(row['Jmeno STD']) else None
    surname = str(row['Prijmeni STD']).strip() if pd.notna(row['Prijmeni STD']) else None
    
    metadata = {
        "record_type": "baptism",
        "person_id": str(row['IDX']) if pd.notna(row['IDX']) else None,
        "year": safe_int(row['YR']),
        "place": place_full,
        # Common normalized fields for filtering
        "given_name_norm": normalize_text(given),
        "surname_norm": normalize_text(surname),
        "place_norm": normalize_text(place_full),
        # Keep original for display
        "given_name": given,
        "surname": surname,
    }
    docs_baptism.append({"text": text, "metadata": metadata})

###################
# MARRIAGE DATA
###################

def row_to_text_marriage(row):
    """Convert marriage row to textual summary."""
    husband_parents_part = ""
    if pd.notna(row['ZN FT ST']):
        husband_parents_part = f", son of {row['ZN FT ST']}"
        if pd.notna(row['Z MT ST']):
            husband_parents_part += f" and {row['Z MT ST']}"
    else:
        if pd.notna(row['Z MT ST']):
            husband_parents_part = f", son of {row['Z MT ST']}"
    
    year = int(row['ROK']) if pd.notna(row['ROK']) else "unknown"

    return (
        f"This is a marriage record. On {row['DEN']}. {row['MESIC']}. {year} in {row['ZN OBEC STD']} were married: "
        f"Husband: {row['ZN JM ST']} {row['ZN PR ST']} [ID: {row['ZN IDX']}] {husband_parents_part} and "
        f"Wife: {row['N M JM STD']} {row['N M PR ST']} [ID: {row['N OBC ST']}]."
    )

print("Loading marriage data...")
df_mar = pd.read_excel("genealogy_data.xlsm", sheet_name="ONew", nrows=2690, skiprows=[1889])

docs_marriage = []
for _, row in df_mar.iterrows():
    text = row_to_text_marriage(row)
    place_full = str(row['ZN OBEC STD']).strip() if pd.notna(row['ZN OBEC STD']) else None
    
    groom_name = f"{row['ZN JM ST']} {row['ZN PR ST']}" if pd.notna(row['ZN JM ST']) else None
    bride_name = f"{row['N M JM STD']} {row['N M PR ST']}" if pd.notna(row['N M JM STD']) else None
    
    metadata = {
        "record_type": "marriage",
        "groom_id": str(row['ZN IDX']) if pd.notna(row['ZN IDX']) else None,
        "bride_id": str(row['N OBC ST']) if pd.notna(row['N OBC ST']) else None,
        "year": safe_int(row['ROK']),
        "place": place_full,
        # Normalized fields for filtering
        "groom_name_norm": normalize_text(groom_name),
        "bride_name_norm": normalize_text(bride_name),
        "place_norm": normalize_text(place_full),
        # Keep original for display
        "groom_name": groom_name,
        "bride_name": bride_name,
    }
    docs_marriage.append({"text": text, "metadata": metadata})

#################
# DEATH DATA
#################

def row_to_text_death(row):
    """Convert death row to textual summary."""
    cause_of_death = ""
    if pd.notna(row['UMRTI']):
        cause_of_death = f" caused by {row['UMRTI']}"

    day = int(row['DAY']) if pd.notna(row['DAY']) else "unknown"
    month = int(row['MNT']) if pd.notna(row['MNT']) else "unknown"

    return (
        f"This is a death record. On {day}. {month}. {row['YR']} died: "
        f"Name: {row['JMENO STD']} {row['PRIJMENI STD']} at the age of {row['VEK R']} years{cause_of_death}."
    )

print("Loading death data...")
df_death = pd.read_excel("genealogy_data.xlsm", sheet_name="Z", nrows=4539, skiprows=[23, 44, 52, 66, 78, 79, 110, 233, 247])

docs_death = []
for _, row in df_death.iterrows():
    text = row_to_text_death(row)
    person_name = f"{row['JMENO STD']} {row['PRIJMENI STD']}" if pd.notna(row['JMENO STD']) else None
    
    metadata = {
        "record_type": "death",
        "year": safe_int(row['YR']),
        "age": safe_int(row['VEK R']),
        # Normalized fields for filtering
        "person_name_norm": normalize_text(person_name),
        # Keep original for display
        "person_name": person_name,
    }
    docs_death.append({"text": text, "metadata": metadata})

###########
# Create unified vector database
###########
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Use same embedding model for consistency
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if RESET_DB and os.path.exists(PERSIST_DIR_UNIFIED):
    print(f"Removing existing unified Chroma DB at {PERSIST_DIR_UNIFIED} ...")
    shutil.rmtree(PERSIST_DIR_UNIFIED)

# Combine all documents into a single list
print("\nCombining all records into unified database...")
all_docs = []

all_docs.extend([Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_baptism])
all_docs.extend([Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_marriage])
all_docs.extend([Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_death])

# Build single unified vector DB
print(f"Building unified database with {len(all_docs)} total entries...")
print(f"  - Baptisms: {len(docs_baptism)}")
print(f"  - Marriages: {len(docs_marriage)}")
print(f"  - Deaths: {len(docs_death)}")

db_unified = Chroma.from_documents(all_docs, embedding, persist_directory=PERSIST_DIR_UNIFIED)

print(f"\n✓ Unified database built successfully at {PERSIST_DIR_UNIFIED}")
print(f"✓ Total entries: {len(all_docs)}")
