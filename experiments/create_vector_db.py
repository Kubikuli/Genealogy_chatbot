# Read genealogy Excel data and convert them to short texts
import os
import shutil
import pandas as pd

# Toggle: wipe existing DBs before rebuilding
RESET_DB = True

# Persist directories for each collection
PERSIST_DIR_BAPTISM = "./databases/chroma_db_baptism"
PERSIST_DIR_MARRIAGE = "./databases/chroma_db_marriage"
PERSIST_DIR_DEATH = "./databases/chroma_db_death"

################
# BAPTISM DATA
################

# Simple mapping of village codes to full names
PLACE_CODE_MAP = {
    "PRV": "Nový Přerov",
    "FRL": "Frelichov",
    "GTF": "Dobré Pole",
}

def map_place(value):
    # Check for NaN values
    if pd.isna(value):
        return "unknown"
    raw = str(value).strip()
    # Map known codes; leave everything else as-is
    return PLACE_CODE_MAP.get(raw.upper(), raw if raw else "unknown")

# Convert each row into a textual summary
def row_to_text_baptism(row):
    # Get name of village code and convert to full name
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

    # Check for mother's maiden name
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

# Load Excel
df_bap = pd.read_excel("genealogy_data.xlsm", sheet_name="N", nrows=13199, skiprows=[1])

# Helper function to safely convert to int
def safe_int(value):
    """Convert value to int, handling NaN and whitespace strings."""
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:  # Empty string after stripping
            return None
    try:
        return int(float(value))  # float() first handles "1234.0" strings
    except (ValueError, TypeError):
        return None

# Create baptism documents with metadata
docs_baptism = []
for _, row in df_bap.iterrows():
    text = row_to_text_baptism(row)
    metadata = {
        "record_type": "baptism",
        "person_id": str(row['IDX']) if pd.notna(row['IDX']) else None,
        "given_name": str(row['Jmeno STD']).strip() if pd.notna(row['Jmeno STD']) else None,
        "surname": str(row['Prijmeni STD']).strip() if pd.notna(row['Prijmeni STD']) else None,
        "year": safe_int(row['YR']),
        "place": map_place(row['Kde']),
    }
    docs_baptism.append({"text": text, "metadata": metadata})

###################
# MARRIAGE DATA
###################
def row_to_text_marriage(row):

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

df_mar = pd.read_excel("genealogy_data.xlsm", sheet_name="ONew", nrows=2690, skiprows=[1889])

# Create marriage documents with metadata
docs_marriage = []
for _, row in df_mar.iterrows():
    text = row_to_text_marriage(row)
    metadata = {
        "record_type": "marriage",
        "groom_id": str(row['ZN IDX']) if pd.notna(row['ZN IDX']) else None,
        "groom_name": f"{row['ZN JM ST']} {row['ZN PR ST']}" if pd.notna(row['ZN JM ST']) else None,
        "bride_id": str(row['N OBC ST']) if pd.notna(row['N OBC ST']) else None,
        "bride_name": f"{row['N M JM STD']} {row['N M PR ST']}" if pd.notna(row['N M JM STD']) else None,
        "year": safe_int(row['ROK']),
        "place": str(row['ZN OBEC STD']).strip() if pd.notna(row['ZN OBEC STD']) else None,
    }
    docs_marriage.append({"text": text, "metadata": metadata})

#################
# DEATHS DATA
#################
def row_to_text_death(row):

    cause_of_death = ""
    if pd.notna(row['UMRTI']):
        cause_of_death = f" caused by {row['UMRTI']}"

    day = int(row['DAY']) if pd.notna(row['DAY']) else "unknown"
    month = int(row['MNT']) if pd.notna(row['MNT']) else "unknown"

    return (
        f"This is a death record. On {day}. {month}. {row['YR']} died: "
        f"Name: {row['JMENO STD']} {row['PRIJMENI STD']} at the age of {row['VEK R']} years{cause_of_death}."
    )

df_death = pd.read_excel("genealogy_data.xlsm", sheet_name="Z", nrows=4539, skiprows=[23, 44, 52, 66, 78, 79, 110, 233, 247])

# Create death documents with metadata
docs_death = []
for _, row in df_death.iterrows():
    text = row_to_text_death(row)
    metadata = {
        "record_type": "death",
        "person_name": f"{row['JMENO STD']} {row['PRIJMENI STD']}" if pd.notna(row['JMENO STD']) else None,
        "year": safe_int(row['YR']),
        "age": safe_int(row['VEK R']),
    }
    docs_death.append({"text": text, "metadata": metadata})


###########
# Create vector databases
###########
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Create embeddings using a Sentence-Transformers model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

if RESET_DB:
    for persist_dir in [PERSIST_DIR_BAPTISM, PERSIST_DIR_MARRIAGE, PERSIST_DIR_DEATH]:
        if os.path.exists(persist_dir):
            print(f"Removing existing Chroma DB at {persist_dir} ...")
            shutil.rmtree(persist_dir)

# Create separate documents for each collection with metadata
docs_baptism_final = [Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_baptism]
docs_marriage_final = [Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_marriage]
docs_death_final = [Document(page_content=d["text"], metadata=d["metadata"]) for d in docs_death]

# Store in separate vector DBs
print("Building baptism database...")
db_baptism = Chroma.from_documents(docs_baptism_final, embedding, persist_directory=PERSIST_DIR_BAPTISM)
print(f"Baptism database built with {len(docs_baptism_final)} entries")

print("Building marriage database...")
db_marriage = Chroma.from_documents(docs_marriage_final, embedding, persist_directory=PERSIST_DIR_MARRIAGE)
print(f"Marriage database built with {len(docs_marriage_final)} entries")

print("Building deaths database...")
db_death = Chroma.from_documents(docs_death_final, embedding, persist_directory=PERSIST_DIR_DEATH)
print(f"Death database built with {len(docs_death_final)} entries")

print(f"\nTotal entries: {len(docs_baptism_final) + len(docs_marriage_final) + len(docs_death_final)}")
