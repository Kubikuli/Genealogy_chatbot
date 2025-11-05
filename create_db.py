# Read genealogy Excel data and convert them to short texts
import os
import shutil
import pandas as pd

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
texts_baptism = [row_to_text_baptism(r) for _, r in df_bap.iterrows()]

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
texts_marriage = [row_to_text_marriage(r) for _, r in df_mar.iterrows()]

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
texts_death = [row_to_text_death(r) for _, r in df_death.iterrows()]


###########
# Create vector databases
###########
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Create embeddings using a Sentence-Transformers model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Toggle: wipe existing DBs before rebuilding
RESET_DB = True

# Persist directories for each collection
PERSIST_DIR_BAPTISM = "./chroma_db_baptism"
PERSIST_DIR_MARRIAGE = "./chroma_db_marriage"
PERSIST_DIR_DEATH = "./chroma_db_death"

if RESET_DB:
    for persist_dir in [PERSIST_DIR_BAPTISM, PERSIST_DIR_MARRIAGE, PERSIST_DIR_DEATH]:
        if os.path.exists(persist_dir):
            print(f"Removing existing Chroma DB at {persist_dir} ...")
            shutil.rmtree(persist_dir)

# Create separate documents for each collection
docs_baptism = [Document(page_content=t) for t in texts_baptism]
docs_marriage = [Document(page_content=t) for t in texts_marriage]
docs_death = [Document(page_content=t) for t in texts_death]

# Store in separate vector DBs
print("Building baptism database...")
db_baptism = Chroma.from_documents(docs_baptism, embedding, persist_directory=PERSIST_DIR_BAPTISM)
print(f"Baptism database built with {len(docs_baptism)} entries")

print("Building marriage database...")
db_marriage = Chroma.from_documents(docs_marriage, embedding, persist_directory=PERSIST_DIR_MARRIAGE)
print(f"Marriage database built with {len(docs_marriage)} entries")

print("Building deaths database...")
db_death = Chroma.from_documents(docs_death, embedding, persist_directory=PERSIST_DIR_DEATH)
print(f"Death database built with {len(docs_death)} entries")

print(f"\nTotal entries: {len(docs_baptism) + len(docs_marriage) + len(docs_death)}")
