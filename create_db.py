# Read genealogy Excel data and convert them to short texts
import os
import shutil
import pandas as pd

################
# BAPTISM DATA
################
# Load Excel
df = pd.read_excel("genealogy_data.xlsm", sheet_name="N", nrows=13199, skiprows=[1])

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
def row_to_text(row):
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
        mother_second_part = f", her maiden name: {row['M PR STD']}"

    return (
        f"This entry is about {row['Jmeno STD']} {row['Prijmeni STD']} [ID: {row['IDX']}]. "
        f"Was born {row['DEN']}. {row['MNT']}. {row['YR']} in {place} village. "
        f"Father: {father_part}, Mother: {row['M MN STD']}{mother_second_part}. "
    )

texts = [row_to_text(r) for _, r in df.iterrows()]

###########
# Create vector database
###########
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Persist directory for Chroma
PERSIST_DIR = "./chroma_db"

# Toggle: wipe existing DB before rebuilding
RESET_DB = True

if RESET_DB and os.path.exists(PERSIST_DIR):
    print(f"Removing existing Chroma DB at {PERSIST_DIR} ...")
    shutil.rmtree(PERSIST_DIR)

# Turn into documents
docs = [Document(page_content=t) for t in texts]

# Create embeddings using a Sentence-Transformers model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # Worked really well for English
# embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Store in a local vector DB (fresh build if RESET_DB=True)
db = Chroma.from_documents(docs, embedding, persist_directory=PERSIST_DIR)

print("Database built with", len(docs), "entries")
