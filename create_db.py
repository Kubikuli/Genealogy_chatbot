# Read genealogy Excel data and convert them to short texts
import os
import shutil
import pandas as pd

# Load Excel
df = pd.read_excel("genealogy_data.xlsm", sheet_name="N", nrows=200, skiprows=[1])

# Convert each row into a textual summary
def row_to_text(row):
    return (
        f"This entry is about {row['Jmeno STD']} {row['Prijmeni STD']}. First name: {row['Jmeno STD']}, Surname: {row['Prijmeni STD']}; was born {row['YR']}. "
        f"Father: {row.get('OtecJmSTD', 'unknown')}, Mother: {row.get('M MN STD', 'unknown')}. "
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
