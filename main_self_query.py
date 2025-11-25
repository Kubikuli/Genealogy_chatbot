# Self-querying retrieval with unified database for genealogy chatbot

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo

# Optional types for nicer printing when available
try:
    from langchain_classic.chains.query_constructor.schema import StructuredQuery
except Exception:
    StructuredQuery = None

# Use the same embedding model as was used to build the DB
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Load the unified database
print("Loading unified database...")
db_unified = Chroma(persist_directory="./databases/chroma_db_unified", embedding_function=embedding)
print(f"✓ Loaded unified database\n")

# Connect the LLM (for self-querying)
llm = ChatOllama(model="mistral", temperature=0)

# Define comprehensive metadata schema for the unified database
# Using actual fields from the unified DB for filtering
unified_metadata_field_info = [
    AttributeInfo(
        name="record_type",
        description="The type of record: 'baptism', 'marriage', or 'death'",
        type="string"
    ),
    AttributeInfo(
        name="year",
        description="The year when the event occurred (birth for baptism, marriage for marriage, death for death)",
        type="integer"
    ),
    AttributeInfo(
        name="place",
        description="The village/place name (e.g., 'Nový Přerov', 'Frelichov', 'Dobré Pole'). Available for baptism and marriage records.",
        type="string"
    ),
    # For baptism records
    AttributeInfo(
        name="given_name",
        description="The given (first) name of the person. Only for baptism records.",
        type="string"
    ),
    AttributeInfo(
        name="surname",
        description="The family name (surname). Only for baptism records.",
        type="string"
    ),
    # For marriage records
    AttributeInfo(
        name="groom_name",
        description="The full name of the groom. Only for marriage records.",
        type="string"
    ),
    AttributeInfo(
        name="bride_name",
        description="The full name of the bride. Only for marriage records.",
        type="string"
    ),
    # For death records
    AttributeInfo(
        name="person_name",
        description="The full name of the deceased person. Only for death records.",
        type="string"
    ),
    AttributeInfo(
        name="age",
        description="Age at death in years. Only for death records.",
        type="integer"
    ),
]

# Document description for the unified database
unified_document_content_description = (
    "Czech genealogy records including baptisms (births), marriages, and deaths from villages. "
    "Contains information about people, their names, birth dates, marriage dates, death dates, locations, and family relationships."
)

# Create self-querying retriever for the unified database
print("Creating self-query retriever...")
retriever_unified = SelfQueryRetriever.from_llm(
    llm,
    db_unified,
    unified_document_content_description,
    unified_metadata_field_info,
    verbose=True,
    search_kwargs={"k": 20}  # Retrieve more since we're searching across all types
)
print("✓ Retriever ready\n")

# --- Helper to introspect and display parsed filters ---
def _translate_filter(translator, filt):
    """Best-effort translation of a StructuredQuery filter into a vectorstore-native filter.

    Supports common translator APIs across LangChain variants.
    Returns a dict or string representation when possible, else None.
    """
    if translator is None or not filt:
        return None
    # Try common translator methods in order of likelihood
    for method_name in ("visit", "to_chroma", "to_mongo", "to_filter", "translate"):
        try:
            method = getattr(translator, method_name, None)
            if callable(method):
                return method(filt)
        except Exception:
            pass
    # Fallback to repr if object has a helpful string
    try:
        return repr(filt)
    except Exception:
        return None


def show_parsed_filters(retriever: SelfQueryRetriever, question: str) -> None:
    """Print the internal structured query and translated vectorstore filter used."""
    print(f"\n[Filter introspection]")
    try:
        llm_chain = getattr(retriever, "llm_chain", None)
        if llm_chain is None:
            print("- No llm_chain found on retriever; cannot parse structured query.")
            return
        # Most constructors expect the key 'query'
        sq = llm_chain.invoke({"query": question})
        # Normalize to fields if a StructuredQuery-like object
        query_text = None
        filt = None
        if StructuredQuery is not None and isinstance(sq, StructuredQuery):
            query_text, filt = sq.query, sq.filter
        else:
            # Try attribute/dict access defensively
            query_text = getattr(sq, "query", None) or (sq.get("query") if isinstance(sq, dict) else None)
            filt = getattr(sq, "filter", None) or (sq.get("filter") if isinstance(sq, dict) else None)

        print(f"- Parsed query text: {query_text if query_text is not None else '(unknown)'}")
        print(f"- Parsed filter tree: {filt if filt else '(none)'}")

        translator = getattr(retriever, "structured_query_translator", None)
        translated = _translate_filter(translator, filt)
        if translated is not None:
            print(f"- Translated vectorstore filter: {translated}")
        else:
            print("- Could not translate filter to vectorstore-native format.")
    except Exception as e:
        print(f"- Failed to introspect filters: {e}")

# Simple RAG chain with LCEL
def format_docs(docs):
    """Format documents for context."""
    return "\n\n".join(d.page_content for d in docs)

# Template for genealogy Q&A
prompt = ChatPromptTemplate.from_template(
"""
You are a Czech genealogy expert. Answer questions about people based ONLY on the provided records. 
The records include baptisms (births), marriages, and deaths from Czech villages.

Each record contains information about a person or event, with [ID: xxxxxxx] indicating unique identifiers.
Use IDs to connect multiple records about the same person, but DO NOT mention IDs in your answers.

Rules:
- Answer based ONLY on the provided context
- If data is missing, say "Information not available in records"
- If there are multiple people with the same name (different IDs), ask for clarification
- Use only relevant information from the records
- Be accurate when copying names from records

Context:
{context}

Question: {question}

Answer:
""".strip()
)

# Build the final RAG pipeline
llm_answer = ChatOllama(model="mistral")
rag = prompt | llm_answer | StrOutputParser()

# Test questions
question = "Who was born in Frelichov in 1750?"
# question = "Were there any marriages in Nový Přerov after 1800?"
# question = "Who died at age 70 or older?"
# question = "What do you know about the Zboril family?"

print(f"\n{'='*80}")
print(f"Question: {question}")
print(f"{'='*80}\n")

# Single self-query retrieval across all record types
print("Searching unified database (all record types)...")
show_parsed_filters(retriever_unified, question)
context_docs = retriever_unified.invoke(question)

# Count by record type
baptism_count = sum(1 for d in context_docs if d.metadata.get("record_type") == "baptism")
marriage_count = sum(1 for d in context_docs if d.metadata.get("record_type") == "marriage")
death_count = sum(1 for d in context_docs if d.metadata.get("record_type") == "death")

print(f"\nFound {len(context_docs)} total records:")
print(f"  - Baptisms: {baptism_count}")
print(f"  - Marriages: {marriage_count}")
print(f"  - Deaths: {death_count}")

context_text = format_docs(context_docs)

print(f"\n--- Context sent to LLM (Total: {len(context_docs)} documents) ---\n")
print(context_text)

# Generate answer
print(f"\n{'='*80}")
print("Generating answer...")
print(f"{'='*80}\n")

answer = rag.invoke({"context": context_text, "question": question})

print(f"\nQ: {question}")
print(f"A: {answer}")
