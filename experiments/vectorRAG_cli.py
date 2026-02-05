# TODOLIST:
# TODO: examples in prompt template
# TODO: compare different retriever types (MMR vs standard,...)
# Maybe put the name into the record only once so its not focused solely on the name.
# TODO: complete data STanDardization (especially names/surnames in deaths sheet)
# TODO: try different quantized LLM

# TODO: test context only


from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
 

# Use the same embedding model as was used to build the DB
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # Worked really well for English
# embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") # Tried for Czech, need to download
# sentence-transformers/all-mpnet-base-v2 --- English update but slower... ?

# Load all 3 separate databases
db_baptism = Chroma(persist_directory="./databases/chroma_db_baptism", embedding_function=embedding)
db_marriage = Chroma(persist_directory="./databases/chroma_db_marriage", embedding_function=embedding)
db_death = Chroma(persist_directory="./databases/chroma_db_death", embedding_function=embedding)
    
# ########
# Query the vector database with a question
##########

# Load retrievers for each database
retriever_baptism = db_baptism.as_retriever(search_kwargs={"k": 15})
retriever_marriage = db_marriage.as_retriever(search_kwargs={"k": 8})
retriever_death = db_death.as_retriever(search_kwargs={"k": 8})

# Connect the LLM (chat model)
llm = ChatOllama(model="mistral")

# Simple RAG chain with LCEL
def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)


# Examples:
# 1. Context: "This entry is about VAVRINEC HUBENY ... Father: SIMON, Mother: ZUZANA". 
#         Question: Who was the father of Vavrinec Hubeny?
#         Answer: Father of Vavrinec Hubeny was Simon Hubeny.
# 2. Context: "This entry is about VAVRINEC HUBENY. First name: VAVRINEC, Surname: HUBENY; was born 1687. Father: SIMON, Mother: ZUZANA."
#         Question: What do you know about Vavrinec Hubeny?
#         Answer:  Vavrinec Hubeny was born in 1687 to father Simon and mother Zuzana.

# Template context
prompt = ChatPromptTemplate.from_template(
"""
You are a Czech genealogy expert. Answer questions about people based ONLY on the provided records. 
Each line contains information on a single person, including birth details and parent names. Do not mention you are using the context.
You can find [ID: xxxxxxx] in the records, indicating unique identifiers for individuals. You can use them to connect multiple records about the same person.
There might be multiple people with the same name but if their [ID] is different, it means they are different individuals.
There are gonna be many records and probably only few of them will be relevant to the question.
Rules:
- Do NOT mention the IDs in your answers, they are only for internal use to connect records.
- If data is missing, say "Information not available in records"
- If there are multiple people with the same name, ask for more information (e.g. birth date, parents' names).
- Use only relevant information from the records.
- Be careful to not make typos when copying names from the records.

Context:
{context}

Question: {question}

Answer:
""".strip()
)

# Build the final RAG pipeline (expects explicit {context, question})
rag = (
        prompt
        | llm
        | StrOutputParser()
)

# Ask a question
# question = "Is there anyone born in Drnholec village? If so, who were his/her parents and tell me everything else you know about him/her?"
# question = "What do you know about Jiri Kramer?"
# question = "Do you know anyone named Simon Hubeny and tell me everything you know about him and his family? I know that his father worked as Sedlak and Simon was born before 1830."
# question = "Everything you know about Frantisek Zboril."
# question = "Do you know anyone with family name Valentin?"
# question = "What do you know about Marie Valentin?"
# question = "Is there anyone born in Olomouc?"
# question = "Do you know anyone with second name Dolezal? If so, what can you tell about their family?"
# question = "What do you know about Ondrej Jurdic born 1714?"
# question = "What can you find about Zboril family?"
# question = "Were there any deaths to Sněť?"
question = "What do you know about Magdalena Dostal born 1926?"

# Retrieve from all 3 databases separately
context_docs_baptism = retriever_baptism.invoke(question)
context_docs_marriage = retriever_marriage.invoke(question)
context_docs_death = retriever_death.invoke(question)

# Combine all retrieved documents
context_docs = context_docs_baptism + context_docs_marriage + context_docs_death
context_text = format_docs(context_docs)

print("\n--- Kontext odeslaný do LLM ---\n")
print(context_text)

# Run the RAG pipeline with the same context
answer = rag.invoke({"context": context_text, "question": question})

print("\nQ:", question)
print("A:", answer)
