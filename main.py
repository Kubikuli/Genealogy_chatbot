# No need to create again, just load the existing database
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
 

# Use the same embedding model as was used to build the DB
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # Worked really well for English
# embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") # Tried for Czech, need to download
# sentence-transformers/all-mpnet-base-v2 --- English update but slower... ?

db = Chroma(persist_directory="./chroma_db", embedding_function=embedding)
    
# ########
# Query the vector database with a question
##########

# Load the retriever
retriever = db.as_retriever(search_kwargs={"k": 10})

# Connect the LLM (chat model)
llm = ChatOllama(model="mistral")

# Simple RAG chain with LCEL
def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

# Todo: maybe change the context? Or make it shorter? Not sure if it helps much or even make the answers worse
prompt = ChatPromptTemplate.from_template(
"""
You are a chatbot that helps interpret genealogy data. Use following context to answer the question. The context provides all necessary data. Do not mention you are using the context.
Examples: 1. Context: "This entry is about VAVRINEC HUBENY ... Father: SIMON, Mother: ZUZANA". 
        Question: Who was the father of Vavrinec Hubeny?
        Answer: Father of Vavrinec Hubeny WAS Simon Hubeny.
        2. Context: "This entry is about VAVRINEC HUBENY. First name: VAVRINEC, Surname: HUBENY; was born 1687. Father: SIMON, Mother: ZUZANA."
        Question: What do you know about Vavrinec Hubeny?
        Answer:  Vavrinec Hubeny was born in 1687 to father Simon and mother Zuzana.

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
question = "Who were the parents of Simon Hubeny?"

# Retrieve and format the exact context that will be sent to the LLM
context_docs = retriever.invoke(question)
context_text = format_docs(context_docs)

print("\n--- Kontext odeslaný do LLM ---\n")
print(context_text)

# Run the RAG pipeline with the same context
answer = rag.invoke({"context": context_text, "question": question})

print("\nQ:", question)
print("A:", answer)
