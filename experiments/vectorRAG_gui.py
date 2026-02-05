# TODOLIST:
# TODO: examples in prompt template
# TODO: compare different retriever types (MMR(not good for this use case)/self-querying vs standard,...)
# Maybe put the name into the record only once so its not focused solely on the name.
# TODO: complete data STanDardization (especially names/surnames in deaths sheet)
# TODO: try different quantized LLM

# TODO: test context only


# TODO: self-querying --- list of comparators and few-shot learning examples

# TODO: text2sql approach
# TODO: TAG approach

import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Page config
st.set_page_config(page_title="Genealogy Chatbot", page_icon="🌳", layout="wide")

# Title
st.title("🌳 Genealogy Chatbot")
st.markdown("Ask questions about genealogy in Frelichov and nearby villages!")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# Initialize the RAG components (cached to avoid reloading)
@st.cache_resource
def load_rag_chain():
    # Use the same embedding model as was used to build the DB
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") # Worked really well for English
    # embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") # Tried for Czech, need to download
    # sentence-transformers/all-mpnet-base-v2 --- English update but slower... ?

    # Load all 3 separate databases
    db_baptism = Chroma(persist_directory="./databases/chroma_db_baptism", embedding_function=embedding)
    db_marriage = Chroma(persist_directory="./databases/chroma_db_marriage", embedding_function=embedding)
    db_death = Chroma(persist_directory="./databases/chroma_db_death", embedding_function=embedding)

    # Create retrievers
    retriever_baptism = db_baptism.as_retriever(search_kwargs={"k": 15})
    retriever_marriage = db_marriage.as_retriever(search_kwargs={"k": 8})
    retriever_death = db_death.as_retriever(search_kwargs={"k": 8})

    # Load LLM
    llm = ChatOllama(model="mistral")

    # Create prompt template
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

    # Build RAG chain
    rag_chain = prompt | llm | StrOutputParser()

    return retriever_baptism, retriever_marriage, retriever_death, rag_chain

# Load the components
retriever_baptism, retriever_marriage, retriever_death, rag_chain = load_rag_chain()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "context" in message:
            with st.expander("📚 View Context Used"):
                st.text(message["context"])

# Chat input
if question := st.chat_input("Ask any question about your ancestors or history of the villages..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})

    # Display user message
    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):
        # Retrieve context first
        with st.spinner("Searching genealogy records..."):
            # Search for context in the docs
            context_docs_baptism = retriever_baptism.invoke(question)
            context_docs_marriage = retriever_marriage.invoke(question)
            context_docs_death = retriever_death.invoke(question)

            # Join all the context together
            context_docs = context_docs_baptism + context_docs_marriage + context_docs_death
            context_text = format_docs(context_docs)

        # Display context
        with st.expander("📚 View Context Used By Chatbot", expanded=True):
            # st.caption(f"Found {len(context_docs_baptism)} baptism, {len(context_docs_marriage)} marriage, and {len(context_docs_death)} death records")
            st.text(context_text)

        # Generate answer
        with st.spinner("Generating answer..."):
            answer = rag_chain.invoke({"context": context_text, "question": question})

        # Display answer
        st.markdown(answer)

    # Add assistant response to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "context": context_text
    })

# Sidebar with info
with st.sidebar:
    st.header("ℹ️ About")

    # Calculate total documents across all databases
    total_baptism = len(retriever_baptism.vectorstore.get()["ids"])
    total_marriage = len(retriever_marriage.vectorstore.get()["ids"])
    total_death = len(retriever_death.vectorstore.get()["ids"])
    total_docs = total_baptism + total_marriage + total_death

    st.markdown("""
    This chatbot uses:
    - **Vector Database**: Chroma
    - **Embeddings**: all-MiniLM-L6-v2
    - **LLM**: Mistral (via Ollama)
    - **Documents**: {} entries
      - Baptism: {}
      - Marriage: {}
      - Death: {}
    """.format(total_docs, total_baptism, total_marriage, total_death))
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### Example Questions:")
    st.markdown("""
    - Is there anyone born in Drnholec village? If so, who were his/her parents and tell me everything else you know about him/her??
    - What do you know about Jiri Kramer?
    - Do you know anyone named Simon Hubeny and tell me everything you know about him and his family? I know that his father worked as Sedlak and Simon was born before 1830.
    - Everything you know about Frantisek Zboril.
    - Do you know anyone with family name Valentin?
    - What do you know about Marie Valentin?
    - Is there anyone born in Olomouc?
    - Do you know anyone with second name Dolezal? If so, what can you tell about their family?
    - What do you know about Ondrej Jurdic born 1714?
    - What can you find about Zboril family?
    - Were there any deaths to Sněť?
    """)
