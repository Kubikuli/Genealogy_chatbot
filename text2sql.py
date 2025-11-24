"""
Text-to-SQL approach for genealogy chatbot.
Converts natural language questions to SQL queries and executes them against the genealogy database.
"""

import sqlite3
import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Database path
DB_PATH = "./genealogy.db"

# Page config
st.set_page_config(page_title="Genealogy Chatbot (Text2SQL)", page_icon="🔍", layout="wide")

# Title
st.title("🔍 Genealogy Chatbot - Text2SQL")
st.markdown("Ask questions about genealogy records using natural language!")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "generate_answers" not in st.session_state:
    st.session_state.generate_answers = True

# Database schema for the LLM
DATABASE_SCHEMA = """
Database Schema:

Table: baptism
Columns:
- id (INTEGER): Primary key
- person_id (TEXT): Unique identifier for the person
- given_name (TEXT): First name (in all UPPERCASE format)
- surname (TEXT): Last name (in all UPPERCASE format)
- birth_day (INTEGER): Day of birth
- birth_month (INTEGER): Month of birth
- birth_year (INTEGER): Year of birth
- birth_place (TEXT): Place of birth (e.g., "FRELICHOV", "NOVÝ PŘEROV", "DOBRÉ POLE")
- father_id (TEXT): Unique identifier for father
- father_given_name (TEXT): Father's first name (in all UPPERCASE format)
- father_surname (TEXT): Father's last name (in all UPPERCASE format)
- father_profession (TEXT): Father's profession
- mother_id (TEXT): Unique identifier for mother
- mother_given_name (TEXT): Mother's first name (in all UPPERCASE format)
- mother_surname (TEXT): Mother's married surname (in all UPPERCASE format)
- mother_maiden_name (TEXT): Mother's maiden name (in all UPPERCASE format)

Table: marriage
Columns:
- id (INTEGER): Primary key
- groom_id (TEXT): Unique identifier for groom
- groom_given_name (TEXT): Groom's first name (in all UPPERCASE format)
- groom_surname (TEXT): Groom's last name (in all UPPERCASE format)
- groom_father_name (TEXT): Groom's father's name (in all UPPERCASE format)
- groom_mother_name (TEXT): Groom's mother's name (in all UPPERCASE format)
- bride_id (TEXT): Unique identifier for bride
- bride_given_name (TEXT): Bride's first name (in all UPPERCASE format)
- bride_surname (TEXT): Bride's surname (in all UPPERCASE format)
- marriage_day (INTEGER): Day of marriage
- marriage_month (INTEGER): Month of marriage
- marriage_year (INTEGER): Year of marriage
- marriage_place (TEXT): Place of marriage

Table: death
Columns:
- id (INTEGER): Primary key
- given_name (TEXT): First name (in all UPPERCASE format)
- surname (TEXT): Last name (in all UPPERCASE format)
- death_day (INTEGER): Day of death
- death_month (INTEGER): Month of death
- death_year (INTEGER): Year of death
- age_years (INTEGER): Age at death in years
- cause_of_death (TEXT): Cause of death
"""

@st.cache_resource
def load_sql_llm():
    """Load the LLM for SQL generation."""
    return ChatOllama(model="sqlcoder")

@st.cache_resource
def load_answer_llm():
    """Load the LLM for natural language answer generation."""
    return ChatOllama(model="mistral")

def generate_sql_query(question: str) -> str:
    """Generate SQL query from natural language question."""
    llm = load_sql_llm()
    
    prompt = ChatPromptTemplate.from_template("""
You are a SQL expert for a genealogy database. Convert the natural language question to a valid SQLite SQL query.

{schema}

CRITICAL - When to use JOINs:
- ONLY join tables when you need data from BOTH tables in the result
- DO NOT join just to filter! Each table has its own filters.
- baptism table has birth_place - NO JOIN needed for birth location queries
- marriage table has marriage_place - NO JOIN needed for marriage location queries  
- death table has NO location info - it cannot be filtered by place without joining
- ONLY join death with baptism if you specifically need to link a death to a birth record
- When joining on names (given_name + surname), you WILL get duplicate rows - avoid this unless necessary
- When you MUST join on names, ALWAYS use BOTH given_name AND surname together (e.g., ON t1.given_name = t2.given_name AND t1.surname = t2.surname)
- NEVER join on surname alone or given_name alone - this creates massive cartesian products

Important guidelines:
- Use LIKE with % for partial name matches (e.g., WHERE given_name LIKE '%Jan%')
- Names are in Czech, so be flexible with matches
- Prefer person_id/groom_id/bride_id for precise joins when linking specific people
- Return only the SQL query, no explanations or markdown
- Use LIMIT to prevent too many results (default LIMIT 50)
- When querying categorical fields (cause_of_death, profession, etc.), add "WHERE field IS NOT NULL" to exclude unknown values
- When using aggregate functions (AVG, COUNT, etc.), filter out NULL values to get meaningful results
- If death table needs location filtering, explain that location data is not available for deaths

Examples:
- "Deaths in 1700s" → Query death table only, no join needed
- "Baptisms in Frelichov" → Query baptism table only, filter by birth_place
- "Marriages in 1800" → Query marriage table only, filter by marriage_year
- "Find person X and their death" → JOIN baptism and death on person identifiers

Question: {question}

SQL Query:
""")
    
    chain = prompt | llm | StrOutputParser()
    sql_query = chain.invoke({"schema": DATABASE_SCHEMA, "question": question})
    
    # Clean up the response - remove markdown code blocks and special tokens
    sql_query = sql_query.strip()
    
    # Remove special tokens that some models output
    if sql_query.startswith("<s>"):
        sql_query = sql_query[3:].strip()
    if sql_query.startswith("</s>"):
        sql_query = sql_query[4:].strip()
    if sql_query.endswith("</s>"):
        sql_query = sql_query[:-4].strip()
    
    # Remove markdown code blocks
    if sql_query.startswith("```sql"):
        sql_query = sql_query[6:].strip()
    if sql_query.startswith("```"):
        sql_query = sql_query[3:].strip()
    if sql_query.endswith("```"):
        sql_query = sql_query[:-3].strip()
    
    return sql_query.strip()

def execute_sql_query(query: str):
    """Execute SQL query and return results."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        column_names = [description[0] for description in cursor.description]
        conn.close()
        return results, column_names, None
    except Exception as e:
        return None, None, str(e)

def format_results(results, column_names):
    """Format SQL results into a readable text."""
    if not results:
        return "No records found."
    
    formatted_text = f"Found {len(results)} record(s):\n\n"
    
    for i, row in enumerate(results, 1):
        formatted_text += f"Record {i}:\n"
        for col_name, value in zip(column_names, row):
            if value is not None:
                formatted_text += f"  {col_name}: {value}\n"
        formatted_text += "\n"
    
    return formatted_text

def generate_natural_answer(question: str, sql_results: str) -> str:
    """Generate natural language answer from SQL results."""
    llm = load_answer_llm()
    
    prompt = ChatPromptTemplate.from_template("""
You are a Czech genealogy expert but answer in English. Based on the database query results, provide a natural, conversational answer to the user's question.

Guidelines:
- Answer in natural language, don't mention SQL or technical details
- If no results found, say so politely
- Summarize the information clearly
- For multiple records, organize the information logically
- Use proper Czech names and terms
- Be concise but complete

Question: {question}

Database Results:
{results}

Answer:
""")
    
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": question, "results": sql_results})
    
    return answer

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sql_query" in message:
            with st.expander("🔍 View SQL Query"):
                st.code(message["sql_query"], language="sql")
        if "raw_results" in message:
            with st.expander("📊 View Raw Results"):
                st.text(message["raw_results"])

# Chat input
if question := st.chat_input("Ask any question about your ancestors..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    
    # Generate response
    with st.chat_message("assistant"):
        # Step 1: Generate SQL query
        with st.spinner("Generating SQL query..."):
            sql_query = generate_sql_query(question)
        
        # Display SQL query
        with st.expander("🔍 View SQL Query", expanded=False):
            st.code(sql_query, language="sql")
        
        # Step 2: Execute SQL query
        with st.spinner("Executing query..."):
            results, column_names, error = execute_sql_query(sql_query)
        
        if error:
            st.error(f"SQL Error: {error}")
            answer = f"I encountered an error while querying the database: {error}"
            raw_results = None
        else:
            # Format results
            raw_results = format_results(results, column_names)
            
            # Display raw results
            with st.expander("📊 View Raw Results", expanded=False):
                st.text(raw_results)
            
            # Step 3: Generate natural language answer (if enabled)
            if st.session_state.generate_answers:
                with st.spinner("Generating answer..."):
                    answer = generate_natural_answer(question, raw_results)
                st.markdown(answer)
            else:
                answer = "_Answer generation disabled. Enable in sidebar to get natural language responses._"
                st.markdown(answer)
    
    # Add assistant response to chat history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sql_query": sql_query,
        "raw_results": raw_results
    })

# Sidebar with info
with st.sidebar:
    st.header("ℹ️ About")
    
    # Toggle for answer generation
    st.session_state.generate_answers = st.checkbox(
        "Generate natural language answers",
        value=st.session_state.generate_answers,
        help="Disable to only see SQL results without LLM-generated answers (faster)"
    )
    
    st.markdown("---")
    
    # Get database statistics
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM baptism")
    baptism_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM marriage")
    marriage_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM death")
    death_count = cursor.fetchone()[0]
    
    conn.close()
    
    st.markdown(f"""
    This chatbot uses:
    - **Approach**: Text-to-SQL
    - **Database**: SQLite
    - **SQL Generation**: Sqlcoder
    - **Answer Generation**: Mistral 7B
    - **Total Records**: {baptism_count + marriage_count + death_count}
      - Baptism: {baptism_count}
      - Marriage: {marriage_count}
      - Death: {death_count}
    """)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### Example Questions:")
    st.markdown("""
    - Who was born in Frelichov?
    - Find all marriages in 1800
    - What do you know about Jan Novak?
    - Show me deaths caused by cholera
    - Find all records for people with surname Zboril
    - Who were the parents of Marie Valentin?
    - Show baptism records from 1750 to 1760
    """)
