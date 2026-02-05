"""
Text-to-SQL approach for genealogy chatbot.
Converts natural language questions to SQL queries and executes them against the genealogy database.
"""

import sqlite3
import streamlit as st
from google import genai

# Google Gemini API Key - Replace with your actual API key
GEMINI_API_KEY = "YOUR_API_KEY_HERE"

# Database path
DB_PATH = "./databases/genealogy.db"

# Quick-start examples for one-click prompts
QUICK_QUESTIONS = [
    "How many people were born in Frelichov in 18th century?",
    "What did father of Jan Novak do for a living?",
    "How many deaths were caused by cholera each ten years?",
    "Who were the parents of Marie Valentin?",
    "What do you know about family of Antonin Hubeny born 1741?",
    "Did any woman marry more than 3 times?"
]

# Page config
st.set_page_config(page_title="Genealogy Chatbot (Text2SQL)", page_icon="🔍", layout="wide")

# Title
st.title("🔍 Frelichov Genealogy Chatbot")
st.caption("Ask natural language questions about history of Frelichov, Dobré Pole or Nový Přerov villages or about your ancestors.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "generate_answers" not in st.session_state:
    st.session_state.generate_answers = True
if "current_query" not in st.session_state:
    st.session_state.current_query = None
if "current_question" not in st.session_state:
    st.session_state.current_question = None
if "query_error" not in st.session_state:
    st.session_state.query_error = None


@st.cache_data(show_spinner=False)
def get_db_stats():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM baptism")
    baptism_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM marriage")
    marriage_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM death")
    death_count = cursor.fetchone()[0]
    conn.close()
    total = baptism_count + marriage_count + death_count
    return {
        "total": total,
        "baptism": baptism_count,
        "marriage": marriage_count,
        "death": death_count,
    }

# Database schema for the LLM
DATABASE_SCHEMA = """
CREATE TABLE baptism (
    person_id TEXT PRIMARY KEY, -- Unique identifier for the person
    given_name TEXT, -- Person's first name (in all UPPERCASE format)
    surname TEXT, -- Person's last name (in all UPPERCASE format)
    birth_day INTEGER, -- Day of birth
    birth_month INTEGER, -- Month of birth
    birth_year INTEGER, -- Year of birth
    birth_place TEXT, -- Place of birth (e.g., "Frelichov", "Nový Přerov", "Dobré Pole")
    father_id TEXT, -- Unique identifier for father
    father_given_name TEXT, -- Father's first name (in all UPPERCASE format)
    father_surname TEXT, -- Father's last name (in all UPPERCASE format)
    father_profession TEXT, -- Father's profession
    mother_id TEXT, -- Unique identifier for mother
    mother_given_name TEXT, -- Mother's first name (in all UPPERCASE format)
    mother_surname TEXT, -- Mother's married surname (in all UPPERCASE format)
    mother_maiden_name TEXT -- Mother's maiden name (in all UPPERCASE format)
)

CREATE TABLE marriage (
    id INTEGER PRIMARY KEY AUTOINCREMENT, -- Unique id for each marriage
    groom_id TEXT, -- Unique identifier for groom
    groom_given_name TEXT, -- Groom's first name (in all UPPERCASE format)
    groom_surname TEXT, -- Groom's last name (in all UPPERCASE format)
    groom_father_name TEXT, -- Groom's father's name (in all UPPERCASE format)
    groom_mother_name TEXT, -- Groom's mother's name (in all UPPERCASE format)
    bride_id TEXT, -- Unique identifier for bride
    bride_given_name TEXT, -- Bride's first name (in all UPPERCASE format)
    bride_surname TEXT, -- Bride's surname (in all UPPERCASE format)
    marriage_day INTEGER, -- Day of marriage
    marriage_month INTEGER, -- Month of marriage
    marriage_year INTEGER, -- Year of marriage
    marriage_place TEXT -- Place of marriage (e.g., "Frelichov", "Nový Přerov", "Dobré Pole")
)

CREATE TABLE death (
    id INTEGER PRIMARY KEY AUTOINCREMENT, -- Unique id for each death record
    given_name TEXT, -- First name (in all UPPERCASE format)
    surname TEXT, -- Last name (in all UPPERCASE format)
    death_day INTEGER, -- Day of death
    death_month INTEGER, -- Month of death
    death_year INTEGER, -- Year of death
    age_years INTEGER, -- The age at which the person died (in years)
    cause_of_death TEXT -- Cause of death (UPPERCASE)
)
"""

@st.cache_resource
def get_gemini_client():
    """Get the Gemini API client."""
    return genai.Client(api_key=GEMINI_API_KEY)

def generate_sql_query(question: str) -> str:
    """Generate SQL query from natural language question."""
    client = get_gemini_client()

    prompt = f"""
### Instructions:
Your task is to convert a question into a SQL query, given a SQLite database schema.
Adhere to these rules:
- **Deliberately go through the question and database schema word by word** to appropriately answer the question
- **Use Table Aliases** to prevent ambiguity. For example, `SELECT table1.col1, table2.col1 FROM table1 JOIN table2 ON table1.id = table2.id`.
- Use LIKE with % for partial name matches (e.g., WHERE given_name LIKE '%Jan%')
- Return only the SQL query, no explanations or markdown
- When using aggregate functions (AVG, COUNT, etc.), filter out NULL values to get meaningful results
- Never use JOIN on person's name

### Input:
Generate a SQL query that answers the question `{question}`.
This query will run on a database whose schema is represented in this string: 
{DATABASE_SCHEMA}

-- baptism.person_id can be joined with baptism.father_id or baptism.mother_id or marriage.groom_id or marriage.bride_id

### Response:
Based on your instructions, here is the SQL query I have generated to answer the question `{question}`:
```sql
"""
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    sql_query = response.text
    
    # Clean up the response - remove markdown code blocks and special tokens
    sql_query = sql_query.strip()
    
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
    
    formatted_text = ""

    for row in results:
        formatted_text += "\n"
        for col_name, value in zip(column_names, row):
            if value is not None:
                formatted_text += f"{col_name}: {value}\n"
    
    return formatted_text.strip()

def generate_natural_answer(question: str, sql_results: str) -> str:
    """Generate natural language answer from SQL results."""
    client = get_gemini_client()
    
    prompt = f"""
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
{sql_results}

Answer:
"""
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    answer = response.text
    
    return answer


# #########################################################
# CHAT INTERFACE
# #########################################################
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

# Quick ask buttons for fast onboarding
quick_question = None
st.markdown("#### Quick asks")
quick_cols = st.columns(3)
for idx, example in enumerate(QUICK_QUESTIONS):
    if quick_cols[idx % 3].button(example, use_container_width=True):
        quick_question = example

# Chat input
user_question = st.chat_input("Ask any question about your ancestors or history of the villages...")
question = user_question or quick_question

if question:
    # Store the question and initialize query state
    st.session_state.current_question = question
    st.session_state.current_query = None
    st.session_state.query_error = None
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(question)
    
    # Step 1: Generate SQL query
    with st.chat_message("assistant"):
        with st.spinner("Generating SQL query..."):
            st.session_state.current_query = generate_sql_query(question)
    
    st.rerun()

# Process current query if one exists
if st.session_state.current_query is not None:
    question = st.session_state.current_question
    sql_query = st.session_state.current_query
    
    with st.chat_message("assistant"):
        # Step 2: Execute SQL query (if not already executed)
        if st.session_state.query_error is None and "retry" not in st.session_state:
            with st.spinner("Executing query..."):
                results, column_names, error = execute_sql_query(sql_query)
                st.session_state.query_error = error if error else "success"
        else:
            # Re-execute for retry
            results, column_names, error = execute_sql_query(sql_query)
            st.session_state.query_error = error if error else "success"
        
        # Display SQL query with edit capability if it failed
        if error:
            st.error(f"SQL Error: {error}")
            st.info("Edit the query below and click 'Retry' to execute it again.")
            
            with st.expander("🔍 View/Edit SQL Query", expanded=True):
                edited_query = st.text_area(
                    "SQL Query:",
                    value=sql_query,
                    height=400,
                    key="edit_sql_current"
                )
                
                if st.button("🔄 Retry Query", key="retry_button"):
                    # Update the query and retry
                    st.session_state.current_query = edited_query
                    st.session_state.query_error = None
                    st.session_state["retry"] = True
                    st.rerun()
        else:
            # Success! Display and process
            with st.expander("🔍 View SQL Query", expanded=False):
                st.code(sql_query, language="sql")
            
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
            
            # Clear current query state
            st.session_state.current_query = None
            st.session_state.current_question = None
            st.session_state.query_error = None
            if "retry" in st.session_state:
                del st.session_state["retry"]

# Sidebar with info
db_stats = get_db_stats()
with st.sidebar:
    st.header("ℹ️ About")
    
    # Toggle for answer generation
    st.session_state.generate_answers = st.checkbox(
        "Generate natural language answers",
        value=st.session_state.generate_answers,
        help="Disable to only see SQL results without LLM-generated answers (faster)"
    )
    
    st.markdown("---")
    st.markdown(f"""
    This chatbot uses:
    - **Approach**: Text2SQL
    - **Database**: SQLite
    - **LLM**: Google Gemini 2.5 Flash
    - **Total Records**: {db_stats['total']}
      - Baptism: {db_stats['baptism']}
      - Marriage: {db_stats['marriage']}
      - Death: {db_stats['death']}
    """)
    
    if st.button("New chat"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### Example Questions:")
    st.markdown("""
    - How many people were born in Frelichov in 18th century?
    - Find all marriages in 1800
    - What do you know about Jan Novak?
    - Show me deaths caused by cholera
    - Who were the parents of Marie Valentin?
    - Can you tell me who were the parents of Frantisek Zboril and the basic information about them (birth year, job,...) as well as parents of his parents?
    - Did any woman marry more then 2 times? Who married the most times, how many? Give me their names (maiden surname if possible and all the surnames she married)
    """)
