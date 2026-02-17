"""
Streamlit UI for the Text2SQL chatbot.
"""

from __future__ import annotations

import streamlit as st

from text2sql_config import (
    DATABASE_SCHEMA,
    DB_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
)
from text2sql_core import (
    execute_sql_query,
    format_results,
    generate_natural_answer,
    generate_sql_query,
    get_db_stats,
    get_llm_client,
)

QUICK_QUESTIONS = [
    "How many people were born in Frelichov in 18th century?",
    "What did father of Jan Novak do for a living?",
    "How many deaths were caused by psotnik each ten years?",
    "Who were the parents of Marie Valentin?",
    "What do you know about family of Antonin Hubeny born 1741?",
    "Did any woman marry more than 3 times?",
]


def _init_session_state() -> None:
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


@st.cache_resource
def _cached_client():
    provider = LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return get_llm_client(provider="groq", api_key=GROQ_API_KEY, model=GROQ_MODEL)
    return get_llm_client(provider="gemini", api_key=GEMINI_API_KEY, model=GEMINI_MODEL)


def _current_llm_name() -> str:
    provider = LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


@st.cache_data(show_spinner=False)
def _cached_db_stats():
    return get_db_stats(DB_PATH)


def _render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sql_query" in message:
                with st.expander("🔍 View SQL Query"):
                    st.code(message["sql_query"], language="sql")
            if "raw_results" in message:
                with st.expander("📊 View Raw Results"):
                    st.text(message["raw_results"])


def _render_quick_asks() -> str | None:
    quick_question = None
    st.markdown("#### Quick asks")
    quick_cols = st.columns(3)
    for idx, example in enumerate(QUICK_QUESTIONS):
        if quick_cols[idx % 3].button(example, use_container_width=True):
            quick_question = example
    return quick_question


def _handle_new_question(question: str) -> None:
    st.session_state.current_question = question
    st.session_state.current_query = None
    st.session_state.query_error = None

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Generating SQL query..."):
            client = _cached_client()
            st.session_state.current_query = generate_sql_query(
                question, DATABASE_SCHEMA, client
            )

    st.rerun()


def _process_current_query() -> None:
    if st.session_state.current_query is None:
        return

    question = st.session_state.current_question
    sql_query = st.session_state.current_query

    with st.chat_message("assistant"):
        if st.session_state.query_error is None and "retry" not in st.session_state:
            with st.spinner("Executing query..."):
                results, column_names, error = execute_sql_query(DB_PATH, sql_query)
                st.session_state.query_error = error if error else "success"
        else:
            results, column_names, error = execute_sql_query(DB_PATH, sql_query)
            st.session_state.query_error = error if error else "success"

        if error:
            st.error(f"SQL Error: {error}")
            st.info("Edit the query below and click 'Retry' to execute it again.")

            with st.expander("🔍 View/Edit SQL Query", expanded=True):
                edited_query = st.text_area(
                    "SQL Query:",
                    value=sql_query,
                    height=400,
                    key="edit_sql_current",
                )

                if st.button("🔄 Retry Query", key="retry_button"):
                    st.session_state.current_query = edited_query
                    st.session_state.query_error = None
                    st.session_state["retry"] = True
                    st.rerun()
        else:
            with st.expander("🔍 View SQL Query", expanded=False):
                st.code(sql_query, language="sql")

            raw_results = format_results(results, column_names)

            with st.expander("📊 View Raw Results", expanded=False):
                st.text(raw_results)

            if st.session_state.generate_answers:
                with st.spinner("Generating answer..."):
                    client = _cached_client()
                    answer = generate_natural_answer(question, raw_results, client)
                st.markdown(answer)
            else:
                answer = (
                    "_Answer generation disabled. Enable in sidebar to get natural language "
                    "responses._"
                )
                st.markdown(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sql_query": sql_query,
                    "raw_results": raw_results,
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None
            st.session_state.query_error = None
            if "retry" in st.session_state:
                del st.session_state["retry"]


def _render_sidebar() -> None:
    db_stats = _cached_db_stats()
    with st.sidebar:
        st.header("ℹ️ About")

        st.session_state.generate_answers = st.checkbox(
            "Generate natural language answers",
            value=st.session_state.generate_answers,
            help="Disable to only see SQL results without LLM-generated answers (faster)",
        )

        st.markdown("---")
        st.markdown(
            f"""
    This chatbot uses:
    - **Approach**: Text2SQL
    - **Database**: SQLite
        - **LLM**: {_current_llm_name()}
    - **Total Records**: {db_stats['total']}
      - Births: {db_stats['narozeni']}
      - Marriage: {db_stats['svatby']}
      - Death: {db_stats['umrti']}
    """
        )

        if st.button("New chat"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.markdown("### Example Questions:")
        st.markdown(
            """
    - How many people were born in Frelichov in 18th century?
    - Find all marriages in 1800
    - What do you know about Jan Novak?
    - Show me deaths caused by cholera
    - Who were the parents of Marie Valentin?
    - Can you tell me who were the parents of Frantisek Zboril and the basic information about them (birth year, job,...) as well as parents of his parents?
    - Did any woman marry more then 2 times? Who married the most times, how many? Give me their names (maiden surname if possible and all the surnames she married)
    """
        )


def main() -> None:
    st.set_page_config(
        page_title="Genealogy Chatbot (Text2SQL)", page_icon="🔍", layout="wide"
    )

    st.title("🔍 Frelichov Genealogy Chatbot")
    st.caption(
        "Ask natural language questions about history of Frelichov, Dobré Pole or Nový Přerov villages or about your ancestors."
    )

    _init_session_state()
    _render_chat_history()

    quick_question = _render_quick_asks()

    user_question = st.chat_input(
        "Ask any question about your ancestors or history of the villages..."
    )
    question = user_question or quick_question

    if question:
        _handle_new_question(question)

    _process_current_query()
    _render_sidebar()
