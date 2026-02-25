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
    LOCAL_API_KEY,
    LOCAL_BASE_URL,
    LOCAL_MODEL,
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
    split_sql_queries,
)

QUICK_QUESTIONS = [
    "Kolik lidí se narodilo ve Frelichově v 18. století?",
    "Jakého povolání byt otec Marie Běhounové narozeného 1798?",
    "Jaká byla nejčastější příčina úmrtí v jednotlivých stoletích?",
    "Měla Markéta Andersicova narozená roku 1846 nějaké sourozence? Jak se jmenovali a kdy se narodili?",
    "Kdo byli rodiče Jana Havlíčka narozeného roku 1813?",
    "Co víš o rodině Antonína Hubeného narozeného v roce 1741?",
    "Jak se jmenují prarodiče z matčiny strany Františka Zbořila narozeného ve 20. století?",
    "Co víš o potomcích Markéty Šalamounové narozeného v roce 1741?",
    "V které obci a z jakého roku se vyskytuje první záznam o rodině Procházků?",
]


def _execute_multi_query(sql_query: str) -> tuple[str, str]:
    split_queries = split_sql_queries(sql_query)
    if not split_queries:
        return "", "No SQL statement found to execute."

    query_outputs = []
    for index, single_query in enumerate(split_queries, start=1):
        results, column_names, single_error = execute_sql_query(DB_PATH, single_query)
        if single_error:
            return "", f"Query {index} failed: {single_error}"

        formatted_result = format_results(results, column_names)
        query_outputs.append(f"Results {index}:\n{formatted_result}")

    return "\n\n".join(query_outputs), ""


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
    if provider == "local":
        return get_llm_client(provider="local", api_key=LOCAL_API_KEY, model=LOCAL_MODEL, base_url=LOCAL_BASE_URL)
    return get_llm_client(provider="gemini", api_key=GEMINI_API_KEY, model=GEMINI_MODEL)


def _current_llm_name() -> str:
    provider = LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


@st.cache_data(show_spinner=False)
def _cached_db_stats():
    return get_db_stats(DB_PATH)


def _render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sql_query" in message:
                with st.expander("🔍 Zobrazit SQL dotaz"):
                    st.code(message["sql_query"], language="sql")
            if "raw_results" in message:
                with st.expander("📊 Zobrazit výsledky SQL dotazy"):
                    st.text(message["raw_results"])


def _render_quick_asks() -> str | None:
    quick_question = None
    st.markdown("#### Rychlé dotazy:")
    quick_cols = st.columns(3)
    for idx, example in enumerate(QUICK_QUESTIONS):
        if quick_cols[idx % 3].button(example, use_container_width=True):
            quick_question = example
    return quick_question


@st.dialog("ℹ️ Detailnější popis systému")
def _show_about_dialog(db_stats: dict[str, int]) -> None:
    st.markdown(
        f"""
- Tento chabot využívá velké jazykové model (LLM) a principu RAG.
- Využitá data jsou získaná ze starých matričních knih a uložena v SQL databázi.

- **Použitý LLM**: {_current_llm_name()}
- **Databáze**: SQLite
- **Celkový počet záznamů**: {db_stats['total']}
  - Narození: {db_stats['narozeni']}
  - Svatby: {db_stats['svatby']}
  - Úmrtí: {db_stats['umrti']}

### Data dostupná v databázi:
- **NAROZENÍ**: jméno, příjmení, datum narození, místo narození, otec (jméno, povolání), matka (jméno, příjmení), kmotři (jména)
- **SVATBY**: ženich(jméno, povolání, obec původu, věk), nevěsta(jméno, obec původu), datum svatby, místo svatby, svědci (jména)
- **ÚMRTÍ**: jméno, příjmení, datum úmrtí, místo úmrtí, věk, příčina úmrtí

""")


def _handle_new_question(question: str) -> None:
    st.session_state.current_question = question
    st.session_state.current_query = None
    st.session_state.query_error = None

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Generování SQL dotazu..."):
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
            with st.spinner("Provádění SQL dotazu..."):
                raw_results, error = _execute_multi_query(sql_query)
                st.session_state.query_error = error if error else "success"
        else:
            raw_results, error = _execute_multi_query(sql_query)
            st.session_state.query_error = error if error else "success"

        if error:
            st.error(f"SQL Error: {error}")
            st.info("Edit the query below and click 'Retry' to execute it again.")

            with st.expander("🔍 Zobrazit/Upravit SQL dotaz", expanded=True):
                edited_query = st.text_area(
                    "SQL dotaz:",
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
            with st.expander("🔍 Zobrazit SQL dotaz", expanded=False):
                st.code(sql_query, language="sql")

            with st.expander("📊 Zobrazit výsledky SQL dotazu", expanded=False):
                st.text(raw_results)

            if st.session_state.generate_answers:
                with st.spinner("Generování odpovědi..."):
                    client = _cached_client()
                    answer = generate_natural_answer(question, raw_results, client)
                st.markdown(answer)
            else:
                answer = (
                    "_Generování odpovědi v přirozeném jazyku je vypnuto. Můžete jej zapnout v nastavení v levém menu._"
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


def _render_sidebar(db_stats: dict[str, int]) -> None:
    with st.sidebar:

        st.session_state.generate_answers = st.checkbox(
            "Generovat odpovědi v přirozeném jazyce",
            value=st.session_state.generate_answers,
            help="Vypněte pro zobrazení pouze výsledků SQL dotazů bez generování odpovědí v přirozeném jazyce (rychlejší)",
        )

        if st.button("Nový chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        st.header("ℹ️ O chatbotu")
        st.markdown(
            """
- Tento chatbot umožňuje klást otázky v přirozeném jazyce ohledně historie obcí a získávat odpovědi založené na datech z matričních knih.

### Co umí
- Vyhledávání osob, příbuzenských vazeb a událostí (narození, svatby, úmrtí)
- Souhrnné statistiky historie obcí
- Dohledávání konkrtních záznamů podle známých informací
"""
        )

        st.markdown("### Aktuálně dostupná data")
        st.markdown(
            f"""
- Celkový počet záznamů: **{db_stats['total']}**
- Narození: **{db_stats['narozeni']}**
- Svatby: **{db_stats['svatby']}**
- Úmrtí: **{db_stats['umrti']}**
"""
        )

        if st.button("ℹ️ Detaily systému", use_container_width=True):
            _show_about_dialog(db_stats)

        st.markdown("---")
        st.markdown("### Příklady možných dotazů:")
        st.markdown("\n".join(f"- {question}" for question in QUICK_QUESTIONS))


def main() -> None:
    st.set_page_config(
        page_title="Genealogy Chatbot (Frelichov)", page_icon="🔍", layout="wide"
    )

    _init_session_state()
    db_stats = _cached_db_stats()

    st.title("🔍 Historický chatbot pro obec Jevišovka")
    st.caption(
        "Zeptejte se na otázky ohledně historie obcí Jevišovka, Dobré Pole a Nový Přerov nebo ohledně předků pocházejích z těchto obcí."
    )

    _render_chat_history()

    quick_question = _render_quick_asks()

    user_question = st.chat_input(
        "Zeptejte se na otázku ohledně historie obcí nebo předků..."
    )
    question = user_question or quick_question

    if question:
        _handle_new_question(question)

    _process_current_query()
    _render_sidebar(db_stats)
