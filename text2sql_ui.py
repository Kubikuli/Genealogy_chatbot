"""
Streamlit UI for the Text2SQL chatbot.
"""

from __future__ import annotations

import streamlit as st

from text2sql_config import (
    DATABASE_SCHEMA,
    DB_PATH,
    GEMINI_MODEL,
    GEMINI_API_KEY,
    GROQ_MODEL,
    LOCAL_API_KEY,
    LOCAL_BASE_URL,
    LOCAL_MODEL,
    GROQ_API_KEY,
    SQL_LLM_PROVIDER,
    ROUTER_ANSWER_LLM_PROVIDER,
)
from text2sql_core import (
    generate_natural_answer_stream,
    get_db_stats,
    get_llm_client,
    run_routed_pipeline,
)

SIDEBAR_QUICK_QUESTIONS = [
    "Kolik lidí se narodilo ve Frelichově v 18. století?",
    "Jakého povolání byl otec Marie Běhounové narozené 1798?",
    "Jaká byla nejčastější příčina úmrtí v jednotlivých stoletích?",
    "Měla Markéta Andersicová narozená roku 1846 nějaké sourozence? Jak se jmenovali a kdy se narodili?",
    "Kdo byli rodiče Jana Havlíčka narozeného roku 1860?",
    "Co víš o rodině Antonína Hubeného narozeného v roce 1741?",
    "Jak se jmenují prarodiče z matčiny strany Františka Zbořila narozeného ve 20. století?",
    "Co víš o potomcích Markéty Šalamounové narozeného v roce 1741?",
    "V které obci a z jakého roku se vyskytuje první záznam o rodině Procházků?",
]

MAIN_PAGE_QUICK_QUESTIONS = [
    "Kolik dětí se narodilo ve Frelichově mezi lety 1850 a 1900?",
    "Co víš o rodičích osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Najdi všechny sourozence osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>.",
    "Jaké máš všechny informace o osobě jménem <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Jaké informace máš o potomcích osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Vysleduj celou mužskou linii předků osoby jménem <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>.",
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
    if "main_chat_input" not in st.session_state:
        st.session_state.main_chat_input = ""


def _create_client_for_provider(provider: str, model: str, base_url: str | None = None):
    normalized_provider = provider.strip().lower()
    if normalized_provider == "groq":
        return get_llm_client(provider="groq", api_key=GROQ_API_KEY, model=model)
    if normalized_provider == "local":
        return get_llm_client(provider="local", api_key=LOCAL_API_KEY, model=model, base_url=base_url or LOCAL_BASE_URL)
    return get_llm_client(provider="gemini", api_key=GEMINI_API_KEY, model=model)


@st.cache_resource
def _cached_sql_client():
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return _create_client_for_provider(provider="groq", model=GROQ_MODEL)
    if provider == "local":
        return _create_client_for_provider(provider="local", model=LOCAL_MODEL, base_url=LOCAL_BASE_URL)
    return _create_client_for_provider(provider="gemini", model=GEMINI_MODEL)


@st.cache_resource
def _cached_router_answer_client():
    provider = ROUTER_ANSWER_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return _create_client_for_provider(provider="groq", model=GROQ_MODEL)
    if provider == "local":
        return _create_client_for_provider(
            provider="local",
            model=LOCAL_MODEL,
            base_url=LOCAL_BASE_URL,
        )
    return _create_client_for_provider(provider="gemini", model=GEMINI_MODEL)


def _current_sql_llm_name() -> str:
    provider = SQL_LLM_PROVIDER.strip().lower()
    if provider == "groq":
        return f"Groq ({GROQ_MODEL})"
    if provider == "local":
        return f"Lokální OpenAI-compatible ({LOCAL_MODEL})"
    return f"Google Gemini ({GEMINI_MODEL})"


def _current_router_answer_llm_name() -> str:
    provider = ROUTER_ANSWER_LLM_PROVIDER.strip().lower()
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
            agent_used = message.get("agent_used")
            if agent_used:
                st.caption(f"Použitý agent: `{agent_used}`")
            if message.get("fallback_used"):
                st.info("Specializovaný agent nebylo možné použít, systém přešel na výchozí SQL agenta.")
            if message.get("reprompt_used"):
                st.info("Původní SQL dotaz byl jednou automaticky upraven a spuštěn znovu.")
            if message.get("pipeline_error"):
                st.error(f"SQL Error: {message['pipeline_error']}")
            if "sql_query" in message:
                with st.expander("🔍 Zobrazit SQL dotaz"):
                    st.code(message["sql_query"], language="sql")
            if "raw_results" in message:
                with st.expander("📊 Zobrazit výsledky SQL dotazy"):
                    st.text(message["raw_results"])


def _render_quick_asks(questions: list[str]) -> str | None:
    quick_question = None
    st.markdown("#### Doporučená struktura dotazů")
    st.caption("Pro maximální přesnost odpovědí pokládejte dotazy v doporučeném formátu:")
    quick_cols = st.columns(3)
    for idx, example in enumerate(questions):
        if quick_cols[idx % 3].button(example, use_container_width=True):
            quick_question = example
    return quick_question


@st.dialog("ℹ️ Detailnější popis systému")
def _show_about_dialog(db_stats: dict[str, int]) -> None:
    st.markdown(
        f"""
- Tento chabot využívá velké jazykové modely (LLM) a principu RAG.
- Využitá data jsou získaná ze starých matričních knih a uložena v SQL databázi.

- **LLM pro SQL generování**: XiYanSQL-32B ({_current_sql_llm_name()})
- **LLM pro routing + odpovědi**: {_current_router_answer_llm_name()}
- **Databáze**: SQLite
- **Celkový počet záznamů**: {db_stats['total']}
  - Narození: {db_stats['narozeni']}
  - Svatby: {db_stats['svatby']}
  - Úmrtí: {db_stats['umrti']}

### Data dostupná v databázi:
- **NAROZENÍ**: jméno, příjmení, datum narození, místo narození, otec (jméno, povolání), matka (jméno, příjmení), kmotři (jména)
- **SVATBY**: ženich(jméno, povolání, obec původu, věk), nevěsta(jméno, obec původu), datum svatby, místo svatby, svědci (jména)
- **ÚMRTÍ**: jméno, příjmení, datum úmrtí, místo úmrtí, věk, příčina úmrtí

### Zaměřený na:
- Souhrnné historické statistiky obcí
- Vyhledávání konkrétních záznamů osob podle známých informací
- Vyhledávání informací o rodičích dané osoby
- Vyhledávání informací o potomcích dané osoby
- Vyhledávání sourozenců dané osoby
- Vysledování mužské linie předků dané osoby

""")


def _handle_new_question(question: str) -> None:
    st.session_state.current_question = question
    st.session_state.current_query = "pending"

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Směrování dotazu na vhodného agenta..."):
            pass

    st.rerun()


def _process_current_query() -> None:
    if st.session_state.current_query is None:
        return

    question = st.session_state.current_question

    with st.chat_message("assistant"):
        with st.status("Zpracování dotazu...", expanded=True) as status:
            def _set_progress(step: str) -> None:
                step_labels = {
                    "Routing question to the best agent": "Směrování dotazu na vhodného agenta...",
                    "Generating SQL query": "Generování SQL dotazu...",
                    "Executing SQL query": "Spouštění SQL dotazu...",
                    "Generating SQL from specialized template": "Generování SQL dotazu pomocí specializované šablony...",
                    "Repairing SQL query after error/empty results": "Oprava SQL dotazu (chyba/prázdný výsledek)...",
                    "Executing repaired SQL query": "Spouštění opraveného SQL dotazu...",
                    "Trying surname normalization fix": "Normalizace tvarů příjmení v SQL dotazu...",
                    "Executing surname-normalized SQL query": "Spouštění SQL dotazu po úpravě příjmení...",
                    "Specialized agent failed, falling back to default SQL agent": "Specializovaný agent selhal, přepínám na výchozí SQL agenta...",
                }
                status.update(label=step_labels.get(step, step), state="running")

            sql_client = _cached_sql_client()
            router_answer_client = _cached_router_answer_client()
            execution_outcome = run_routed_pipeline(
                question=question,
                schema=DATABASE_SCHEMA,
                db_path=DB_PATH,
                router_client=router_answer_client,
                sql_client=sql_client,
                progress_callback=_set_progress,
            )

            sql_query = execution_outcome["sql_query"]
            raw_results = execution_outcome["raw_results"]
            error = execution_outcome["error"]
            reprompt_used = execution_outcome["reprompt_used"]
            agent_used = execution_outcome["agent_used"]
            fallback_used = execution_outcome["fallback_used"]

            status.update(label="SQL část zpracování dokončena", state="complete")

        if fallback_used:
            st.info("Specializovaný agent nebylo možné použít, systém přešel na výchozí SQL agenta.")

        st.caption(f"Použitý agent: `{agent_used}`")

        if reprompt_used:
            st.info("Původní SQL dotaz byl jednou automaticky upraven a spuštěn znovu.")

        if agent_used == "out_of_scope_agent":
            st.markdown(raw_results)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": raw_results,
                    "agent_used": agent_used,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "pipeline_error": error,
                }
            )
            st.session_state.current_query = None
            st.session_state.current_question = None
            return

        if error:
            st.error(f"SQL Error: {error}")
            with st.expander("🔍 Zobrazit SQL dotaz", expanded=True):
                st.code(sql_query, language="sql")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"SQL dotaz se nepodařilo úspěšně vykonat: {error}",
                    "sql_query": sql_query,
                    "agent_used": agent_used,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "pipeline_error": error,
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None
        else:
            with st.expander("🔍 Zobrazit SQL dotaz", expanded=False):
                st.code(sql_query, language="sql")

            with st.expander("📊 Zobrazit výsledky SQL dotazu", expanded=False):
                st.text(raw_results)

            if st.session_state.generate_answers:
                status.update(label="Generování odpovědi v přirozeném jazyce...", state="running")
                answer_stream = generate_natural_answer_stream(
                    question=question,
                    sql_results=raw_results,
                    client=router_answer_client,
                )
                answer = st.write_stream(answer_stream)
                if not isinstance(answer, str):
                    answer = str(answer)
                status.update(label="Odpověď v přirozeném jazyce byla vygenerována", state="complete")
            else:
                answer = (
                    "_Generování odpovědi v přirozeném jazyku je vypnuto. Můžete jej zapnout v nastavení v levém menu._"
                )
                status.update(label="Zobrazení SQL výsledků dokončeno", state="complete")
                st.markdown(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sql_query": sql_query,
                    "raw_results": raw_results,
                    "agent_used": agent_used,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "pipeline_error": error,
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None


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
- Tento chatbot umožňuje klást otázky v přirozeném jazyce ohledně historie obcí a jejich obyvatel a získávat odpovědi založené na datech z matričních knih.

### Co umí
- Vyhledávat osoby, příbuzenské vazby a události (narození, svatby, úmrtí)
- Souhrnné statistiky historie obcí
- Dohledávat konkrétní záznamy osob podle známých informací
- Kontrolovat získané záznamy před zodpovězením otázky
"""
        )

        st.markdown("### Aktuálně dostupná data")
        st.markdown(
            f"""
- pro obce Frelichov (Jevišovka), Dobré Pole a Nový Přerov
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
        st.markdown("\n".join(f"- {question}" for question in SIDEBAR_QUICK_QUESTIONS))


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

    quick_question = _render_quick_asks(MAIN_PAGE_QUICK_QUESTIONS)
    if quick_question:
        st.session_state.main_chat_input = quick_question

    user_question = st.chat_input(
        "Zeptejte se na otázku ohledně historie obcí nebo předků...",
        key="main_chat_input",
    )
    question = user_question

    if question:
        _handle_new_question(question)

    _process_current_query()
    _render_sidebar(db_stats)
