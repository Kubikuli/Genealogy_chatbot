"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           ui/flow.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Flow happy path and error handlers for user interaction in Streamlit UI.
"""


from __future__ import annotations
import streamlit as st

from config.runtime import DB_PATH
from config.db_schema import DATABASE_SCHEMA
from core.generation import generate_natural_answer_stream
from core.public_api import run_routed_pipeline
from core.types import ChatHistory
from .clients import cached_router_answer_client, cached_sql_client


MAX_CHAT_HISTORY_PAIRS = 5      # Number of question-answer pairs used as chat history LLM context


def get_user_friendly_error_message(error: str, context: str = "processing") -> str:
    """Converts raw error messages to user-friendly messages."""
    if not error:
        return "Nastala neočekávaná chyba. Prosím, zkuste to znovu později."
    
    error_lower = error.lower()
    
    # API/LLM errors
    if (
        "api" in error_lower
        or "openai" in error_lower
        or "groq" in error_lower
        or "google" in error_lower
        or "gemini" in error_lower
    ):
        return "Chyba při komunikaci s poskytovatelem AI služeb. Zkuste to prosím později."
    if "timeout" in error_lower or "timed out" in error_lower:
        return "Požadavek vypršel. Zkuste to prosím znovu." 
    if "rate limit" in error_lower or "quota" in error_lower:
        return "Služba je momentálně vytížena. Zkuste to prosím za chvíli." 
    if "authentication" in error_lower or "unauthorized" in error_lower or "api key" in error_lower:
        return "Chyba autentizace vůči AI službě. Zkontrolujte nastavení API klíče."

    # SQL / database errors
    if "sql" in error_lower or "database" in error_lower or "sqlite" in error_lower:
        return "Chyba při provádění databázového dotazu. Zkuste dotaz upravit nebo to zopakovat." 
    if "syntax" in error_lower:
        return "Chyba ve vygenerovaném SQL dotazu. Zkuste dotaz přeformulovat." 
    if "no such column" in error_lower or "no such table" in error_lower:
        return "Dotaz odkazuje na neexistující data. Zkontrolujte, že se ptáte na data, kteá jsou dostupná v databázi." 

    # Fallback
    return f"Nastala chyba při {context}. Zkuste to prosím znovu později."


def _build_recent_chat_history(max_pairs: int = MAX_CHAT_HISTORY_PAIRS) -> ChatHistory:
    """Extract the latest messages from conversation."""
    pairs: ChatHistory = []
    pending_question: str | None = None

    for message in st.session_state.get("messages", []):
        role = str(message.get("role", "")).strip().lower()
        content = str(message.get("content", "")).strip()
        if not content:
            continue

        if role == "user":
            pending_question = content
            continue

        if role == "assistant" and pending_question:
            pairs.append({"question": pending_question, "answer": content})
            pending_question = None

    if len(pairs) <= max_pairs:
        return pairs
    return pairs[-max_pairs:]


def handle_new_question(question: str) -> None:
    """Handles a new user question: updates session state and UI."""
    st.session_state.current_question = question
    st.session_state.current_query = "pending"

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Směrování dotazu na vhodného agenta..."):
            pass

    st.rerun()


def process_current_query() -> None:
    """
    Processes the current user question through the routed pipeline,
    updates the UI with progress and results.
    """
    if st.session_state.current_query is None:
        return

    question = st.session_state.current_question
    developer_mode = st.session_state.get("developer_mode", False)
    chat_history = _build_recent_chat_history()

    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        status_placeholder.info("Zpracování dotazu...")

        def _set_progress(step: str) -> None:
            step_labels = {
                "routing": "Směrování dotazu na vhodného agenta...",
                "sql_gen": "Generování SQL dotazu...",
                "sql_exec": "Spouštění SQL dotazu...",
                "specialized_sql_gen": "Generování SQL dotazu pomocí specializované šablony...",
                "specialized_repair": "Oprava SQL dotazu...",
                "repaired_exec": "Spouštění opraveného SQL dotazu...",
                "surname_fix": "Normalizace tvarů příjmení v SQL dotazu...",
                "surname_exec": "Spouštění SQL dotazu po úpravě příjmení...",
                "fallback": "Specializovaný agent selhal, přepínám na výchozí SQL agenta...",
                "fallback_alt_agent": "Zkouším použít jiného agenta...",
            }
            status_placeholder.info(step_labels.get(step, step))

        sql_client = cached_sql_client()
        router_answer_client = cached_router_answer_client()
        
        try:
            # Run the main pipeline for question and get results
            execution_outcome = run_routed_pipeline(
                question=question,
                schema=DATABASE_SCHEMA,
                db_path=DB_PATH,
                router_client=router_answer_client,
                sql_client=sql_client,
                progress_callback=_set_progress,
                chat_history=chat_history,
            )

            sql_query = execution_outcome["sql_query"]
            raw_results = execution_outcome["raw_results"]
            error = execution_outcome["error"]
            no_results = execution_outcome["no_results"]
            reprompt_used = execution_outcome["reprompt_used"]
            surname_fix_used = execution_outcome["surname_fix_used"]
            agent_used = execution_outcome["agent_used"]
            fallback_used = execution_outcome["fallback_used"]
            route_confidence_score = execution_outcome["route_confidence_score"]
            route_reasoning = execution_outcome["route_reasoning"]

            status_placeholder.success("SQL část zpracování dokončena")

        # Catch any unexpected errors that didn't get handled in the pipeline
        except Exception as e:
            friendly_error = get_user_friendly_error_message(str(e), "zpracování dotazu")
            status_placeholder.error("Chyba během zpracování")
            st.error(friendly_error)
            # Log the error in session state
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": friendly_error,
                    "agent_used": "error",
                    "route_confidence_score": 0.0,
                    "route_reasoning": "",
                    "fallback_used": False,
                    "reprompt_used": False,
                    "surname_fix_used": False,
                    "pipeline_error": str(e),
                }
            )
            st.session_state.current_query = None
            st.session_state.current_question = None
            return

        # Display detailed information for dev mode
        if developer_mode:
            if fallback_used:
                st.info("Specializovaný agent nebylo možné použít, systém přešel na výchozí SQL agenta.")

            st.caption(f"Použitý agent: `{agent_used}`")
            st.caption(f"Jistota routeru: `{route_confidence_score:.2f}`")
            st.caption(f"Oprava dotazu: `{'true' if reprompt_used else 'false'}`")
            st.caption(f"Oprava tvarů příjmení: `{'true' if surname_fix_used else 'false'}`")
            if route_reasoning:
                with st.expander("🧭 Zdůvodnění volby agenta", expanded=False):
                    st.markdown(route_reasoning)

        if agent_used == "out_of_scope_agent":
            st.markdown(raw_results)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": raw_results,
                    "agent_used": agent_used,
                    "route_confidence_score": route_confidence_score,
                    "route_reasoning": route_reasoning,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "surname_fix_used": surname_fix_used,
                    "pipeline_error": error,
                }
            )
            st.session_state.current_query = None
            st.session_state.current_question = None
            return

        if error:
            friendly_error = (
                "Nastala chyba při zpracování vašeho dotazu. "
                "Zkuste prosím dotaz přeformulovat."
            )
            if developer_mode:
                with st.expander("🔍 Zobrazit SQL dotaz", expanded=True):
                    st.code(sql_query, language="sql")
            st.error(friendly_error)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": friendly_error,
                    "sql_query": sql_query,
                    "agent_used": agent_used,
                    "route_confidence_score": route_confidence_score,
                    "route_reasoning": route_reasoning,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "surname_fix_used": surname_fix_used,
                    "pipeline_error": error,
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None

        elif no_results:
            no_results_message = (
                "Nepodařilo se mi najít žádné výsledky podle vámi specifikovaných údajů. "
                "Zkuste prosím překontrolovat zadané informace."
            )
            if developer_mode:
                with st.expander("🔍 Zobrazit SQL dotaz", expanded=False):
                    st.code(sql_query, language="sql")
            st.markdown(no_results_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": no_results_message,
                    "sql_query": sql_query,
                    "raw_results": raw_results,
                    "agent_used": agent_used,
                    "route_confidence_score": route_confidence_score,
                    "route_reasoning": route_reasoning,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "surname_fix_used": surname_fix_used,
                    "pipeline_error": "",
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None

        # Happy path, we have results, generate natural language answer and display results
        else:
            if developer_mode:
                with st.expander("🔍 Zobrazit SQL dotaz", expanded=False):
                    st.code(sql_query, language="sql")

                with st.expander("📊 Zobrazit výsledky SQL dotazu", expanded=False):
                    st.text(raw_results)

            if st.session_state.generate_answers:
                status_placeholder.info("Generování odpovědi v přirozeném jazyce...")
                try:
                    answer_stream = generate_natural_answer_stream(
                        question=question,
                        sql_results=raw_results,
                        client=router_answer_client,
                        chat_history=chat_history,
                    )
                    answer = st.write_stream(answer_stream)
                    if not isinstance(answer, str):
                        answer = str(answer)
                    status_placeholder.success("Odpověď v přirozeném jazyce byla vygenerována")
                except Exception as gen_e:
                    friendly = get_user_friendly_error_message(str(gen_e), "generování odpovědi")
                    status_placeholder.error("Chyba při generování odpovědi")
                    st.error(friendly)
                    answer = friendly
            else:
                answer = (
                    "_Generování odpovědi v přirozeném jazyku je vypnuto. Můžete jej zapnout v nastavení v levém menu._"
                )
                status_placeholder.success("Zobrazení SQL výsledků dokončeno")
                st.markdown(answer)

            # Store the answer in session state
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sql_query": sql_query,
                    "raw_results": raw_results,
                    "agent_used": agent_used,
                    "route_confidence_score": route_confidence_score,
                    "route_reasoning": route_reasoning,
                    "fallback_used": fallback_used,
                    "reprompt_used": reprompt_used,
                    "surname_fix_used": surname_fix_used,
                    "pipeline_error": error,
                }
            )

            st.session_state.current_query = None
            st.session_state.current_question = None
