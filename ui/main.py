"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           ui/main.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           2.5.2026
Description:    Streamlit UI entrypoint for the Text2SQL chatbot.
"""


from __future__ import annotations
import streamlit as st

from .clients import cached_db_stats
from .flow import handle_new_question, process_current_query
from .render import MAIN_PAGE_QUICK_QUESTIONS, render_chat_history, render_chat_styles, render_quick_asks, render_sidebar


def init_session_state() -> None:
    """Initialize session state for the Streamlit UI."""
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
    if "developer_mode" not in st.session_state:
        st.session_state.developer_mode = False


def main() -> None:
    """
    Main entry point for the Streamlit UI. 
    Sets up the page, initializes session state, and renders the main components of the interface.
    """
    st.set_page_config(
        page_title="Genealogy Chatbot (Frelichov)", page_icon="🔍", layout="wide"
    )

    init_session_state()
    db_stats = cached_db_stats()

    st.title("🔍 Historický chatbot pro obec Jevišovka")
    st.caption(
        "Zeptejte se na otázky ohledně historie obcí Jevišovka, Dobré Pole a Nový Přerov nebo ohledně předků pocházejích z těchto obcí."
    )

    render_chat_styles()
    render_sidebar(db_stats)
    render_chat_history(st.session_state.developer_mode)
    process_current_query()

    quick_question = render_quick_asks(MAIN_PAGE_QUICK_QUESTIONS)
    if quick_question:
        st.session_state.main_chat_input = quick_question

    question = st.chat_input(
        "Zeptejte se na otázku ohledně historie obcí nebo předků...",
        key="main_chat_input",
    )

    if question:
        handle_new_question(question)
