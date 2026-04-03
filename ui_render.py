"""Rendering helpers for Streamlit Text2SQL UI sections."""

from __future__ import annotations

import streamlit as st

from ui_clients import current_router_answer_llm_name, current_sql_llm_name

# UI Constants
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
    "Kolik lidí se narodilo ve Frelichově v 18. století?",
    "Co víš o rodičích osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Najdi všechny sourozence osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>.",
    "Jaké máš všechny informace o osobě jménem <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Jaké informace máš o potomcích osoby <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>?",
    "Vysleduj celou mužskou linii předků osoby jménem <JMÉNO> <PŘÍJMENÍ>, narozené <DATUM/ROK/OBEC,...>.",
]


def render_chat_styles() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) {
            flex-direction: row-reverse;
        }

        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {
            text-align: right;
        }

        div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] * {
            text-align: right;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_chat_history(developer_mode: bool = False) -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if developer_mode:
                agent_used = message.get("agent_used")
                if agent_used:
                    st.caption(f"Použitý agent: `{agent_used}`")
                route_confidence_score = message.get("route_confidence_score")
                if route_confidence_score is not None:
                    st.caption(f"Jistota: `{float(route_confidence_score):.2f}`")
                route_reasoning = message.get("route_reasoning")
                if route_reasoning:
                    with st.expander("🧭 Zdůvodnění volby agenta"):
                        st.markdown(route_reasoning)
                if message.get("fallback_used"):
                    st.info("Specializovaný agent nebylo možné použít, systém přešel na výchozí SQL agenta.")
                if message.get("reprompt_used"):
                    st.info("Původní SQL dotaz byl jednou automaticky upraven a spuštěn znovu.")
                if "sql_query" in message:
                    with st.expander("🔍 Zobrazit SQL dotaz"):
                        st.code(message["sql_query"], language="sql")
                if "raw_results" in message:
                    with st.expander("📊 Zobrazit výsledky SQL dotazy"):
                        st.text(message["raw_results"])


def render_quick_asks(questions: list[str]) -> str | None:
    quick_question = None
    st.markdown("#### Doporučená struktura dotazů")
    st.caption("Pro maximální přesnost odpovědí pokládejte dotazy v doporučeném formátu:")
    quick_cols = st.columns(3)
    for idx, example in enumerate(questions):
        if quick_cols[idx % 3].button(example, use_container_width=True):
            quick_question = example
    return quick_question


@st.dialog("Detailnější popis systému")
def show_about_dialog(db_stats: dict[str, int]) -> None:
    st.markdown(
        f"""
- Tento chabot využívá velké jazykové modely (LLM) a principu RAG.
- Využitá data jsou získaná ze starých matričních knih a uložena v SQL databázi.

- **LLM pro SQL generování**: XiYanSQL-32B ({current_sql_llm_name()})
- **LLM pro routing + odpovědi**: {current_router_answer_llm_name()}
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

"""
    )


def render_sidebar(db_stats: dict[str, int]) -> None:
    with st.sidebar:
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
            show_about_dialog(db_stats)

        st.markdown("---")
        st.markdown("### Příklady možných dotazů:")
        st.markdown("\n".join(f"- {question}" for question in SIDEBAR_QUICK_QUESTIONS))

        st.markdown("---")
        st.checkbox(
            "Verze pro vývojáře (zobrazit technické detaily)",
            key="developer_mode",
        )
        developer_mode = st.session_state.developer_mode

        st.session_state.generate_answers = st.checkbox(
            "Generovat odpovědi v přirozeném jazyce",
            value=True if not developer_mode else st.session_state.generate_answers,
            disabled=not developer_mode,
        )

        if not developer_mode:
            st.session_state.generate_answers = True
