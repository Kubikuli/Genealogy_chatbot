"""Shared constants for routing and specialized SQL agents."""

from __future__ import annotations

from typing import Dict


SPECIALIZED_SQL_TEMPLATES: Dict[str, str] = {
    "person_lookup_agent": """
        SELECT narozeni.*, umrti.*, svatby.* FROM narozeni 
        LEFT JOIN umrti ON umrti.IDX_osoby = narozeni.IDX_osoby 
        LEFT JOIN svatby ON svatby.zenich_IDX = narozeni.IDX_osoby OR svatby.nevesta_IDX = narozeni.IDX_osoby 
        WHERE __FILTERS__;
    """,

    "siblings_lookup_agent": """
        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE (otec_IDX IN (SELECT otec_IDX FROM TargetParents WHERE otec_IDX IS NOT NULL)) 
           OR (matka_IDX IN (SELECT matka_IDX FROM TargetParents WHERE matka_IDX IS NOT NULL));
    """,

    "parents_lookup_agent": """
        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE IDX_osoby IN (SELECT otec_IDX FROM TargetParents) 
           OR IDX_osoby IN (SELECT matka_IDX FROM TargetParents);

        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM svatby 
        WHERE zenich_IDX IN (SELECT otec_IDX FROM TargetParents) 
          AND nevesta_IDX IN (SELECT matka_IDX FROM TargetParents);
    """,

    "children_lookup_agent": """
        WITH TargetParent AS (
            SELECT IDX_osoby 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM narozeni 
        WHERE otec_IDX IN (SELECT IDX_osoby FROM TargetParent) 
           OR matka_IDX IN (SELECT IDX_osoby FROM TargetParent);
    """,

    "paternal_line_lookup_agent": """
        SELECT otec_IDX, otec_jmeno, prijmeni, otec_povolani, rok FROM narozeni 
        WHERE __FILTERS__;""",
}


OUT_OF_SCOPE_AGENT = "out_of_scope_agent"
OUT_OF_SCOPE_MESSAGE = (
    "Omlouvám se, ale umím odpovídat pouze na otázky tykající se genealogie "
    "a historie obcí na jižní Moravě."
)


SPECIALIZED_AGENT_RESULT_DESCRIPTIONS: Dict[str, str] = {
    "person_lookup_agent": (
        "The output contains records describing the target person and any linked marriage/death details "
        "for the same IDX_osoby."
    ),
    "siblings_lookup_agent": (
        "The output contains records of people sharing at least one parent (otec_IDX or matka_IDX) with the target person."
    ),
    "parents_lookup_agent": (
        "The output contains records of the target person's parents and, when available, their marriage record."
    ),
    "children_lookup_agent": (
        "The output contains records of the target person's children."
    ),
    "paternal_line_lookup_agent": (
        "The output is a male-line ancestry chain: starting person match and then ancestor steps in paternal order."
    ),
}


SPECIALIZED_AGENT_SECTION_LABELS: Dict[str, Dict[int, str]] = {
    "parents_lookup_agent": {
        1: "Parent person records",
        2: "Parent marriage records",
    },
}