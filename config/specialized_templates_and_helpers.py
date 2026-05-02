"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           config/specialized_templates_and_helpers.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           2.5.2026
Description:    Contains SQL query templates used for context-retrieval by specialized agents. 
                Also contains other constants, descriptions and predefined answers used by specialized agents.
"""


from __future__ import annotations
from typing import Dict


# SQL query templates for specialized agents.
# Into these templates SQL query filters are inserted for __FILTERS__ placeholder.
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

        WITH TargetParents AS (
            SELECT otec_IDX, matka_IDX 
            FROM narozeni 
            WHERE __FILTERS__
        ) 
        SELECT * FROM umrti 
        WHERE IDX_osoby IN (SELECT otec_IDX FROM TargetParents) 
           OR IDX_osoby IN (SELECT matka_IDX FROM TargetParents);

        SELECT * FROM narozeni WHERE __FILTERS__;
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
        WITH RECURSIVE rodokmen AS (
            SELECT 
                otec_IDX, 
                otec_jmeno, 
                prijmeni, 
                otec_povolani, 
                rok,
                1 AS generace
            FROM narozeni 
            WHERE __FILTERS__

            UNION ALL

            SELECT 
                n.otec_IDX, 
                n.otec_jmeno, 
                n.prijmeni, 
                n.otec_povolani, 
                n.rok,
                r.generace + 1
            FROM narozeni n
            INNER JOIN rodokmen r ON n.IDX_osoby = r.otec_IDX
        )
        SELECT * FROM rodokmen;
    """,
}

# Predefined answer presented to the user when his question is tagged as out-of-scope by the Router.
OUT_OF_SCOPE_MESSAGE = (
    "Omlouvám se, ale umím odpovídat pouze na otázky tykající se genealogie "
    "a historie obcí na jižní Moravě."
)

# Descriptions presented to the language model generating final answer along with the retrieved context, to help him understand the structure of retrieved data.
SPECIALIZED_AGENT_RESULT_DESCRIPTIONS: Dict[str, str] = {
    "person_lookup_agent": (
        "The output contains records describing the target person and any linked marriage/death details "
        "for the same IDX_osoby."
    ),
    "siblings_lookup_agent": (
        "The output contains records of people sharing at least one parent with the target person. Records include also record of the target person for comparison."
    ),
    "parents_lookup_agent": (
        "The output contains records of the target person's parents, their marriage record, their death records when available, and the target person's own birth record."
    ),
    "children_lookup_agent": (
        "The output contains records of the target person's children."
    ),
    "paternal_line_lookup_agent": (
        "The output is a recursive male-line ancestry chain with one row per ancestor level in paternal order."
    ),
}

# Used for agents that retrieve multiple sections of records.
# The labels are presented to the model generating the final answer to help him understand the structure.
SPECIALIZED_AGENT_SECTION_LABELS: Dict[str, Dict[int, str]] = {
    "parents_lookup_agent": {
        1: "Parent person records",
        2: "Parent marriage records",
        3: "Parent death records",
        4: "Target person records",
    },
}
