"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           config/db_schema.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Contains database schema used when prompting language models. 
                Contains both M-Schema and DDL formats of the same database.
"""


# M-Schema version of the used database. Used for prompting XiYan-SQL model, which was trained on M-Schema format.
DATABASE_SCHEMA = """
【Schema】
# Table: narozeni
[
(IDX_osoby:TEXT, Primary Key, Unique identifier of a person),
(jmeno:TEXT, Person's first name, Examples: [MARIE, ANTONIN, JOSEF]),
(prijmeni:TEXT, Person's last name (same as father), Examples: [SVOBODA, HULEK, NOVOTNY]),
(den:INTEGER, Day of birth),
(mesic:INTEGER, Month of birth),
(rok:INTEGER, Year of birth),
(obec:TEXT, Place of birth, Examples: [FRELICHOV, NOVY PREROV, DOBRE POLE]),
(otec_IDX:TEXT),
(otec_jmeno:TEXT),
(otec_povolani:TEXT),
(matka_IDX:TEXT),
(matka_jmeno:TEXT),
(matka_prijmeni:TEXT),
(kmotr1_jmeno:TEXT),
(kmotr1_prijmeni:TEXT),
(kmotr2_jmeno:TEXT),
(kmotr2_prijmeni:TEXT)
]
# Table: svatby
[
(farnost:TEXT, town where the marriage took place, Examples: [FRELICHOV, NOVY PREROV, DOBRE POLE]),
(den:INTEGER, Day of marriage),
(mesic:INTEGER, Month of marriage),
(rok:INTEGER, Year of marriage),
(zenich_IDX:TEXT),
(zenich_jmeno:TEXT, Examples: [MARTIN, JAN, ANTONIN]),
(zenich_prijmeni:TEXT, Examples: [ADAMEK, AMBROZ, ANDERSIC]),
(zenich_obec:TEXT, Groom's place of origin),
(zenich_povolani:TEXT, Examples: [LANIK, CELEDIN, DOMKAR]),
(zenich_vek:TEXT, Groom's age at marriage, Examples: [37.0, 26.0, 42.0]),
(nevesta_IDX:TEXT, Examples: [N2541_CH1019, N2541_CH1022, N2541_CH1027]),
(nevesta_jmeno:TEXT, Examples: [AGATA, ALZBETA, ANNA]),
(nevesta_prijmeni:TEXT, Examples: [BABIC, SCHNEIDER, PAVLATA]),
(nevesta_obec:TEXT, Bride's place of origin),
(nevesta_vek:TEXT, Bride's age at marriage, Examples: [28.0, 24.0, 22.0]),
(svedek1_jmeno:TEXT),
(svedek1_prijmeni:TEXT),
(svedek2_jmeno:TEXT),
(svedek2_prijmeni:TEXT)
]
# Table: umrti
[
(den:INTEGER, Day of death),
(mesic:INTEGER, Month of death),
(rok_umrti:INTEGER, Year of death),
(rok_narozeni:INTEGER, Year of birth),
(IDX_osoby:TEXT),
(jmeno:TEXT, Examples: [ADAM, AGATA, ALZBETA]),
(prijmeni:TEXT, Examples: [BLASKOVIC, STAVARIC, CZECH]),
(pribuzny_jmeno:TEXT]),
(obec:TEXT, Place of death, Examples: [DOBRE POLE, OLOMOUC, FRELICHOV]),
(vek_roky:INTEGER, Age at death (years)),
(vek_mesice:INTEGER, Age at death (months)),
(vek_dny:INTEGER, Age at death (days)),
(pricina_umrti:TEXT, Cause of death, Examples: [BEZVEDOMI, PSOTNIK, DUSNOST])
]
"""

# Same database schema as above but in DDL format. Can be used for better results when prompting other models than XiYan-SQL.
DATABASE_SCHEMA_DDL = """
CREATE TABLE narozeni (
    IDX_osoby TEXT PRIMARY KEY, -- Unique identifier of person
    jmeno TEXT, -- Person's first name (in all UPPERCASE format without diacritics)
    prijmeni TEXT, -- Person's last name (same as father) (UPPERCASE format, no diacritics, male versions only (meaning without -OVA ending etc.))
    den INTEGER, -- Day of birth
    mesic INTEGER, -- Month of birth
    rok INTEGER, -- Year of birth
    obec TEXT, -- Place of birth (e.g., FRELICHOV, NOVY PREROV, DOBRE POLE)
    otec_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    otec_jmeno TEXT, -- Father's first name (UPPERCASE format, no diacritics)
    otec_povolani TEXT, -- Father's profession
    matka_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    matka_jmeno TEXT, -- Mother's first name (UPPERCASE format, no diacritics)
    matka_prijmeni TEXT, -- Mother's surname (UPPERCASE format, no diacritics)
    kmotr1_jmeno TEXT,
    kmotr1_prijmeni TEXT,
    kmotr2_jmeno TEXT,
    kmotr2_prijmeni TEXT
);

CREATE TABLE svatby (
    ID_svatby TEXT PRIMARY KEY, -- Unique
    farnost TEXT, -- Place of marriage (one of: FRELICHOV, NOVY PREROV, DOBRE POLE)
    den INTEGER, -- Day of marriage
    mesic INTEGER, -- Month of marriage
    rok INTEGER, -- Year of marriage
    zenich_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    zenich_jmeno TEXT,
    zenich_prijmeni TEXT,
    zenich_obec TEXT,
    zenich_povolani TEXT,
    zenich_vek TEXT,
    nevesta_IDX TEXT, -- Unique id, foreign key referencing IDX_osoby
    nevesta_jmeno TEXT,
    nevesta_prijmeni TEXT,
    nevesta_obec TEXT,
    nevesta_vek TEXT,
    svedek1_jmeno TEXT,
    svedek1_prijmeni TEXT,
    svedek2_jmeno TEXT,
    svedek2_prijmeni TEXT
);

CREATE TABLE umrti (
    den INTEGER, -- Day of death
    mesic INTEGER, -- Month of death
    rok_umrti INTEGER, -- Year of death
    rok_narozeni INTEGER, -- Year of birth
    IDX_osoby TEXT, -- Unique id, foreign key referencing IDX_osoby
    jmeno TEXT,
    prijmeni TEXT,
    obec TEXT, -- Place of death (UPPERCASE, no diacritics)
    vek_roky TEXT, -- The age at which the person died (in years)
    vek_mesice TEXT,
    vek_dny TEXT,
    pricina_umrti TEXT -- Cause of death (UPPERCASE, no diacritics) [contains a lot of NULL values]
);
"""
