"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           create_sql_db.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Creates SQL database from Excel file. The target Excel file needs to be in the root directory.

Usage:          python create_sql_db.py
"""


import os
import sqlite3
from typing import Optional

import pandas as pd


EXCEL_PATH = "matrikyFrelichov.xlsm"            # Target Excel file
DB_PATH = "./databases/matriky_frelichov.db"

# Excel config to database mapping
SHEET_CONFIG: dict[str, dict[str, str | None]] = {
    "N": {"pk": "IDX_osoby", "table": "narozeni"},
    "O": {"pk": "ID_svatby", "table": "svatby"},
    "Z": {"pk": None, "table": "umrti"},
}

# Indexes to speed up common Text2SQL queries.
INDEX_CONFIG: dict[str, list[tuple[str, ...]]] = {
    # Simplified index configuration focused on join keys and common filters
    "narozeni": [
        ("IDX_osoby",),
        ("prijmeni",),
        ("jmeno",),
        ("rok",),
        ("mesic",),
        ("obec",),
        ("otec_IDX",),
        ("matka_IDX",),
        ("rok", "mesic", "obec"),
        ("prijmeni", "rok"),
    ],

    "svatby": [
        ("ID_svatby",),
        ("farnost",),
        ("rok",),
        ("mesic",),
        ("zenich_IDX",),
        ("nevesta_IDX",),
        ("rok", "mesic"),
        ("zenich_prijmeni", "zenich_jmeno", "rok"),
        ("nevesta_prijmeni", "nevesta_jmeno", "rok"),
    ],

    "umrti": [
        ("IDX_osoby",),
        ("rok_umrti",),
        ("prijmeni",),
        ("obec",),
        ("pricina_umrti",),
        ("obec", "vek_roky"),
    ],
}


def sqlite_type_for_series(series: pd.Series) -> str:
    """Map pandas dtype to a SQLite column type."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return "INTEGER"
    return "TEXT"


def build_create_table_sql(table_name: str, df: pd.DataFrame, pk: Optional[str]) -> str:
    """Build a CREATE TABLE statement using df columns and optional primary key."""
    columns_sql = []
    for col in df.columns:
        col_type = sqlite_type_for_series(df[col])
        columns_sql.append(f"{col} {col_type}")

    if pk and pk in df.columns:
        columns_sql.append(f"PRIMARY KEY ({pk})")

    columns_sql_joined = ",\n    ".join(columns_sql)
    return f"CREATE TABLE {table_name} (\n    {columns_sql_joined}\n)"


def create_indexes(conn: sqlite3.Connection, table_name: str, df: pd.DataFrame) -> None:
    """Create indexes for a table based on INDEX_CONFIG."""
    for cols in INDEX_CONFIG.get(table_name, []):
        if not all(col in df.columns for col in cols):
            continue
        index_name = f"idx_{table_name}_" + "_".join(cols)
        cols_sql = ", ".join(cols)
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {index_name} ON {table_name} ({cols_sql})"
        )


def main() -> None:
    if not os.path.exists(EXCEL_PATH):
        raise FileNotFoundError(f"Excel file not found: {EXCEL_PATH}")

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    if os.path.exists(DB_PATH):
        print(f"Removing existing database at {DB_PATH}...")
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)

    try:
        for sheet_name, config in SHEET_CONFIG.items():
            print(f"Loading sheet '{sheet_name}'...")

            if sheet_name == "Z":
                df = pd.read_excel(EXCEL_PATH, sheet_name=sheet_name, dtype={'vek_mesice': 'Int64', 'vek_dny': 'Int64'})
            else:
                df = pd.read_excel(EXCEL_PATH, sheet_name=sheet_name)

            df.columns = [str(c).strip() for c in df.columns]

            pk = config.get("pk")

            table_name = config.get("table")
            create_sql = build_create_table_sql(table_name, df, pk)
            conn.execute(create_sql)
            df.to_sql(table_name, conn, if_exists="append", index=False)
            create_indexes(conn, table_name, df)
            print(f"Inserted {len(df)} rows into table '{table_name}'.")

        conn.commit()
        print(f"\nDatabase created successfully at {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
