"""
Creates SQL database from Excel file
"""

import os
import sqlite3
from typing import Optional

import pandas as pd

EXCEL_PATH = "matrikyFrelichov.xlsm"
DB_PATH = "./databases/matriky_frelichov.db"

SHEET_CONFIG: dict[str, dict[str, str | None]] = {
    "N": {"pk": "IDX_osoby", "table": "narozeni"},
    "O": {"pk": "ID_svatby", "table": "svatby"},
    "Z": {"pk": None, "table": "umrti"},
}

# Indexes to speed up common Text2SQL queries.
INDEX_CONFIG: dict[str, list[tuple[str, ...]]] = {
    "narozeni": [
        ("jmeno",),
        ("prijmeni",),
        ("rok",),
        ("obec",),
        ("otec_IDX",),
        ("matka_IDX",),
        ("jmeno", "prijmeni"),
        ("prijmeni", "rok"),
        ("obec", "rok"),
    ],
    "svatby": [
        ("rok",),
        ("zenich_IDX",),
        ("nevesta_IDX",),
        ("zenich_prijmeni",),
        ("nevesta_prijmeni",),
        ("zenich_prijmeni", "zenich_jmeno"),
        ("nevesta_prijmeni", "nevesta_jmeno"),
    ],
    "umrti": [
        ("rok_umrti",),
        ("prijmeni",),
        ("obec",),
        ("pricina_umrti",),
        ("prijmeni", "jmeno"),
        ("obec", "rok_umrti"),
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
    """Create indexes for a table based on INDEX_CONFIG if the columns exist."""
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
        print(f"\n✓ Database created successfully at {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
