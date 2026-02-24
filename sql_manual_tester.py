"""
Simple helper script to manually test results of SQL queries
"""

import sqlite3

from text2sql_config import DB_PATH


SQL_QUERY = """
SELECT EXISTS(SELECT 1 FROM narozeni n1 WHERE n1.prijmeni = 'VALENTIN') AS Existence,\n    COUNT(*) AS pocet,\n    MIN(rok) AS prvni_rok\nFROM \n    narozeni\nWHERE \n    prijmeni = 'VALENTIN';
"""


def main() -> None:
    query = SQL_QUERY.strip()
    if not query:
        print("Put your SQL query into SQL_QUERY and run again.")
        return

    with sqlite3.connect(DB_PATH) as connection:
        cursor = connection.cursor()
        cursor.execute(query)

        if cursor.description is None:
            connection.commit()
            print("Query executed.")
            return

        rows = cursor.fetchall()
        for row in rows:
            print(row)

        print(f"Rows returned: {len(rows)}")


if __name__ == "__main__":
    main()
