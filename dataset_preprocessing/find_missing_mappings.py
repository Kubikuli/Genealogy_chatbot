"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           dataset_preprocessing/find_missing_mappings.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Identifies values that dont match to any standardized form yet
                and exports them to a CSV file for manual review.

Usage:          The target Excel file needs to be in the datasets/ directory
                and script executed from the root directory
"""


import pandas as pd
from rapidfuzz import process, distance

DATA_FILE = "datasets/missing_mappings.xlsx"        # Source file name
MAX_EDIT_DISTANCE = 2
OUTPUT_FILE = "std_form_mappings/unmatched_values.csv"

# Contains name of sheet of source Excel file, name of CSV file with existing mappings
# and list of raw column names to check.
TARGETS = [
    {
        "sheet": "Names",
        "mapping": "std_form_mappings/name_mappings_final.csv",
        "raw_columns": [f"{i}raw" for i in range(1, 15)],
    },
    {
        "sheet": "Surnames",
        "mapping": "std_form_mappings/surname_mappings_final.csv",
        "raw_columns": [f"{i}raw" for i in range(1, 10)],
    },
    {
        "sheet": "Professions",
        "mapping": "std_form_mappings/profession_mappings_final.csv",
        "raw_columns": [f"{i}raw" for i in range(1, 3)],
    },
    {
        "sheet": "Places",
        "mapping": "std_form_mappings/place_mappings_final.csv",
        "raw_columns": [f"{i}raw" for i in range(1, 6)],
    },
    {
        "sheet": "COD",
        "mapping": "std_form_mappings/cod_mappings_final.csv",
        "raw_columns": ["1raw"],
    },
]

def load_mapping(mapping_csv: str) -> dict[str, str]:
    """Loads existing mappings from a CSV file into a dictionary."""
    map_df = pd.read_csv(mapping_csv, sep=';')
    return dict(zip(map_df['Raw_Value'].astype(str), map_df['Standard_Value']))


def normalize_value(value: object) -> str | None:
    """Strips strings and converts empty or NaN values to None."""
    if pd.isna(value):
        return None

    text = str(value).strip()
    return text or None


def resolve_standard_value(
    raw_value: str,
    mapping_dict: dict[str, str],
    known_raw_values: list[str],
) -> str | None:
    """
    Resolves a raw value to its standardized form using exact match or
    fuzzy matching if there is no exact match.
    """
    if raw_value in mapping_dict:
        return mapping_dict[raw_value]

    result = process.extractOne(
        raw_value,
        known_raw_values,
        scorer=distance.Levenshtein.distance,
    )

    if result and result[1] <= MAX_EDIT_DISTANCE:
        return mapping_dict[result[0]]

    return None


def find_unmatched(
    df: pd.DataFrame,
    raw_columns: list[str],
    mapping_dict: dict[str, str],
) -> set[str]:
    """
    Finds values in the specified columns that do not have
    a standardized mapping and returns them as a set.
    """
    known_raw_values = list(mapping_dict.keys())
    unmatched: set[str] = set()

    def check_value(value: object) -> None:
        raw_value = normalize_value(value)
        if raw_value is None:
            return

        if resolve_standard_value(raw_value, mapping_dict, known_raw_values) is None:
            unmatched.add(raw_value)

    for col in raw_columns:
        df[col].apply(check_value)

    return unmatched


def collect_unmatched_for_target(target: dict[str, object]) -> set[str]:
    """Collects unmatched values for a specific target sheet and mapping."""
    mapping_dict = load_mapping(target["mapping"])
    df = pd.read_excel(DATA_FILE, sheet_name=target["sheet"])
    return find_unmatched(df, target["raw_columns"], mapping_dict)


def export_unmatched(rows: list[dict[str, str]]) -> None:
    """Exports unmatched values to a CSV file for manual review."""
    if rows:
        pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\nUnmatched values exported to {OUTPUT_FILE}")
    else:
        print("\nNo unmatched values to export.")


def main():
    export_rows = []
    for target in TARGETS:
        unmatched = collect_unmatched_for_target(target)

        for value in sorted(unmatched):
            export_rows.append({"sheet": target["sheet"], "value": value})

        print(f"\n==== {target['sheet']} ====")
        if unmatched:
            print(f"Unmatched values: {len(unmatched)}")
        else:
            print("All values can be standardized!")

    export_unmatched(export_rows)

if __name__ == "__main__":
    main()
