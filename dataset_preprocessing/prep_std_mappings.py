"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           dataset_preprocessing/prep_std_mappings.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Creates standardization mappings from records already standardized in Excel dataset.
                Creates pairs of columns - one with raw values and one with corresponding standardized values.

Usage:          The target Excel file needs to be in the datasets/ directory
                and script executed from the root directory
"""


import os
import pandas as pd
from collections import Counter

FILE_NAME = "datasets/prep_std_mappings.xlsx"       # Source file name


# Definition of target source file.
# Each row defines one sheet by name, number of standardized column pairs and output file name.
TARGETS = [
    {"sheet": "Names", "pairs": 13, "output": "std_form_mappings/name_mappings.csv"},
    {"sheet": "Surnames", "pairs": 6, "output": "std_form_mappings/surname_mappings.csv"},
    {"sheet": "Professions", "pairs": 6, "output": "std_form_mappings/profession_mappings.csv"},
    {"sheet": "Places", "pairs": 2, "output": "std_form_mappings/place_mappings.csv"},
    {"sheet": "COD", "pairs": 1, "output": "std_form_mappings/cod_mappings.csv"},
]

def make_cols(pair_count: int) -> tuple[list[str], list[str]]:
    """Generates lists of names of raw and standardized columns."""
    raw_cols = [f"{i}RAW" for i in range(1, pair_count + 1)]
    std_cols = [f"{i}STD" for i in range(1, pair_count + 1)]
    return raw_cols, std_cols


def build_std_mapping(
    data: pd.DataFrame,
    raw_cols: list[str],
    std_cols: list[str],
) -> dict[str, Counter]:
    """Build a mapping from raw values to standardized values with a Counter of their appearances."""
    mapping: dict[str, Counter] = {}

    for raw_col, std_col in zip(raw_cols, std_cols):
        subset = data[[raw_col, std_col]].dropna(how="any")
        subset = subset[(subset[raw_col].astype(str).str.strip() != "") &
                        (subset[std_col].astype(str).str.strip() != "")]

        for raw_val, std_val in subset.itertuples(index=False, name=None):
            raw_key = str(raw_val).strip()
            std_key = str(std_val).strip()

            if raw_key not in mapping:
                mapping[raw_key] = Counter()
            mapping[raw_key][std_key] += 1

    return mapping


def export_mappings(mapping: dict[str, Counter], file_path: str) -> None:
    """Exports all mappings to a CSV file for manual cleanup of conflicts."""
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)

    rows = []
    for raw_val, counts in mapping.items():
        # Check if this raw value has multiple standard forms
        is_conflict = len(counts) > 1
        
        for std_val, count in counts.items():
            rows.append({
                "Raw_Value": raw_val,
                "Standard_Value": std_val,
                "Frequency": count,
                "Conflict": "YES" if is_conflict else "NO"
            })

    # Sort by count for easier manual fixes
    df_export = pd.DataFrame(rows).sort_values(
        by=["Conflict", "Raw_Value", "Frequency"], 
        ascending=[False, True, False]
    )

    df_export.to_csv(file_path, index=False, encoding='utf-8-sig')
    print(f"\nExported {len(df_export)} mapping rows to {file_path}")


def main() -> None:
    try:
        xls = pd.ExcelFile(FILE_NAME)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    for target in TARGETS:
        sheet = target["sheet"]
        output = target["output"]
        raw_cols, std_cols = make_cols(target["pairs"])

        df = pd.read_excel(xls, sheet_name=sheet)

        mapping = build_std_mapping(df, raw_cols, std_cols)
        export_mappings(mapping, output)


if __name__ == "__main__":
    main()
