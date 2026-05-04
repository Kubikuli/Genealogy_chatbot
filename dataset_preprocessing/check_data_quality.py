"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           dataset_preprocessing/check_data_quality.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Implementation of data quality checks for genealogical Microsoft Excel dataset.

Usage:          The target Excel file needs to be in the root directory
                and script executed from the same directory
"""


import pandas as pd

FILE_NAME = "matrikyFrelichov.xlsm"     # Name of target Excel file
EXCEL_ROW_OFFSET = 2            # First two rows in Excel file are header
TOP_N_YEARS = 10


def _print_column_report(rows: pd.DataFrame, label: str) -> None:
    """Prints numbers of rows containing invalid or missing values for a specific column."""
    if rows.empty:
        print(f"No {label} values")
        return
    print(f"== Rows with {label} values (Total: {len(rows)}) ==")
    print(rows.index + EXCEL_ROW_OFFSET)


def _to_numeric(df: pd.DataFrame, col: str) -> None:
    """Converts a column to numeric Pandas type."""
    df[col] = pd.to_numeric(df[col], errors="coerce")


def _check_range_or_missing(
    df: pd.DataFrame,
    col: str,
    upper_bound: int,
    label: str,
) -> None:
    """Checks all values in given column are <= upper_bound and not missing. Prints invalid rows."""
    _to_numeric(df, col)
    invalid_rows = df[(df[col] > upper_bound) | df[col].isna()]
    _print_column_report(invalid_rows, f"invalid {label}")


def _check_missing_numeric(
    df: pd.DataFrame,
    col: str,
    label: str,
) -> None:
    """Tries to convert values in a column to numeric and prints rows with missing or invalid values."""
    _to_numeric(df, col)
    missing_rows = df[df[col].isna()]
    _print_column_report(missing_rows, f"missing or invalid {label}")


def _check_duplicate_ids(df: pd.DataFrame, col: str, label: str) -> None:
    """Checks for duplicate values in a column and prints duplicate rows."""
    dup_rows = df[df.duplicated(subset=[col], keep=False)]
    _print_column_report(dup_rows, f"duplicate {label}")


def _check_missing_ids(df: pd.DataFrame, col: str, label: str) -> None:
    """Check for missing values in an ID column and prints rows with missing IDs."""
    invalid_rows = df[df[col].isna()]
    _print_column_report(invalid_rows, f"missing {label}")


def _print_year_extremes(df: pd.DataFrame, col: str, label: str) -> None:
    """Prints the highest and lowest N values in a column."""
    highest = df[col].nlargest(TOP_N_YEARS)
    lowest = df[col].nsmallest(TOP_N_YEARS)
    print(f"Highest {TOP_N_YEARS} {label} values:")
    print(highest)
    print(f"Lowest {TOP_N_YEARS} {label} values:")
    print(lowest)


def _check_non_numeric_text(df: pd.DataFrame, col: str, label: str) -> None:
    """Checks for non-numeric text values in a column and prints rows containing them."""
    mask = pd.to_numeric(df[col], errors="coerce").isna()
    text_rows = df[mask & df[col].notna()]
    _print_column_report(text_rows, f"non-numeric {label}")


def _normalize_id_series(series: pd.Series) -> pd.Series:
    """Converts a series to string type and strips whitespace."""
    return series.astype(str).str.strip()


def _invalid_person_id_mask(series: pd.Series) -> pd.Series:
    """Check for invalid person IDs. Invalid are those IDs that don't start with a letter."""
    cleaned = _normalize_id_series(series)
    return (
        ~cleaned.str.contains(r"^[a-zA-Z]", na=False)
        | cleaned.str.startswith("=")
        | (cleaned == "nan")
    )


def check_baptism_data(file_name: str) -> None:
    """Performs data checks on baptism data sheet and prints results."""
    print("===== BAPTISM DATA =====")
    df_bap = pd.read_excel(file_name, sheet_name="N")

    _check_range_or_missing(df_bap, "den", 31, "DAY")
    _check_range_or_missing(df_bap, "mesic", 12, "MONTH")
    _check_missing_numeric(df_bap, "rok", "YEAR")
    _print_year_extremes(df_bap, "rok", "YEAR")
    _check_duplicate_ids(df_bap, "IDX_osoby", "PERSON IDX")
    _check_missing_ids(df_bap, "IDX_osoby", "PERSON IDX")


def check_wedding_data(file_name: str) -> None:
    """Performs data checks on wedding data sheet and prints results."""
    print("\n===== WEDDING DATA =====")
    df_wed = pd.read_excel(file_name, sheet_name="O")

    _check_duplicate_ids(df_wed, "ID_svatby", "WEDDING ID")
    _check_missing_ids(df_wed, "ID_svatby", "WEDDING ID")
    _check_range_or_missing(df_wed, "den", 31, "DAY")
    _check_range_or_missing(df_wed, "mesic", 12, "MONTH")
    _check_missing_numeric(df_wed, "rok", "YEAR")
    _print_year_extremes(df_wed, "rok", "YEAR")

    groom_invalid = df_wed[_invalid_person_id_mask(df_wed["zenich_IDX"])]
    bride_invalid = df_wed[_invalid_person_id_mask(df_wed["nevesta_IDX"])]

    _print_column_report(groom_invalid, "invalid GROOM IDX")
    _print_column_report(bride_invalid, "invalid BRIDE IDX")
    _check_non_numeric_text(df_wed, "zenich_vek", "GROOM AGE")
    _check_non_numeric_text(df_wed, "nevesta_vek", "BRIDE AGE")


def check_deaths_data(file_name: str) -> None:
    """Performs data checks on deaths data sheet and prints results."""
    print("\n===== DEATHS DATA =====")
    df_deaths = pd.read_excel(file_name, sheet_name="Z")

    _check_range_or_missing(df_deaths, "den", 31, "DAY")
    _check_range_or_missing(df_deaths, "mesic", 12, "MONTH")
    _check_missing_numeric(df_deaths, "rok_umrti", "YEAR OF DEATH")
    _print_year_extremes(df_deaths, "rok_umrti", "YEAR OF DEATH")
    _check_missing_numeric(df_deaths, "rok_narozeni", "BIRTH YEAR")

    year_logic_errors = df_deaths[
        (df_deaths["rok_narozeni"] > df_deaths["rok_umrti"])
        | ((df_deaths["rok_umrti"] - df_deaths["rok_narozeni"]) > 105)
    ]
    _print_column_report(year_logic_errors, "BIRTH/DEATH YEAR LOGIC ERRORS")

    _check_non_numeric_text(df_deaths, "vek_roky", "AGE IN YEARS")
    _check_non_numeric_text(df_deaths, "vek_mesice", "AGE IN MONTHS")
    _check_non_numeric_text(df_deaths, "vek_dny", "AGE IN DAYS")


def main() -> None:
    check_baptism_data(FILE_NAME)
    check_wedding_data(FILE_NAME)
    check_deaths_data(FILE_NAME)


if __name__ == "__main__":
    main()
