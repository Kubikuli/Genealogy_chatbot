# The excel file needs to be in the root directory
# and script executed from the same directory

import pandas as pd

FILE_NAME = "matrikyFrelichov.xlsm"
EXCEL_ROW_OFFSET = 2
TOP_N_YEARS = 10


def _print_column_report(rows: pd.DataFrame, label: str) -> None:
    if rows.empty:
        print(f"No {label} values")
        return
    print(f"== Rows with {label} values (Total: {len(rows)}) ==")
    print(rows.index + EXCEL_ROW_OFFSET)


def _to_numeric(df: pd.DataFrame, source_col: str, target_col: str) -> None:
    df[target_col] = pd.to_numeric(df[source_col], errors="coerce")


def _check_range_or_missing(
    df: pd.DataFrame,
    source_col: str,
    target_col: str,
    upper_bound: int,
    label: str,
) -> None:
    _to_numeric(df, source_col, target_col)
    invalid_rows = df[(df[target_col] > upper_bound) | df[target_col].isna()]
    _print_column_report(invalid_rows, f"INVALID {label}")


def _check_missing_numeric(
    df: pd.DataFrame,
    source_col: str,
    target_col: str,
    label: str,
) -> None:
    _to_numeric(df, source_col, target_col)
    missing_rows = df[df[target_col].isna()]
    _print_column_report(missing_rows, f"MISSING or invalid {label}")


def _check_duplicate_ids(df: pd.DataFrame, col: str, label: str) -> None:
    dup_rows = df[df.duplicated(subset=[col], keep=False)]
    _print_column_report(dup_rows, f"DUPLICATE {label}")


def _check_missing_ids(df: pd.DataFrame, col: str, label: str) -> None:
    invalid_rows = df[df[col].isna()]
    _print_column_report(invalid_rows, f"INVALID {label}")


def _print_year_extremes(df: pd.DataFrame, col: str, label: str) -> None:
    highest = df[col].nlargest(TOP_N_YEARS)
    lowest = df[col].nsmallest(TOP_N_YEARS)
    print(f"Highest {TOP_N_YEARS} {label} values:")
    print(highest)
    print(f"Lowest {TOP_N_YEARS} {label} values:")
    print(lowest)


def _check_non_numeric_text(df: pd.DataFrame, col: str, label: str) -> None:
    mask = pd.to_numeric(df[col], errors="coerce").isna()
    text_rows = df[mask & df[col].notna()]
    _print_column_report(text_rows, f"NON-NUMERIC {label}")


def _normalize_id_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


# Invalid ID doesnt start with a letter
def _invalid_person_id_mask(series: pd.Series) -> pd.Series:
    cleaned = _normalize_id_series(series)
    return (
        ~cleaned.str.contains(r"^[a-zA-Z]", na=False)
        | cleaned.str.startswith("=")
        | (cleaned == "nan")
    )


def check_baptism_data(file_name: str) -> None:
    print("===== BAPTISM DATA =====")
    df_bap = pd.read_excel(file_name, sheet_name="N")

    _check_range_or_missing(df_bap, "DAY", "DEN", 31, "day")
    _check_range_or_missing(df_bap, "MNT", "MNT", 12, "month")
    _check_missing_numeric(df_bap, "YR", "YR", "YR")
    _print_year_extremes(df_bap, "YR", "YR")
    _check_duplicate_ids(df_bap, "IDX", "person idx")
    _check_missing_ids(df_bap, "IDX", "person idx")


def check_wedding_data(file_name: str) -> None:
    print("===== WEDDING DATA =====")
    df_wed = pd.read_excel(file_name, sheet_name="O")

    _check_duplicate_ids(df_wed, "ID", "record ID")
    _check_missing_ids(df_wed, "ID", "record ID")
    _check_range_or_missing(df_wed, "DEN", "DEN", 31, "day")
    _check_range_or_missing(df_wed, "MESIC", "MESIC", 12, "month")
    _check_missing_numeric(df_wed, "ROK", "ROK", "ROK")
    _print_year_extremes(df_wed, "ROK", "ROK")

    groom_invalid = df_wed[_invalid_person_id_mask(df_wed["ZN IDX"])]
    bride_invalid = df_wed[_invalid_person_id_mask(df_wed["N IDX"])]

    _print_column_report(groom_invalid, "INVALID groom IDX")
    _print_column_report(bride_invalid, "INVALID bride IDX")
    _check_non_numeric_text(df_wed, "ZN DUM", "ZN DUM")
    _check_non_numeric_text(df_wed, "ZN VEK", "ZN VEK")
    _check_non_numeric_text(df_wed, "N DUM", "N DUM")
    _check_non_numeric_text(df_wed, "N VEK", "N VEK")


def check_deaths_data(file_name: str) -> None:
    print("===== DEATHS DATA =====")
    df_deaths = pd.read_excel(file_name, sheet_name="Z")

    _check_range_or_missing(df_deaths, "DAY", "DAY", 31, "day")
    _check_range_or_missing(df_deaths, "MNT", "MNT", 12, "month")
    _check_missing_numeric(df_deaths, "YR", "YR", "YR")
    _print_year_extremes(df_deaths, "YR", "YR")
    _check_missing_numeric(df_deaths, "B YR", "B YR", "B YR")

    year_logic_errors = df_deaths[
        (df_deaths["B YR"] > df_deaths["YR"])
        | ((df_deaths["YR"] - df_deaths["B YR"]) > 105)
    ]
    _print_column_report(year_logic_errors, "YEAR LOGIC ERRORS")

    _check_non_numeric_text(df_deaths, "DUM", "DUM")
    _check_non_numeric_text(df_deaths, "VEK R", "VEK R")
    _check_non_numeric_text(df_deaths, "VEK M", "VEK M")
    _check_non_numeric_text(df_deaths, "VEK D", "VEK D")


def main() -> None:
    check_baptism_data(FILE_NAME)
    check_wedding_data(FILE_NAME)
    check_deaths_data(FILE_NAME)


if __name__ == "__main__":
    main()
