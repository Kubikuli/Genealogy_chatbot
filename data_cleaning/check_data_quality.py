# The excel file needs to be in the root directory
# and script executed from the same directory

import pandas as pd

FILE_NAME = "matrikyFrelichov.xlsm"


def check_baptism_data(file_name: str) -> None:
    print("===== BAPTISM DATA =====")
    df_bap = pd.read_excel(f"{file_name}", sheet_name="N")

    # Check day and month to have valid values
    df_bap['DEN'] = pd.to_numeric(df_bap['DAY'], errors='coerce')
    df_bap['MNT'] = pd.to_numeric(df_bap['MNT'], errors='coerce')

    # Value 0 is used for unknown dates
    bap_invalid_day = df_bap[(df_bap['DEN'] > 31) | df_bap['DEN'].isna()]
    bap_invalid_month = df_bap[(df_bap['MNT'] > 12) | df_bap['MNT'].isna()]

    if not bap_invalid_day.empty:
        print(f"== Rows with INVALID day values (Total: {len(bap_invalid_day)}) ==")
        # +2 to index, to match Excel row numbers
        print(bap_invalid_day.index + 2)
    else:
        print("No invalid day values")

    if not bap_invalid_month.empty:
        print(f"== Rows with INVALID month values (Total: {len(bap_invalid_month)}) ==")
        print(bap_invalid_month.index + 2)
    else:
        print("No invalid month values")

    df_bap['YR'] = pd.to_numeric(df_bap['YR'], errors='coerce')
    bap_missing_yr = df_bap[df_bap['YR'].isna()]

    if not bap_missing_yr.empty:
        print(f"== Rows with MISSING or invalid YR values (Total: {len(bap_missing_yr)}) ==")
        print(bap_missing_yr.index + 2)
    else:
        print("No missing YR values")

    # Show 10 highest and lowest years
    bap_highest_10_yrs = df_bap['YR'].nlargest(10)
    bap_lowest_10_yrs = df_bap['YR'].nsmallest(10)

    print("Highest 10 YR values:")
    print(bap_highest_10_yrs)
    print("Lowest 10 YR values:")
    print(bap_lowest_10_yrs)

    # Check for duplicate person idx
    bap_duplicate_person_id = df_bap[df_bap.duplicated(subset=['IDX'], keep=False)]
    if not bap_duplicate_person_id.empty:
        print(f"== Rows with DUPLICATE person idx (Total: {len(bap_duplicate_person_id)}) ==")
        print(bap_duplicate_person_id.index + 2)
    else:
        print("No duplicate person idx values")

    bap_invalid_id = df_bap[df_bap['IDX'].isna()]

    if not bap_invalid_id.empty:
        print(f"== Rows with INVALID person idx values (Total: {len(bap_invalid_id)}) ==")
        print(bap_invalid_id.index + 2)
    else:
        print("No invalid person idx values")


def check_wedding_data(file_name: str) -> None:
    print("===== WEDDING DATA =====")
    df_wed = pd.read_excel(f"{file_name}", sheet_name="O")

    # Record ID will later serve as primary key in database
    wed_duplicate_record_id = df_wed[df_wed.duplicated(subset=['ID'], keep=False)]
    if not wed_duplicate_record_id.empty:
        print(f"== Rows with DUPLICATE record ID (Total: {len(wed_duplicate_record_id)}) ==")
        print(wed_duplicate_record_id.index + 2)
    else:
        print("No duplicate record ID values")

    wed_invalid_id = df_wed[df_wed['ID'].isna()]

    if not wed_invalid_id.empty:
        print(f"== Rows with INVALID record ID values (Total: {len(wed_invalid_id)}) ==")
        print(wed_invalid_id.index + 2)
    else:
        print("No invalid record ID values")

    df_wed['DEN'] = pd.to_numeric(df_wed['DEN'], errors='coerce')
    df_wed['MESIC'] = pd.to_numeric(df_wed['MESIC'], errors='coerce')

    wed_invalid_day = df_wed[(df_wed['DEN'] > 31) | df_wed['DEN'].isna()]
    wed_invalid_month = df_wed[(df_wed['MESIC'] > 12) | df_wed['MESIC'].isna()]

    if not wed_invalid_day.empty:
        print(f"== Rows with INVALID day values (Total: {len(wed_invalid_day)}) ==")
        print(wed_invalid_day.index + 2)
    else:
        print("No invalid day values")

    if not wed_invalid_month.empty:
        print(f"== Rows with INVALID month values (Total: {len(wed_invalid_month)}) ==")
        print(wed_invalid_month.index + 2)
    else:
        print("No invalid month values")

    df_wed['ROK'] = pd.to_numeric(df_wed['ROK'], errors='coerce')
    wed_missing_yr = df_wed[df_wed['ROK'].isna()]

    if not wed_missing_yr.empty:
        print(f"== Rows with MISSING or invalid ROK values (Total: {len(wed_missing_yr)}) ==")
        print(wed_missing_yr.index + 2)
    else:
        print("No missing ROK values")

    wed_highest_10_yrs = df_wed['ROK'].nlargest(10)
    wed_lowest_10_yrs = df_wed['ROK'].nsmallest(10)

    print("Highest 10 ROK values:")
    print(wed_highest_10_yrs)
    print("Lowest 10 ROK values:")
    print(wed_lowest_10_yrs)

    # ZN DUM should contain only numbers or be empty
    zn_dum_mask = pd.to_numeric(df_wed['ZN DUM'], errors='coerce').isna()
    dum_text_rows = df_wed[zn_dum_mask & df_wed['ZN DUM'].notna()]

    if not dum_text_rows.empty:
        print(f"== Rows with NON-NUMERIC ZN DUM values (Total: {len(dum_text_rows)}) ==")
        print(dum_text_rows.index + 2)
    else:
        print("No non-numeric ZN DUM values")

    # Id rows not starting with a letter => invalid id
    df_wed['ZN IDX'] = df_wed['ZN IDX'].astype(str).str.strip()
    df_wed['N IDX'] = df_wed['N IDX'].astype(str).str.strip()

    groom_invalid_id = df_wed[
        (~df_wed['ZN IDX'].str.contains(r'^[a-zA-Z]', na=False)) | 
        (df_wed['ZN IDX'].str.startswith('=')) |
        (df_wed['ZN IDX'] == 'nan')
    ]

    bride_invalid_id = df_wed[
        (~df_wed['N IDX'].str.contains(r'^[a-zA-Z]', na=False)) | 
        (df_wed['N IDX'].str.startswith('=')) |
        (df_wed['N IDX'] == 'nan')
    ]

    if not groom_invalid_id.empty:
        print(f"== Rows with INVALID groom IDX (Total: {len(groom_invalid_id)}) ==")
        print(groom_invalid_id.index + 2)
    else:
        print("No invalid groom IDX values")

    if not bride_invalid_id.empty:  
        print(f"== Rows with INVALID bride IDX (Total: {len(bride_invalid_id)}) ==")
        print(bride_invalid_id.index + 2)
    else:
        print("No invalid bride IDX values")

    zn_vek_mask = pd.to_numeric(df_wed['ZN VEK'], errors='coerce').isna()
    zn_vek_text_rows = df_wed[zn_vek_mask & df_wed['ZN VEK'].notna()]

    if not zn_vek_text_rows.empty:
        print(f"== Rows with NON-NUMERIC ZN VEK values (Total: {len(zn_vek_text_rows)}) ==")
        print(zn_vek_text_rows.index + 2)
    else:
        print("No non-numeric ZN VEK values")

    n_dum_mask = pd.to_numeric(df_wed['N DUM'], errors='coerce').isna()
    n_dum_text_rows = df_wed[n_dum_mask & df_wed['N DUM'].notna()]

    if not n_dum_text_rows.empty:
        print(f"== Rows with NON-NUMERIC N DUM values (Total: {len(n_dum_text_rows)}) ==")
        print(n_dum_text_rows.index + 2)
    else:
        print("No non-numeric N DUM values")

    n_vek_mask = pd.to_numeric(df_wed['N VEK'], errors='coerce').isna()
    n_vek_text_rows = df_wed[n_vek_mask & df_wed['N VEK'].notna()]

    if not n_vek_text_rows.empty:
        print(f"== Rows with NON-NUMERIC N VEK values (Total: {len(n_vek_text_rows)}) ==")
        print(n_vek_text_rows.index + 2)
    else:
        print("No non-numeric N VEK values")


def check_deaths_data(file_name: str) -> None:
    print("===== DEATHS DATA =====")
    df_deaths = pd.read_excel(f"{file_name}", sheet_name="Z")

    df_deaths['DAY'] = pd.to_numeric(df_deaths['DAY'], errors='coerce')
    df_deaths['MNT'] = pd.to_numeric(df_deaths['MNT'], errors='coerce')

    de_invalid_day = df_deaths[(df_deaths['DAY'] > 31) | df_deaths['DAY'].isna()]
    de_invalid_month = df_deaths[(df_deaths['MNT'] > 12) | df_deaths['MNT'].isna()]

    if not de_invalid_day.empty:
        print(f"== Rows with INVALID day values (Total: {len(de_invalid_day)}) ==")
        print(de_invalid_day.index + 2)
    else:
        print("No invalid day values")

    if not de_invalid_month.empty:
        print(f"== Rows with INVALID month values (Total: {len(de_invalid_month)}) ==")
        print(de_invalid_month.index + 2)
    else:
        print("No invalid month values")

    df_deaths['YR'] = pd.to_numeric(df_deaths['YR'], errors='coerce')
    de_missing_yr = df_deaths[df_deaths['YR'].isna()]

    if not de_missing_yr.empty:
        print(f"== Rows with MISSING or invalid YR values (Total: {len(de_missing_yr)}) ==")
        print(de_missing_yr.index + 2)
    else:
        print("No missing YR values")

    de_highest_10_yrs = df_deaths['YR'].nlargest(10)
    de_lowest_10_yrs = df_deaths['YR'].nsmallest(10)

    print("Highest 10 YR values:")
    print(de_highest_10_yrs)
    print("Lowest 10 YR values:")
    print(de_lowest_10_yrs)

    df_deaths['B YR'] = pd.to_numeric(df_deaths['B YR'], errors='coerce')
    de_missing_b_yr = df_deaths[df_deaths['B YR'].isna()]

    if not de_missing_b_yr.empty:
        print(f"== Rows with MISSING or invalid B YR values (Total: {len(de_missing_b_yr)}) ==")
        print(de_missing_b_yr.index + 2)
    else:
        print("No missing B YR values")

    year_logic_errors = df_deaths[
        (df_deaths['B YR'] > df_deaths['YR']) | 
        ((df_deaths['YR'] - df_deaths['B YR']) > 105)
    ]

    if not year_logic_errors.empty:
        print(f"== Rows with YEAR LOGIC ERRORS (Total: {len(year_logic_errors)}) ==")
        print(year_logic_errors.index + 2)
    else:
        print("No year rows with logical errors")

    dum_mask = pd.to_numeric(df_deaths['DUM'], errors='coerce').isna()
    dum_text_rows = df_deaths[dum_mask & df_deaths['DUM'].notna()]

    if not dum_text_rows.empty:
        print(f"== Rows with NON-NUMERIC DUM values (Total: {len(dum_text_rows)}) ==")
        print(dum_text_rows.index + 2)
    else:
        print("No non-numeric DUM values")

    vek_r_mask = pd.to_numeric(df_deaths['VEK R'], errors='coerce').isna()
    vek_r_text_rows = df_deaths[vek_r_mask & df_deaths['VEK R'].notna()]

    if not vek_r_text_rows.empty:
        print(f"== Rows with NON-NUMERIC VEK R values (Total: {len(vek_r_text_rows)}) ==")
        print(vek_r_text_rows.index + 2)
    else:
        print("No non-numeric VEK R values")

    vek_m_mask = pd.to_numeric(df_deaths['VEK M'], errors='coerce').isna()
    vek_m_text_rows = df_deaths[vek_m_mask & df_deaths['VEK M'].notna()]

    if not vek_m_text_rows.empty:
        print(f"== Rows with NON-NUMERIC VEK M values (Total: {len(vek_m_text_rows)}) ==")
        print(vek_m_text_rows.index + 2)
    else:
        print("No non-numeric VEK M values")

    vek_d_mask = pd.to_numeric(df_deaths['VEK D'], errors='coerce').isna()
    vek_d_text_rows = df_deaths[vek_d_mask & df_deaths['VEK D'].notna()]

    if not vek_d_text_rows.empty:
        print(f"== Rows with NON-NUMERIC VEK D values (Total: {len(vek_d_text_rows)}) ==")
        print(vek_d_text_rows.index + 2)
    else:
        print("No non-numeric VEK D values")


if __name__ == "__main__":
    check_baptism_data(FILE_NAME)
    check_wedding_data(FILE_NAME)
    check_deaths_data(FILE_NAME)
