"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           dataset_preprocessing/standardization.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Creates a new copy of the workbook with standardized collumns
                based on mappings in std_form_mappings/

Usage:          The target mapping files need to be in the std_form_mappings/ directory, source file in datasets/
                and script executed from the root directory
"""


import csv
import shutil
from collections.abc import Sequence

import openpyxl
from openpyxl.worksheet.worksheet import Worksheet
from rapidfuzz import distance, process

SOURCE_FILE = "datasets/cleansed_data.xlsm"
OUTPUT_FILE = "datasets/cleansed_and_standardized_data.xlsm"

MAPPINGS_DIR = "std_form_mappings"
NAME_MAP = f"{MAPPINGS_DIR}/name_mappings_final.csv"
SURNAME_MAP = f"{MAPPINGS_DIR}/surname_mappings_final.csv"
PLACE_MAP = f"{MAPPINGS_DIR}/place_mappings_final.csv"
PROFESSION_MAP = f"{MAPPINGS_DIR}/profession_mappings_final.csv"
COD_MAP = f"{MAPPINGS_DIR}/cod_mappings_final.csv"
MAX_EDIT_DISTANCE = 2


def normalize_text(value: object) -> str | None:
	"""Normalizes text to stripped uppercase form."""
	if value is None:
		return None
	text = str(value).strip()
	if not text:
		return None
	return " ".join(text.upper().split())


def load_mapping(file_path: str) -> dict[str, str]:
	"""Loads a mapping from a CSV file and returns it as a dictionary."""
	mapping: dict[str, str] = {}
	with open(file_path, "r", encoding="utf-8-sig") as handle:
		reader = csv.DictReader(handle, delimiter=";")
		for row in reader:
			raw = normalize_text(row["Raw_Value"])
			std = normalize_text(row["Standard_Value"])
			if raw and std:
				mapping[raw] = std
	return mapping


def build_header_index(sheet) -> dict[str, int]:
	"""Builds a mapping from header names to their column indices for a given sheet."""
	header_row = 1
	header_map: dict[str, int] = {}
	for col_idx in range(1, sheet.max_column + 1):
		value = sheet.cell(row=header_row, column=col_idx).value
		key = normalize_text(value)
		if not key:
			continue
		header_map[key] = col_idx
	return header_map


def resolve_standard_value(
	raw_value: str,
	mapping_dict: dict[str, str],
	known_raw_values: list[str] | None = None,
	max_edit_distance: int | None = None,
) -> str | None:
	"""
	Resolves a raw value to its standardized form using exact match or
	fuzzy matching if there is no exact match.
	"""
	if raw_value in mapping_dict:
		return mapping_dict[raw_value]

	if not known_raw_values or max_edit_distance is None:
		return None

	result = process.extractOne(
		raw_value,
		known_raw_values,
		scorer=distance.Levenshtein.distance,
	)
	if result and result[1] <= max_edit_distance:
		return mapping_dict[result[0]]

	return None


def standardize_sheet(
	sheet: Worksheet,
	col_pairs: Sequence[tuple[str, str]],
	mapping: dict[str, str],
	known_raw_values: list[str] | None = None,
	max_edit_distance: int | None = None,
) -> None:
	"""Standardizes values in specified columns of a sheet based on provided mappings in mapping dictionary."""
	headers = build_header_index(sheet)
	for raw_col, std_col in col_pairs:
		raw_key = normalize_text(raw_col)
		std_key = normalize_text(std_col)
		raw_idx = headers.get(raw_key) if raw_key else None
		std_idx = headers.get(std_key) if std_key else None
		if raw_idx is None or std_idx is None:
			continue
		for row_idx in range(2, sheet.max_row + 1):			# Start from 2 to skip header
			raw_value = sheet.cell(row=row_idx, column=raw_idx).value
			raw_text = normalize_text(raw_value)
			if not raw_text:
				continue
			std_value = resolve_standard_value(
				raw_text,
				mapping,
				known_raw_values,
				max_edit_distance,
			)
			if std_value:
				sheet.cell(row=row_idx, column=std_idx, value=std_value)


def main() -> None:
	name_map = load_mapping(NAME_MAP)
	surname_map = load_mapping(SURNAME_MAP)
	place_map = load_mapping(PLACE_MAP)
	profession_map = load_mapping(PROFESSION_MAP)
	cod_map = load_mapping(COD_MAP)
	name_keys = list(name_map.keys())
	surname_keys = list(surname_map.keys())
	place_keys = list(place_map.keys())
	profession_keys = list(profession_map.keys())
	cod_keys = list(cod_map.keys())

	shutil.copy2(SOURCE_FILE, OUTPUT_FILE)
	workbook = openpyxl.load_workbook(OUTPUT_FILE, keep_vba=True)

	print("Standardizing data... This may take a while.")

	sheet_n = workbook["N"]
	standardize_sheet(
		sheet_n,
		[("Kde", "KDE STD")],
		place_map,
		place_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_n,
		[
			("Jmeno", "JmenoSTD"),
			("OtecJm", "OtecJmSTD"),
			("M JM", "M JM STD"),
			("KM1 JM", "KM1 JM STD"),
			("KM2 JM", "KM2 JM STD"),
		],
		name_map,
		name_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_n,
		[
			("Prijmeni", "PrijmeniSTD"),
			("M PR", "M PR STD"),
			("KM1 PR", "KM1 PR STD"),
			("KM2 PR", "KM2 PR STD"),
		],
		surname_map,
		surname_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_n,
		[("Otec Povolani", "Otec PovolaniSTD")],
		profession_map,
		profession_keys,
		MAX_EDIT_DISTANCE,
	)

	sheet_o = workbook["O"]
	standardize_sheet(
		sheet_o,
		[
			("FARNOST", "FARNOST STD"),
			("ZN OBEC", "ZN OBEC STD"),
			("N OBEC", "N OBEC STD"),
		],
		place_map,
		place_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_o,
		[
			("ZN JM", "ZN JM STD"),
			("ZN FT JM", "ZN FT JM STD"),
			("ZN MT JM", "ZN MT JM STD"),
			("N JM", "N JM STD"),
			("N FT JM", "N FT JM STD"),
			("SV1 JM", "SV1 JM STD"),
			("SV2 JM", "SV2 JM STD"),
		],
		name_map,
		name_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_o,
		[
			("ZN PR", "ZN PR STD"),
			("N PR", "N PR STD"),
			("SV1 PR", "SV1 PR STD"),
			("SV2 PR", "SV2 PR STD"),
		],
		surname_map,
		surname_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_o,
		[("ZN POV", "ZN POV STD")],
		profession_map,
		profession_keys,
		MAX_EDIT_DISTANCE,
	)

	sheet_z = workbook["Z"]
	standardize_sheet(
		sheet_z,
		[("JMENO", "JMENO STD"), ("PRIBUZNY JM", "PRIBUZNY JM STD")],
		name_map,
		name_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_z,
		[("PRIJMENI", "PRIJMENI STD")],
		surname_map,
		surname_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_z,
		[("OBEC (odkud)", "OBEC STD")],
		place_map,
		place_keys,
		MAX_EDIT_DISTANCE,
	)
	standardize_sheet(
		sheet_z,
		[("PRICINA", "PRICINA STD")],
		cod_map,
		cod_keys,
		MAX_EDIT_DISTANCE,
	)

	workbook.save(OUTPUT_FILE)


if __name__ == "__main__":
	main()
