"""Load and audit supplied Task 2 practice datasets without modifying originals.

Reuses Task 1's strict text-ID preservation and schema-validation pattern while
resolving the exact unmodified filenames copied from the user's Downloads folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_FIELDS = [
    "case_id",
    "intent",
    "question",
    "reference_answer",
    "expected_action",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_DIR = PROJECT_ROOT / "official_resources"


def _resolve_official_file(*candidates: str) -> Path:
    """Return the first existing candidate inside official_resources/."""
    for name in candidates:
        path = OFFICIAL_DIR / name
        if path.exists():
            return path
    return OFFICIAL_DIR / candidates[0]


PRACTICE_CSV_PATH = _resolve_official_file("practice-data (1).csv", "practice-data.csv")
MOCK_JSON_PATH = _resolve_official_file("mock-input (2).json", "mock-input.json")
DATA_DICT_PATH = _resolve_official_file("data-dictionary (2).csv", "data-dictionary.csv")
VALIDATION_TEMPLATE_PATH = _resolve_official_file(
    "validation-template (1).csv", "validation-template.csv"
)


def load_practice_csv(path: Path = PRACTICE_CSV_PATH) -> pd.DataFrame:
    """Load practice CSV preserving case_id as text and keeping missing values intact."""
    if not path.exists():
        raise FileNotFoundError(f"Supplied practice CSV not found: {path}")
    df = pd.read_csv(
        path,
        dtype={col: str for col in EXPECTED_FIELDS},
        keep_default_na=False,
        na_values=[],
    )
    missing_cols = [c for c in EXPECTED_FIELDS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {path.name}: {missing_cols}")
    return df


def load_mock_json(path: Path = MOCK_JSON_PATH) -> pd.DataFrame:
    """Load mock-input JSON preserving case_id as text and verifying schema."""
    if not path.exists():
        raise FileNotFoundError(f"Supplied mock input JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {path.name}, got {type(raw).__name__}")
    df = pd.DataFrame(raw)
    missing_cols = [c for c in EXPECTED_FIELDS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {path.name}: {missing_cols}")
    for col in EXPECTED_FIELDS:
        df[col] = df[col].astype(str)
    return df[EXPECTED_FIELDS]


def load_data_dictionary(path: Path = DATA_DICT_PATH) -> pd.DataFrame:
    """Load the official data dictionary CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Supplied data dictionary CSV not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_validation_template(path: Path = VALIDATION_TEMPLATE_PATH) -> pd.DataFrame:
    """Load the official validation template CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Supplied validation template CSV not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def audit_dataset(df: pd.DataFrame, mock_df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Audit schema, missing/blank values, duplicates, and CSV vs JSON parity."""
    missing_or_blank: dict[str, int] = {}
    for col in EXPECTED_FIELDS:
        series = df[col]
        blank_count = int(
            series.isna().sum()
            + series.dropna().map(lambda v: str(v).strip() == "").sum()
        )
        missing_or_blank[col] = blank_count

    duplicate_case_ids = int(df["case_id"].duplicated().sum())
    exact_content_dupes = int(
        df[["intent", "question", "reference_answer", "expected_action"]].duplicated().sum()
    )
    unique_templates = int(
        df[["intent", "question", "reference_answer", "expected_action"]]
        .drop_duplicates()
        .shape[0]
    )

    csv_json_equal: bool | None = None
    if mock_df is not None:
        csv_json_equal = df[EXPECTED_FIELDS].equals(mock_df[EXPECTED_FIELDS])

    return {
        "practice_file": PRACTICE_CSV_PATH.name,
        "mock_json_file": MOCK_JSON_PATH.name,
        "data_dictionary_file": DATA_DICT_PATH.name,
        "validation_template_file": VALIDATION_TEMPLATE_PATH.name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "case_id_dtype_is_text": bool(df["case_id"].map(lambda v: isinstance(v, str)).all()),
        "missing_or_blank_by_column": missing_or_blank,
        "total_missing_or_blank": int(sum(missing_or_blank.values())),
        "duplicate_case_ids": duplicate_case_ids,
        "unique_intents": sorted(df["intent"].unique().tolist()),
        "intent_counts": {
            str(k): int(v) for k, v in df["intent"].value_counts().sort_index().items()
        },
        "action_counts": {
            str(k): int(v) for k, v in df["expected_action"].value_counts().sort_index().items()
        },
        "unique_question_templates": unique_templates,
        "repeated_content_rows": exact_content_dupes,
        "csv_matches_mock_json": csv_json_equal,
    }
