"""Repository-local CSV ETL shared by Streamlit pages and the optional FastAPI route."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "database" / "crop_recommendation.csv"
REQUIRED_COLUMNS = [
    "N", "P", "K", "temperature", "humidity", "ph",
    "rainfall", "soil_texture", "label",
]
NUMERIC_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def run_csv_pipeline():
    """Read the committed repository CSV, validate its schema, clean it and return data + metadata."""
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Repository dataset is missing: {CSV_PATH}. "
            "Expected database/crop_recommendation.csv committed to GitHub."
        )
    raw = pd.read_csv(CSV_PATH)
    missing = sorted(set(REQUIRED_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = raw[REQUIRED_COLUMNS].copy()
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("soil_texture", "label"):
        values = df[column].astype("string").str.strip()
        df[column] = values.mask(values.eq(""), pd.NA)

    before = len(df)
    df = df.dropna(subset=["label"]).drop_duplicates().reset_index(drop=True)
    metadata = {
        "status": "success",
        "source": "database/crop_recommendation.csv",
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(df)),
        "duplicates_or_missing_labels_removed": int(before - len(df)),
        "columns": REQUIRED_COLUMNS,
        "classes": sorted(df["label"].dropna().astype(str).unique().tolist()),
        "missing_after_cleaning": {k: int(v) for k, v in df.isna().sum().items()},
        "task": "multiclass crop classification",
    }
    return df, metadata
