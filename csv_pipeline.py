"""Reusable ETL: GitHub CSV -> validation -> cleaning -> CSV load/reload."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "database" / "crop_recommendation.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "crop_recommendation_clean.csv"
REQUIRED_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "soil_texture", "label"]
NUMERIC_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

def run_csv_pipeline(drop_duplicates: bool = True, fill_numeric_missing: bool = True):
    if not CSV_PATH.is_file():
        raise FileNotFoundError("Expected database/crop_recommendation.csv committed to GitHub.")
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

    rows_before_cleaning = len(df)
    df = df.dropna(subset=["label"]).copy()
    rows_missing_target_removed = rows_before_cleaning - len(df)
    duplicates_before = len(df)
    if drop_duplicates:
        df = df.drop_duplicates()
    duplicates_removed = duplicates_before - len(df)

    if fill_numeric_missing:
        for column in NUMERIC_COLUMNS:
            if df[column].isna().any():
                median = df[column].median()
                if pd.isna(median):
                    raise ValueError(f"Column {column} contains no usable numeric values.")
                df[column] = df[column].fillna(float(median))
        df["soil_texture"] = df["soil_texture"].fillna("Unknown")
    df = df.reset_index(drop=True)

    # Load stage: index=False prevents writing an extra index column.
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    # Reload the saved artifact to verify the CSV is readable and idempotent.
    loaded = pd.read_csv(PROCESSED_PATH)
    if list(loaded.columns) != REQUIRED_COLUMNS:
        raise ValueError("Saved CSV failed its schema reload check.")

    metadata = {
        "status": "success",
        "source": "database/crop_recommendation.csv",
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(loaded)),
        "duplicates_removed": int(duplicates_removed),
        "rows_removed": int(rows_missing_target_removed + duplicates_removed),
        "columns": REQUIRED_COLUMNS,
        "classes": sorted(loaded["label"].astype(str).unique().tolist()),
        "missing_after_cleaning": {k: int(v) for k, v in loaded.isna().sum().items()},
        "saved_csv": "data/processed/crop_recommendation_clean.csv",
        "task": "multiclass crop classification",
        "reload_verified": True,
        "csv_index": False,
    }
    return loaded, metadata
