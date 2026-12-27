import hmac
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
CSV_PATH = Path(os.getenv("CROP_CSV_PATH", str(ROOT / "data/raw/crop_recommendation.csv"))).expanduser()
API_KEY = os.getenv("FASTAPI_API_KEY", "")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

app = FastAPI(
    title="AgriVision CSV Pipeline API",
    description="Secure CSV extraction, validation and cleaning service for AgriVision phases.",
    version="1.0.0",
)

def require_api_key(provided_key: str | None = Depends(api_key_header)):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="FASTAPI_API_KEY is not configured on the API server.")
    if not provided_key or not hmac.compare_digest(provided_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return True

@app.get("/health")
def health():
    return {"status": "ok", "service": "AgriVision CSV Pipeline API"}

@app.post("/pipeline/run", dependencies=[Depends(require_api_key)])
def run_pipeline() -> dict[str, Any]:
    if not CSV_PATH.exists():
        raise HTTPException(status_code=404, detail=f"CSV dataset not found at configured path: {CSV_PATH}")
    try:
        raw = pd.read_csv(CSV_PATH)
        required = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "soil_texture", "label"]
        missing = sorted(set(required) - set(raw.columns))
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing required CSV columns: {missing}")
        clean = raw[required].copy()
        for col in ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
        clean["soil_texture"] = clean["soil_texture"].astype("string").str.strip()
        clean["label"] = clean["label"].astype("string").str.strip()
        clean = clean.dropna(subset=["label"]).drop_duplicates().reset_index(drop=True)
        records = clean.astype(object).where(pd.notna(clean), None).to_dict(orient="records")
        return {
            "status": "success",
            "source": CSV_PATH.name,
            "raw_rows": int(len(raw)),
            "clean_rows": int(len(clean)),
            "columns": required,
            "classes": sorted(clean["label"].dropna().unique().tolist()),
            "missing_after_cleaning": {k: int(v) for k, v in clean.isna().sum().items()},
            "records": records,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {exc}") from exc
