"""Standalone FastAPI service for the repository CSV ETL.

Configure FASTAPI_API_KEY as an environment variable on the API host (Render).
"""
import hmac
import os
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader

from csv_pipeline import run_csv_pipeline

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
app = FastAPI(
    title="AgriVision CSV Pipeline API",
    description="Extract, validate and clean database/crop_recommendation.csv.",
    version="2.1.0",
)


def require_api_key(provided_key: str | None = Depends(api_key_header)) -> bool:
    expected = os.getenv("FASTAPI_API_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="FASTAPI_API_KEY is not configured on the API host.")
    if not provided_key or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return True


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "AgriVision CSV Pipeline API"}


@app.post("/pipeline/run", dependencies=[Depends(require_api_key)])
def run_pipeline() -> dict[str, Any]:
    try:
        frame, metadata = run_csv_pipeline()
        records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
        return {**metadata, "records": records}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV pipeline failed: {exc}") from exc
