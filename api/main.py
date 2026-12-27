import hmac
import os
from typing import Any

import pandas as pd
import streamlit as st
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader

from csv_pipeline import run_csv_pipeline

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
app = FastAPI(
    title="AgriVision CSV Pipeline API",
    description="Repository-local crop CSV extraction, validation and cleaning.",
    version="2.0.0",
)


def configured_api_key() -> str:
    try:
        value = st.secrets.get("FASTAPI_API_KEY", "")
        if value:
            return str(value).strip()
    except Exception:
        pass
    return os.getenv("FASTAPI_API_KEY", "").strip()


def require_api_key(provided_key: str | None = Depends(api_key_header)):
    expected = configured_api_key()
    if not expected:
        raise HTTPException(status_code=503, detail="FASTAPI_API_KEY is not configured in Streamlit Secrets.")
    if not provided_key or not hmac.compare_digest(provided_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return True


@app.get("/health")
def health():
    return {"status": "ok", "service": "AgriVision CSV Pipeline API"}


@app.post("/pipeline/run", dependencies=[Depends(require_api_key)])
def run_pipeline() -> dict[str, Any]:
    try:
        df, metadata = run_csv_pipeline()
        records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
        return {**metadata, "records": records}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV pipeline failed: {exc}") from exc
