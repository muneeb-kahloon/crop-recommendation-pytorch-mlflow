"""Protected FastAPI routes mounted inside the Streamlit ASGI application."""
import hmac
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from csv_pipeline import run_csv_pipeline

class ApiSettings(BaseSettings):
    fastapi_api_key: str = Field(min_length=24, validation_alias="FASTAPI_API_KEY")
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = ApiSettings()
app = FastAPI(
    title="AgriVision CSV Pipeline API",
    description="Extract, validate, clean and persist the committed crop recommendation CSV.",
    version="3.0.0",
)

class CropRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    N: float = Field(ge=0)
    P: float = Field(ge=0)
    K: float = Field(ge=0)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0)
    soil_texture: str = Field(min_length=1)
    label: str = Field(min_length=1)

class PipelineResponse(BaseModel):
    status: str
    source: str
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    rows_removed: int
    columns: list[str]
    classes: list[str]
    missing_after_cleaning: dict[str, int]
    saved_csv: str
    records: list[CropRecord]

def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.fastapi_api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "AgriVision FastAPI mounted in Streamlit"}

@app.post("/pipeline/run", response_model=PipelineResponse)
def run_pipeline(
    drop_duplicates: bool = Query(default=True, description="Remove repeated rows."),
    fill_numeric_missing: bool = Query(default=True, description="Fill missing numeric values with column medians."),
    include_records: bool = Query(default=True, description="Include cleaned rows for downstream training."),
    _: None = Depends(require_api_key),
) -> dict[str, Any]:
    try:
        frame, metadata = run_csv_pipeline(
            drop_duplicates=drop_duplicates,
            fill_numeric_missing=fill_numeric_missing,
        )
        records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records") if include_records else []
        return {**metadata, "records": records}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"CSV pipeline failed: {exc}") from exc
