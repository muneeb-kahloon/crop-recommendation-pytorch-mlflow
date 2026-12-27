"""Protected FastAPI endpoints mounted under /api in the same Streamlit app."""
import hmac
from typing import Any
import pandas as pd
from fastapi import Depends,FastAPI,Header,HTTPException,Query
from pydantic import BaseModel,ConfigDict,Field
from pydantic_settings import BaseSettings,SettingsConfigDict
from csv_pipeline import run_csv_pipeline
class ApiSettings(BaseSettings):
    fastapi_api_key:str=Field(default="",validation_alias="FASTAPI_API_KEY")
    model_config=SettingsConfigDict(env_file=".env",extra="ignore")
settings=ApiSettings()
app=FastAPI(title="AgriVision CSV Pipeline API",description="Validated crop CSV ETL API",version="3.0.1")
class CropRecord(BaseModel):
    model_config=ConfigDict(extra="forbid")
    N:float=Field(ge=0); P:float=Field(ge=0); K:float=Field(ge=0)
    temperature:float; humidity:float=Field(ge=0,le=100); ph:float=Field(ge=0,le=14)
    rainfall:float=Field(ge=0); soil_texture:str=Field(min_length=1); label:str=Field(min_length=1)
class PipelineResponse(BaseModel):
    status:str; source:str; raw_rows:int; clean_rows:int; duplicates_removed:int; rows_removed:int
    columns:list[str]; classes:list[str]; missing_after_cleaning:dict[str,int]; saved_csv:str
    records:list[CropRecord]
def require_api_key(x_api_key:str|None=Header(default=None,alias="X-API-Key")):
    if len(settings.fastapi_api_key)<24:
        raise HTTPException(status_code=503,detail="Set FASTAPI_API_KEY in this Streamlit app's Secrets.")
    if not x_api_key or not hmac.compare_digest(x_api_key,settings.fastapi_api_key):
        raise HTTPException(status_code=401,detail="Missing or invalid API key.")
@app.get("/health")
def health(): return {"status":"ok","service":"AgriVision FastAPI mounted in Streamlit"}
@app.post("/pipeline/run",response_model=PipelineResponse)
def run_pipeline(drop_duplicates:bool=Query(True,description="Remove duplicate rows"),
    fill_numeric_missing:bool=Query(True,description="Fill numeric missing values with medians"),
    include_records:bool=Query(True,description="Return cleaned records for ML training"),
    _:None=Depends(require_api_key))->dict[str,Any]:
    try:
        df,meta=run_csv_pipeline(drop_duplicates,fill_numeric_missing)
        records=df.astype(object).where(pd.notna(df),None).to_dict(orient="records") if include_records else []
        return {**meta,"records":records}
    except FileNotFoundError as e: raise HTTPException(status_code=404,detail=str(e)) from e
    except ValueError as e: raise HTTPException(status_code=422,detail=str(e)) from e
    except Exception as e: raise HTTPException(status_code=500,detail=f"CSV pipeline failed: {e}") from e
