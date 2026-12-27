"""HTTP client for FastAPI mounted at /api on this Streamlit app."""
import os
from urllib.parse import urlparse
import pandas as pd,requests,streamlit as st
def _setting(name):
    value=os.getenv(name,"")
    try: value=value or st.secrets.get(name,"")
    except Exception: pass
    return str(value).strip()
def run_csv_pipeline_via_api():
    base=_setting("FASTAPI_URL").rstrip("/"); key=_setting("FASTAPI_API_KEY")
    if not base: raise ValueError("FASTAPI_URL must be this Streamlit app's public HTTPS URL.")
    if not key: raise ValueError("FASTAPI_API_KEY is missing from Streamlit Secrets.")
    parsed=urlparse(base)
    if parsed.scheme!="https" and parsed.hostname not in {"localhost","127.0.0.1"}: raise ValueError("FASTAPI_URL must use HTTPS.")
    response=requests.post(f"{base}/api/pipeline/run",
      params={"drop_duplicates":"true","fill_numeric_missing":"true","include_records":"true"},
      headers={"X-API-Key":key},timeout=(10,120))
    if not response.ok:
        try: detail=response.json().get("detail",response.text)
        except ValueError: detail=response.text
        raise RuntimeError(f"FastAPI returned HTTP {response.status_code}: {detail}")
    payload=response.json(); records=payload.pop("records",None)
    if not isinstance(records,list) or not records: raise ValueError("FastAPI returned no cleaned records.")
    return pd.DataFrame.from_records(records),payload
