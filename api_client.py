import os
import pandas as pd
import requests
import streamlit as st

def run_csv_pipeline_via_api():
    base = str(st.secrets.get("FASTAPI_URL", os.getenv("FASTAPI_URL", ""))).strip().rstrip("/")
    key = str(st.secrets.get("FASTAPI_API_KEY", os.getenv("FASTAPI_API_KEY", ""))).strip()
    if not base:
        raise RuntimeError("FASTAPI_URL is missing. Deploy api/main.py and configure FASTAPI_URL.")
    if not key:
        raise RuntimeError("FASTAPI_API_KEY is missing. Configure it in .env / Streamlit Secrets.")
    response = requests.post(f"{base}/pipeline/run", headers={"X-API-Key": key}, timeout=90)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(payload.get("detail", "Unexpected FastAPI response."))
    return pd.DataFrame(payload["records"]), {k:v for k,v in payload.items() if k != "records"}
