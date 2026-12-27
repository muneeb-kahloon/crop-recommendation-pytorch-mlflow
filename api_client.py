import os
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

def _secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, os.getenv(name, ""))).strip()
    except Exception:
        return str(os.getenv(name, "")).strip()

def run_csv_pipeline_via_api():
    base = _secret("FASTAPI_URL").rstrip("/")
    key = _secret("FASTAPI_API_KEY")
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
