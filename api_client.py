"""CSV pipeline client.

When FASTAPI_URL and FASTAPI_API_KEY are configured, call the deployed FastAPI.
If no API URL is configured, use the same repository-local ETL as a safe demo fallback.
"""
import os
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st

from csv_pipeline import run_csv_pipeline


def _setting(name: str) -> str:
    value = os.getenv(name, "")
    try:
        value = value or st.secrets.get(name, "")
    except Exception:
        pass
    return str(value).strip()


def run_csv_pipeline_via_api():
    base_url = _setting("FASTAPI_URL").rstrip("/")
    api_key = _setting("FASTAPI_API_KEY")

    if not base_url:
        return run_csv_pipeline()

    parsed = urlparse(base_url)
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError("FASTAPI_URL must use HTTPS for a deployed API.")

    if not api_key:
        raise ValueError("FASTAPI_API_KEY is missing from Streamlit Secrets.")

    endpoint = base_url if base_url.endswith("/pipeline/run") else f"{base_url}/pipeline/run"
    response = requests.post(
        endpoint,
        headers={"X-API-Key": api_key},
        timeout=(10, 120),
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"FastAPI request failed ({response.status_code}): {detail}")

    payload = response.json()
    records = payload.pop("records", None)
    if not isinstance(records, list):
        raise ValueError("FastAPI response did not contain a valid records list.")
    frame = pd.DataFrame.from_records(records)
    return frame, payload
