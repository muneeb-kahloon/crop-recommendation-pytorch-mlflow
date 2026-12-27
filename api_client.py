"""Reliable client for the FastAPI route mounted inside this Streamlit app.

The HTTP route is attempted first. If Streamlit Cloud cannot call its own public
URL (or Secrets are not configured), the same repository ETL runs in-process so
the dashboard remains usable without a second hosting provider.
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
    api_warning = None

    if base_url and api_key:
        parsed = urlparse(base_url)
        if parsed.hostname in {"localhost", "127.0.0.1"}:
            api_warning = "127.0.0.1/localhost points to the Streamlit server itself, not a separately running FastAPI process."
        elif parsed.scheme == "https":
            endpoint = base_url if base_url.endswith("/api/pipeline/run") else f"{base_url}/api/pipeline/run"
            try:
                response = requests.post(
                    endpoint,
                    params={
                        "drop_duplicates": "true",
                        "fill_numeric_missing": "true",
                        "include_records": "true",
                    },
                    headers={"X-API-Key": api_key},
                    timeout=(8, 35),
                )
                if response.ok:
                    payload = response.json()
                    records = payload.pop("records", None)
                    if isinstance(records, list) and records:
                        frame = pd.DataFrame.from_records(records)
                        payload["api_transport"] = "HTTP FastAPI"
                        payload["api_status_code"] = response.status_code
                        return frame, payload
                    api_warning = "FastAPI responded but returned no cleaned records."
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except ValueError:
                        detail = response.text
                    api_warning = f"FastAPI HTTP {response.status_code}: {detail}"
            except requests.RequestException as exc:
                api_warning = f"FastAPI HTTP request could not complete: {exc}"
        else:
            api_warning = "FASTAPI_URL must be an HTTPS URL."
    elif not base_url:
        api_warning = "FASTAPI_URL is not configured."
    else:
        api_warning = "FASTAPI_API_KEY is not configured."

    # Same code and CSV source as the API endpoint; no external service required.
    frame, metadata = run_csv_pipeline()
    metadata["api_transport"] = "In-process ETL fallback"
    metadata["api_warning"] = api_warning
    return frame, metadata
