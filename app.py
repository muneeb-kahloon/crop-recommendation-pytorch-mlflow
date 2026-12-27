"""Streamlit dashboard plus a FastAPI API mounted on the same public app URL."""
import os
import streamlit as st
from starlette.routing import Mount
try:
    key=str(st.secrets.get("FASTAPI_API_KEY","")).strip()
    if key: os.environ["FASTAPI_API_KEY"]=key
except Exception: pass
from api.main import app as fastapi_app
app=st.App("dashboard.py",routes=[Mount("/api",app=fastapi_app)])
