"""Streamlit UI with a mounted FastAPI service at /api."""
import streamlit as st
from starlette.routing import Mount
from api.main import app as fastapi_app

app = st.App(
    "dashboard.py",
    routes=[Mount("/api", app=fastapi_app)],
)
