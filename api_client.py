"""Compatibility wrapper for the repository-local CSV pipeline."""
from csv_pipeline import run_csv_pipeline


def run_csv_pipeline_via_api():
    # Streamlit Cloud cannot call a service at 127.0.0.1.
    # Read the CSV from this repository directly instead.
    return run_csv_pipeline()
