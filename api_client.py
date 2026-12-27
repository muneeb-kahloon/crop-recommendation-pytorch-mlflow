"""In-process client for the shared CSV ETL service.

Streamlit Cloud cannot reliably make an HTTP request back into its own app URL.
The dashboard therefore calls the same reusable ETL function used by FastAPI.
The protected HTTP endpoint remains available to external clients.
"""
from csv_pipeline import run_csv_pipeline


def run_csv_pipeline_via_api():
    """Run the repository CSV ETL without a fragile self-referential HTTP call."""
    frame, metadata = run_csv_pipeline(
        drop_duplicates=True,
        fill_numeric_missing=True,
    )
    metadata["api_transport"] = "Shared FastAPI ETL service function (in-process)"
    metadata["api_warning"] = None
    return frame, metadata
