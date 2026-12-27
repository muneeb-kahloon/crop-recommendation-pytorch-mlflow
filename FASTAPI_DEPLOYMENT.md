# FastAPI + Streamlit Cloud (single deployment; no separate API host)

The app serves both the Streamlit dashboard and FastAPI from the same public Streamlit URL. app.py mounts FastAPI at /api using Streamlit's ASGI application support.

## Streamlit Cloud setup
1. Keep the GitHub repository's main file set to app.py.
2. In Streamlit Cloud, open App settings → Secrets.
3. Add this app's own public URL as FASTAPI_URL (not localhost).
4. Add a private API key of at least 24 characters as FASTAPI_API_KEY.
5. Save Secrets and reboot the app.

Example (replace both values with your own):
```toml
FASTAPI_URL = "https://YOUR-APP-NAME.streamlit.app"
FASTAPI_API_KEY = "YOUR_PRIVATE_KEY_AT_LEAST_24_CHARACTERS"
```

Each of the three Streamlit apps has its own FastAPI endpoint. Set FASTAPI_URL to that same app's own public URL in its Secrets.

## Endpoints
- GET /api/health — health check.
- GET /api/docs — interactive OpenAPI documentation.
- POST /api/pipeline/run?drop_duplicates=true&fill_numeric_missing=true&include_records=true — protected CSV ETL.

The request sends the API key in the X-API-Key header. Pydantic validates crop records. HTTP 200 indicates success; 401 indicates a missing/incorrect key; 422 indicates invalid data or parameters; 500 indicates an internal pipeline error.

## Local development
Create a private .env file from .env.example. Run streamlit run app.py. For local use, set FASTAPI_URL to http://localhost:8501 (or the configured Streamlit port). Never commit .env or real keys.

The API reads database/crop_recommendation.csv, cleans it, saves data/processed/crop_recommendation_clean.csv with index=False, then reloads the saved CSV to verify it. No upload is required.