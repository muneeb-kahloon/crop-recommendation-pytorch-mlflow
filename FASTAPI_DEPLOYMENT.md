# FastAPI CSV Pipeline Deployment

## Deploy the API separately from Streamlit
1. In Render, choose **New + → Blueprint** and select this GitHub repository.
2. Render reads `render.yaml` and creates the `agrivision-csv-api` web service.
3. In the service environment settings, add `FASTAPI_API_KEY` using your private key. Do not put the key in GitHub.
4. Deploy. Copy the public service URL, for example `https://your-service.onrender.com`.
5. Set `FASTAPI_URL` to that URL in the Streamlit app's **App settings → Secrets**.

## Streamlit Secrets
```toml
FASTAPI_URL = "https://your-service.onrender.com"
FASTAPI_API_KEY = "your_private_key"
```

## Local .env
```env
FASTAPI_URL=http://127.0.0.1:8000
FASTAPI_API_KEY=your_private_key
```

Start the API from the repository root:
```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Then start Streamlit in another terminal:
```bash
streamlit run app.py
```

API health check: `GET /health`
Protected pipeline: `POST /pipeline/run` with header `X-API-Key`.

The API extracts the repository CSV, validates its required columns, removes duplicate rows, cleans numeric fields and returns the cleaned records to Streamlit. Keep `.env` and Streamlit Secrets private.
