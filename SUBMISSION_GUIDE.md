# AgriVision AI — Professor Submission Guide

## Three project phases
1. **Phase 1 — ETL + EDA:** protected FastAPI extraction from database/crop_recommendation.csv, Pydantic record validation, pandas cleaning, processed CSV save/reload, and structured EDA.
2. **Phase 2 — Scikit-learn ML:** stratified hold-out split, majority-class baseline, ColumnTransformer preprocessing, 3-fold GridSearchCV, held-out metrics, joblib save/reload, and live prediction.
3. **Phase 3 — PyTorch + MLflow:** Dataset/DataLoader, input-hidden-output MLP, training loop, validation/early stopping, two learning-rate trials, MLflow logging and live prediction from the best logged model.

The CSV target is a crop label. This is **multiclass crop recommendation**, not numeric crop-yield regression. PlantVillage disease-image classification is a separate image workflow.

## Deployment — GitHub + Streamlit only
- GitHub stores the source code and committed dataset.
- Each Streamlit Community Cloud app serves its dashboard and a FastAPI sub-application from the same public URL.
- The FastAPI routes are mounted at /api by app.py using Streamlit's ASGI application support. No Render service or separate API host is used.

For each Streamlit app, set the following in **App settings → Secrets**. Use that app's own public URL and the same private key you configured in its Secrets:
```toml
FASTAPI_URL = "https://YOUR-APP-NAME.streamlit.app"
FASTAPI_API_KEY = "YOUR_PRIVATE_KEY_AT_LEAST_24_CHARACTERS"
OPENWEATHER_API_KEY = "YOUR_OPENWEATHER_KEY"
```
OpenWeather is optional. Never commit real keys to GitHub. The earlier key shared in chat should be replaced with a new one.

## API viva demonstration
- Health: GET /api/health
- Interactive schema: GET /api/docs
- Pipeline: POST /api/pipeline/run?drop_duplicates=true&fill_numeric_missing=true&include_records=true
- Header: X-API-Key
- Explain HTTP 200, 401, 422 and 500 responses.
- Explain that Pydantic settings reads FASTAPI_API_KEY from .env locally and from Streamlit Secrets in the deployed app.

## Demonstration sequence
1. Phase 1: open EDA & Data Pipeline, click Run Pipeline, show raw/clean row counts, removed duplicates, Pydantic rejection of pH=15, saved CSV path, index=False, reload verification and a live pandas EDA question.
2. Phase 2: run ETL, train the Scikit-learn model, explain stratification and random_state, compare majority baseline with held-out test metrics, explain the 3-fold search and total fits, show best parameters, then predict a new field record using the reloaded joblib pipeline.
3. Phase 3: run ETL, train the neural network, explain tensor dimensions and zero_grad → forward → loss → backward → optimizer.step, show validation with eval/no_grad, compare two MLflow tuning runs and use Prediction Studio to predict with the best logged model.
4. Show PlantVillage disease classification separately if its image dataset/model is available.

## Final deployment checks
- Each Streamlit app is connected to the correct GitHub repository and branch main, with app.py as its entry point.
- Set FASTAPI_URL to that same app's HTTPS public URL in that app's Secrets; never use 127.0.0.1 on Streamlit Cloud.
- Set a fresh FASTAPI_API_KEY in Streamlit Secrets and reboot each app.
- Test /api/health, /api/docs and Run Pipeline in each app.
- Test Phase 2 training/prediction and Phase 3 tuning, MLflow comparison and prediction.
- Capture successful live screenshots and submit the three GitHub and Streamlit URLs.
