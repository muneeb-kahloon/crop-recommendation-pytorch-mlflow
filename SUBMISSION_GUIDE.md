# AgriVision AI — Professor Submission & Deployment Guide

## Project deliverables
This project is organized into three GitHub repositories:

1. **Phase 1 — Data pipeline and smart agriculture:** crop CSV extraction/cleaning, EDA, disease-image classification, soil/fertilizer tools and weather advisory.
2. **Phase 2 — Machine learning:** Scikit-learn crop recommendation trained on the Phase 1 cleaned CSV; PlantVillage MobileNetV2 remains a separate image-classification workflow.
3. **Phase 3 — Deep learning:** PyTorch MLP crop classifier, interactive input/prediction, training metrics and MLflow experiment tracking.

The tabular dataset is `database/crop_recommendation.csv`. Its target is a crop class label, so the tabular task is **multiclass crop recommendation**, not numeric yield regression. PlantVillage image classification is separate.

## Deployment architecture
- Source code and dataset: GitHub, branch `main`.
- User interface: Streamlit Community Cloud, entry file `app.py`.
- CSV service: one FastAPI web service deployed from the Phase 3 repository using `render.yaml` (or deploy the same API from any one of the three repositories).
- All three Streamlit apps can use the same FastAPI service because the CSV schema and dataset are shared.

## Deploy FastAPI once
1. Open Render and select **New → Blueprint**.
2. Connect `muneeb-kahloon/crop-recommendation-pytorch-mlflow`, branch `main`.
3. Render reads `render.yaml` and builds the `agrivision-csv-api` service.
4. Generate a new private key locally:
   ```powershell
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
5. In the Render service's Environment settings, set `FASTAPI_API_KEY` to that generated value and deploy.
6. Copy the deployed service's HTTPS base URL. Test `https://YOUR-SERVICE.onrender.com/health`; it should return a JSON status of `ok`.

**Important:** `127.0.0.1` is the user's own computer, not the deployed API. Never use `http://127.0.0.1:8000` in Streamlit Cloud Secrets.

## Configure each Streamlit app
For each of the three Streamlit Cloud apps, open **App settings → Secrets** and paste the following, replacing the example values with your deployed Render URL and the same private key stored on Render:

```toml
FASTAPI_URL = "https://YOUR-SERVICE.onrender.com"
FASTAPI_API_KEY = "PASTE_THE_SAME_PRIVATE_KEY_HERE"
OPENWEATHER_API_KEY = "YOUR_OPENWEATHER_KEY"
```

The OpenWeather key is optional and only enables live weather retrieval. Do not add real keys to GitHub, README files, or screenshots. If weather is not part of the demonstration, omit that line.

## Recommended demonstration sequence
1. Open Phase 1 and run **EDA & Data Pipeline → Run Pipeline**. Show source rows, cleaned rows, crop-class distribution, feature correlation and missing-value report.
2. Open Phase 2 and run **Phase 1 Dataset ETL → Run Pipeline**, then **Phase 2 Model Training & Prediction → Train Crop Recommendation Model**. Enter new soil and weather values and show the crop ranking.
3. Open Phase 3 and run the CSV pipeline, then train the PyTorch network. Show the input layer, two hidden layers, output layer, loss curves, evaluation metrics and MLflow run details. Submit a new field record in Prediction Studio.
4. Demonstrate PlantVillage disease detection/MobileNetV2 separately only if the image dataset and model assets are available.

## Final checks before submission
- Confirm each Streamlit app is connected to the intended GitHub repository, branch `main`, and entry file `app.py`.
- Confirm the Render health endpoint responds successfully.
- Confirm each Streamlit app has the correct HTTPS `FASTAPI_URL` and matching API key.
- Test Run Pipeline, Phase 2 training/prediction, Phase 3 PyTorch training/prediction, and optional weather/disease features.
- Capture fresh screenshots of successful runs and include the three live app URLs and GitHub repository URLs in the professor's submission form.
- Do not claim numeric yield prediction: the provided CSV has crop labels, not a numeric yield target.

## Resource note
Free cloud services can sleep, restart or have memory/time limits. PyTorch/TensorFlow training and large PlantVillage image datasets may exceed free-tier limits. For a live demonstration, train models ahead of time where appropriate and verify that generated model artifacts are available after deployment. Streamlit Cloud's local filesystem and local MLflow runs are not durable across app restarts.
