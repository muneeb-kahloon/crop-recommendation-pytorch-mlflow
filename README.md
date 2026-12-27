# AgriVision AI — Integrated Phase 1, Phase 2 and Phase 3

A single Streamlit application that combines the original AgriVision Phase 1 agriculture features, Phase 2 machine-learning workflows, and Phase 3 PyTorch neural-network training with MLflow experiment tracking.

## Project phases

### Phase 1 — Dataset extraction, cleaning, EDA and smart farming
- PlantVillage ZIP upload or local folder discovery.
- Image verification, corrupted-image skipping, RGB conversion and class-distribution export.
- Original crop disease classifier. The original Phase 1 model is downloaded from the public source repository on first use and SHA-1 Git-blob integrity is verified.
- Soil pH and fertilizer guidance, crop suitability ranking, weather advisory and rule-based farming assistant.
- Tabular crop recommendation CSV ETL and EDA reports.

PlantVillage image layout:
```text
data/raw/PlantVillage/
  Tomato___Early_blight/
    image1.jpg
    image2.jpg
  Tomato___healthy/
    image1.jpg
    image2.jpg
```
The app also accepts a ZIP with this class-folder structure. The dataset is not included in GitHub; upload your own PlantVillage dataset. ETL does not need an API key or a user-supplied CSV.

### Phase 2 — Machine learning
- Scikit-learn: Random Forest, Extra Trees, Gradient Boosting and Logistic Regression with preprocessing fitted on training data only.
- MobileNetV2 transfer learning for PlantVillage image classification.
- Held-out evaluation, confusion matrix, metrics, model artifacts and manual prediction interfaces.

### Phase 3 — PyTorch + MLflow
The crop recommendation network is a multilayer perceptron (MLP):
```text
Input layer:       n transformed features
Hidden layer 1:    Linear(n, 128) → ReLU → BatchNorm → Dropout(0.25)
Hidden layer 2:    Linear(128, 64) → ReLU → BatchNorm → Dropout(0.15)
Output layer:      Linear(64, number of crop classes)
```
- DataLoader mini-batches, Adam optimizer and CrossEntropyLoss.
- Stratified train/validation/test partitions and validation-based early stopping.
- Automatic CUDA GPU or CPU selection and reproducible seed.
- MLflow logs architecture/training parameters, per-epoch train/validation loss, held-out metrics, model checkpoint and evaluation artifacts.
- Model, preprocessor, class names, evaluation JSON and loss graph are saved under `artifacts/` and `reports/`.

## Dataset task and limitations
The bundled crop recommendation dataset has eight input features and a categorical `label` target with seven crop classes. This is **multiclass crop recommendation**, not numeric crop-yield regression. No yield-in-tonnes prediction is claimed because the dataset has no numeric yield target. PlantVillage image classification is a separate workflow.

Model confidence and image predictions are decision-support outputs, not a replacement for field measurements, soil testing or qualified agronomic advice.

## Install and run (Python 3.11 recommended)

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Run individual tabular workflows:
```bash
python run_etl.py
python -m src.train_sklearn
python -m src.train_pytorch
```

Training is started explicitly from the app or command line; it does not run automatically at startup.

## MLflow experiment tracking
Training writes an MLflow file-store under `./mlruns`. After training locally, open a second terminal in the project folder and run:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Then open http://127.0.0.1:5000. The Streamlit Cloud filesystem is temporary, so MLflow runs created in a Cloud session are not durable across restarts. For persistent tracking, configure a remote MLflow tracking server and artifact store.

## Streamlit Community Cloud
- Repository: `muneeb-kahloon/crop-recommendation-pytorch-mlflow`
- Branch: `main`
- Main file: `app.py`
- Python: `3.11`

TensorFlow CPU 2.18.1 requires a compatible Python runtime; use Python 3.11 for this integrated requirements set. PyTorch training on Streamlit Cloud may be slow or memory-limited; for larger datasets or longer runs, train locally or on a suitable compute service and deploy the resulting artifacts.

## Optional weather API key
Only live weather retrieval needs an OpenWeather API key. Local `.env`:
```env
OPENWEATHER_API_KEY=your_key_here
```
Streamlit Cloud Secrets:
```toml
OPENWEATHER_API_KEY = "your_key_here"
```
Never commit real API keys, `.env` files or Streamlit secrets.

## Main folders
- `app.py` — integrated Streamlit navigation and user interface.
- `modules/` — original Phase 1 agronomy/disease modules and PlantVillage ETL / MobileNetV2 utilities.
- `database/` — original Phase 1 class map, disease/agronomic/fertilizer JSON data and crop CSV.
- `src/` — tabular ETL, EDA, scikit-learn, PyTorch model, training and prediction.
- `artifacts/` — generated model checkpoints and preprocessors (git-ignored).
- `reports/` — generated metrics, EDA and plots (git-ignored).
- `mlruns/` — local MLflow experiment tracking store (git-ignored).
