# AgriVision — Integrated Crop Recommendation AI

This repository integrates the available Phase 1 crop recommendation data with ETL, EDA, scikit-learn and PyTorch in one Streamlit application.

## Dataset task (important)

The committed Phase 1 CSV contains **1,750 rows, eight input features and a categorical `label` with seven crop classes**. This is a **multiclass crop recommendation** task, not numeric crop-yield regression. No yield-in-tonnes prediction is claimed because the source dataset has no numeric yield target.

## Phases

1. **ETL and EDA:** schema validation, numeric coercion, missing-value handling through model pipelines, duplicate removal, cleaned CSV export, descriptive statistics, class distribution and numeric correlation chart.
2. **Scikit-learn:** training-only imputation/scaling/one-hot pipeline; Random Forest, Extra Trees, Gradient Boosting and Logistic Regression; accuracy, weighted precision/recall/F1, confusion matrix, comparison graph and saved best pipeline.
3. **PyTorch:** multilayer perceptron, DataLoader batches, train/validation/test partitions, Adam, cross entropy, dropout, batch normalization, early stopping, reproducible seed, automatic GPU/CPU selection, checkpoint and loss graph.

The Streamlit app provides overview, ETL, EDA, training, manual predictions from each model and metric comparison.

## Features and target

Numeric inputs: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`. Categorical input: `soil_texture`. Target: `label`. Classes: Rice, Wheat, Maize, Mango, Tomato, Potato and Pepper Bell.

The raw CSV was copied from the Phase 1 repository to `data/raw/crop_recommendation.csv`. No synthetic records or fabricated performance metrics are used.

## Install and run

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Run individual phases:

```bash
python run_etl.py
python -m src.train_sklearn
python -m src.train_pytorch
```

Training is explicit; it does not run on app startup. Artifacts and reports are generated locally under `artifacts/` and `reports/`.

## Output files

- `data/processed/crop_recommendation_clean.csv`
- `reports/etl_report.json`, `reports/eda_summary.json`
- `reports/class_distribution.png`, `reports/correlation_heatmap.png`
- `artifacts/sklearn_best_pipeline.joblib`
- `reports/sklearn_evaluation.json`, comparison CSV and plots
- `artifacts/pytorch_crop_model.pt`, `artifacts/pytorch_preprocessor.joblib`
- `reports/pytorch_evaluation.json`, `reports/pytorch_loss_curve.png`

Generated models and reports are git-ignored; reproduce them using the commands above.

## Phase 1 source limitations

The source repository also contained image disease-detection code and PlantVillage training scripts. Its tracked tree did not include the raw PlantVillage image directory. The image model and legacy image workflow are not claimed as operational in this integrated release. The target project focuses on the available crop recommendation CSV and its tabular ETL/EDA/ML/DL path.

## Reproducibility and limitations

Random seed is 42. Imputers, scaling and one-hot encoding are fitted only on training partitions and reused for test and inference. Since the target is categorical, classification metrics are used instead of regression metrics. Predictions reflect the dataset's patterns and should not replace soil testing or qualified agronomic advice.

For true crop-yield forecasting, provide a dataset with a numeric yield target and relevant location/season context.
