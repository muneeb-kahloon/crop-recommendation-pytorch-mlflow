"""Phase 2 scikit-learn training and inference utilities."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "database" / "crop_recommendation.csv"
MODEL_PATH = ROOT / "models" / "crop_sklearn_pipeline.joblib"
METRICS_PATH = ROOT / "database" / "sklearn_metrics.json"
NUMERIC = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CATEGORICAL = ["soil_texture"]
FEATURES = NUMERIC + CATEGORICAL
SOIL_TEXTURES = ["Loam", "Sandy Loam", "Clay Loam", "Silt Loam"]

def build_pipeline():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessor", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ])

def train_model(data_path=DATA_PATH):
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Training CSV not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURES + ["label"]) - set(frame.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    frame = frame[FEATURES + ["label"]].copy()
    frame["label"] = frame["label"].astype("string").str.strip()
    frame = frame.dropna(subset=["label"])
    frame = frame[frame["label"] != ""]
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["soil_texture"] = frame["soil_texture"].replace(r"^\s*$", pd.NA, regex=True)
    counts = frame["label"].value_counts()
    frame = frame[frame["label"].isin(counts[counts >= 2].index)]
    if frame["label"].nunique() < 2:
        raise ValueError("Need at least two crop classes with two rows each.")
    X, y = frame[FEATURES], frame["label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    fitted = build_pipeline()
    fitted.fit(X_train, y_train)
    pred = fitted.predict(X_test)
    classes = fitted.named_steps["classifier"].classes_.tolist()
    metrics = {
        "dataset": path.name,
        "dataset_rows": int(len(frame)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "classes": classes,
        "accuracy": round(float(accuracy_score(y_test, pred)) * 100, 2),
        "weighted_f1": round(float(f1_score(y_test, pred, average="weighted")) * 100, 2),
        "classification_report": classification_report(
            y_test, pred, labels=classes, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=classes).tolist(),
        "data_note": "Bundled CSV is synthetic demonstration data, not validated field observations."
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Train it first using the UI or python src/train_sklearn.py."
        )
    return joblib.load(MODEL_PATH)

def predict_crop(values, fitted=None):
    fitted = fitted or load_model()
    row = pd.DataFrame([{key: values[key] for key in FEATURES}])
    prediction = str(fitted.predict(row)[0])
    probabilities = fitted.predict_proba(row)[0]
    ranking = sorted(
        [{"crop": str(name), "confidence": round(float(prob) * 100, 2)}
         for name, prob in zip(fitted.named_steps["classifier"].classes_, probabilities)],
        key=lambda item: item["confidence"], reverse=True
    )
    return prediction, ranking
