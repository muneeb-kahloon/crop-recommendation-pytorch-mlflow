import json,joblib,numpy as np,pandas as pd,torch,mlflow,mlflow.pytorch
from src.config import ARTIFACTS,FEATURES,ROOT
from src.pytorch_model import CropMLP

def validate_input(values):
    frame=pd.DataFrame([values],columns=FEATURES)
    for c in FEATURES[:-1]: frame[c]=pd.to_numeric(frame[c],errors="coerce")
    if frame[FEATURES[:-1]].isna().any().any(): raise ValueError("Enter valid numbers for all numeric fields.")
    if not 0<=float(frame.loc[0,"ph"])<=14: raise ValueError("Soil pH must be between 0 and 14.")
    if not 0<=float(frame.loc[0,"humidity"])<=100: raise ValueError("Humidity must be between 0 and 100.")
    if (frame[["N","P","K","rainfall"]]<0).any().any(): raise ValueError("N, P, K and rainfall cannot be negative.")
    if not str(frame.loc[0,"soil_texture"]).strip(): raise ValueError("Choose a soil texture.")
    return frame

def predict_sklearn(values):
    path=ARTIFACTS/"sklearn_best_pipeline.joblib"
    if not path.exists(): raise FileNotFoundError("Train the scikit-learn model first.")
    frame=validate_input(values); model=joblib.load(path); pred=str(model.predict(frame)[0])
    prob=model.predict_proba(frame)[0] if hasattr(model,"predict_proba") else None
    return {"prediction":pred,"confidence":float(np.max(prob)) if prob is not None else None}

def predict_pytorch(values):
    paths=[ARTIFACTS/"pytorch_crop_model.pt",ARTIFACTS/"pytorch_preprocessor.joblib",ARTIFACTS/"pytorch_classes.json"]
    if not all(p.exists() for p in paths): raise FileNotFoundError("Train the PyTorch model first.")
    frame=validate_input(values); prep=joblib.load(paths[1]); x=prep.transform(frame).astype(np.float32)
    classes=json.loads(paths[2].read_text(encoding="utf-8"))
    report_path=ROOT/"reports"/"pytorch_evaluation.json"
    report=json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    run_id=report.get("mlflow_run_id")
    model=None
    loaded_from_mlflow=False
    if run_id:
        mlflow_db=ROOT/"mlflow.db"
        mlflow.set_tracking_uri("sqlite:///"+mlflow_db.as_posix())
        try:
            model=mlflow.pytorch.load_model(f"runs:/{run_id}/mlflow_model",map_location="cpu")
            loaded_from_mlflow=True
        except Exception:
            model=None
    if model is None:
        ckpt=torch.load(paths[0],map_location="cpu",weights_only=True)
        model=CropMLP(ckpt["input_dim"],len(classes)); model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad(): probs=torch.softmax(model(torch.tensor(x,dtype=torch.float32)),dim=1).numpy()[0]
    i=int(np.argmax(probs))
    return {"prediction":classes[i],"confidence":float(probs[i]),"mlflow_run_id":run_id,"loaded_from_mlflow":loaded_from_mlflow}
