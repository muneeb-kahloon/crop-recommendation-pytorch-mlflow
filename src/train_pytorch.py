import json
import joblib
import numpy as np
import torch
import mlflow
import mlflow.pytorch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from src.config import ROOT, ARTIFACTS, REPORTS, FEATURES, TARGET, SEED
from src.data import load_processed, run_etl
from src.preprocessing import build_preprocessor
from src.pytorch_model import CropMLP

def train_pytorch(df=None, epochs=80, batch_size=64, patience=12, learning_rate=0.001, weight_decay=0.0001, run_name=None):
    df = load_processed() if df is None else df
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = df[FEATURES], df[TARGET].astype(str)
    if y.nunique() < 2:
        raise ValueError("At least two crop classes are required for neural-network training.")
    Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=y)
    Xa, Xv, ya, yv = train_test_split(Xtrain, ytrain, test_size=.15, random_state=SEED, stratify=ytrain)
    prep = build_preprocessor()
    xa = prep.fit_transform(Xa).astype(np.float32)
    xv = prep.transform(Xv).astype(np.float32)
    xt = prep.transform(Xtest).astype(np.float32)
    enc = LabelEncoder()
    ya = enc.fit_transform(ya)
    yv = enc.transform(yv)
    yt = enc.transform(ytest)
    def make_loader(a, b, shuffle):
        ds = TensorDataset(torch.tensor(np.asarray(a), dtype=torch.float32), torch.tensor(np.asarray(b), dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, drop_last=bool(shuffle and len(ds)>batch_size))
    train_loader = make_loader(xa, ya, True)
    val_loader = make_loader(xv, yv, False)
    model = CropMLP(xa.shape[1], len(enc.classes_)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait = float("inf"), None, 0
    history = {"train_loss": [], "validation_loss": []}
    mlflow_db = ROOT / "mlflow.db"
    mlflow.set_tracking_uri("sqlite:///" + mlflow_db.as_posix())
    mlflow.set_experiment("AgriVision-PyTorch-Crop-Classifier")
    with mlflow.start_run(run_name=run_name or f"CropMLP-lr{learning_rate}") as active_run:
        mlflow.log_params({
            "architecture":"MLP: input -> 128 -> 64 -> output",
            "input_dim":int(xa.shape[1]), "hidden_layer_1":128, "hidden_layer_2":64,
            "output_dim":int(len(enc.classes_)), "activation":"ReLU",
            "optimizer":"Adam", "learning_rate":float(learning_rate), "weight_decay":float(weight_decay), "loss":"CrossEntropyLoss",
            "dropout_1":0.25, "dropout_2":0.15, "batch_size":int(batch_size),
            "max_epochs":int(epochs), "early_stopping_patience":int(patience),
            "seed":int(SEED), "device":str(device)
        })
        for epoch in range(epochs):
            model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    val_losses.append(loss_fn(model(xb.to(device)), yb.to(device)).item())
            train_loss = float(np.mean(train_losses))
            val_loss = float(np.mean(val_losses))
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(val_loss)
            mlflow.log_metric("train_loss", train_loss, step=epoch + 1)
            mlflow.log_metric("validation_loss", val_loss, step=epoch + 1)
            if val_loss < best:
                best = val_loss
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break
        if best_state is None:
            raise RuntimeError("No valid neural-network checkpoint was produced.")
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred_idx = model(torch.tensor(np.asarray(xt), dtype=torch.float32).to(device)).argmax(1).cpu().numpy()
        pred = enc.inverse_transform(pred_idx)
        labels = enc.classes_.tolist()
        precision, recall, f1, _ = precision_recall_fscore_support(ytest, pred, average="weighted", zero_division=0)
        test_accuracy = float(accuracy_score(ytest, pred))
        report = {
            "task":"multiclass_classification", "device":str(device),
            "epochs_trained":len(history["train_loss"]), "best_validation_loss":float(best), "learning_rate":float(learning_rate), "weight_decay":float(weight_decay), "test_accuracy":test_accuracy,
            "precision_weighted":float(precision), "recall_weighted":float(recall), "f1_weighted":float(f1),
            "classification_report":classification_report(ytest, pred, output_dict=True, zero_division=0),
            "classes":labels, "confusion_matrix":confusion_matrix(ytest, pred, labels=labels).tolist(),
            "history":history, "input_dim":int(xa.shape[1]), "hidden_layers":[128,64],
            "output_dim":int(len(labels)), "mlflow_run_id":active_run.info.run_id,
            "mlflow_experiment":"AgriVision-PyTorch-Crop-Classifier"
        }
        checkpoint = ARTIFACTS / "pytorch_crop_model.pt"
        torch.save({"state_dict":model.cpu().state_dict(), "input_dim":int(xa.shape[1]), "classes":labels}, checkpoint)
        joblib.dump(prep, ARTIFACTS / "pytorch_preprocessor.joblib")
        (ARTIFACTS / "pytorch_classes.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
        evaluation_path = REPORTS / "pytorch_evaluation.json"
        evaluation_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8,5))
        ax.plot(history["train_loss"], label="Train")
        ax.plot(history["validation_loss"], label="Validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy"); ax.legend()
        fig.tight_layout()
        curve_path = REPORTS / "pytorch_loss_curve.png"
        fig.savefig(curve_path, dpi=140)
        plt.close(fig)
        mlflow.log_metric("best_validation_loss", float(best))
        mlflow.log_metrics({"test_accuracy":test_accuracy, "precision_weighted":float(precision),
                            "recall_weighted":float(recall), "f1_weighted":float(f1),
                            "epochs_trained":float(len(history["train_loss"]))})
        mlflow.log_artifact(str(checkpoint), artifact_path="checkpoint")
        mlflow.pytorch.log_model(model, artifact_path="mlflow_model")
        mlflow.log_artifact(str(evaluation_path), artifact_path="evaluation")
        mlflow.log_artifact(str(curve_path), artifact_path="evaluation")
    return report

if __name__ == "__main__":
    run_etl()
    print(train_pytorch()["test_accuracy"])


def tune_pytorch(df=None, epochs=40, batch_size=64, patience=10):
    """Run a small, reproducible two-trial learning-rate search and retain the best checkpoint."""
    import shutil
    from src.config import ARTIFACTS, REPORTS
    df = load_processed() if df is None else df
    trials = []
    best_loss = float("inf")
    best_files = {}
    files = {
        "pytorch_crop_model.pt": ARTIFACTS / "pytorch_crop_model.pt",
        "pytorch_preprocessor.joblib": ARTIFACTS / "pytorch_preprocessor.joblib",
        "pytorch_classes.json": ARTIFACTS / "pytorch_classes.json",
        "pytorch_evaluation.json": REPORTS / "pytorch_evaluation.json",
        "pytorch_loss_curve.png": REPORTS / "pytorch_loss_curve.png",
    }
    for lr in (0.001, 0.003):
        result = train_pytorch(
            df=df, epochs=epochs, batch_size=batch_size, patience=patience,
            learning_rate=lr, weight_decay=0.0001, run_name=f"CropMLP-lr-{lr}"
        )
        trials.append({
            "learning_rate": lr,
            "weight_decay": 0.0001,
            "validation_loss": result["best_validation_loss"],
            "test_accuracy": result["test_accuracy"],
            "f1_weighted": result["f1_weighted"],
            "mlflow_run_id": result["mlflow_run_id"],
        })
        if result["best_validation_loss"] < best_loss:
            best_loss = result["best_validation_loss"]
            best_files = {}
            for name, path in files.items():
                if path.exists():
                    backup = ARTIFACTS / f"tuning_best_{name}"
                    shutil.copy2(path, backup)
                    best_files[name] = backup
    for name, backup in best_files.items():
        shutil.copy2(backup, files[name])
    best_report = json.loads(files["pytorch_evaluation.json"].read_text(encoding="utf-8"))
    best_report["tuning_trials"] = trials
    best_report["tuning_runs"] = len(trials)
    best_report["best_hyperparameters"] = {
        "learning_rate": best_report["learning_rate"],
        "weight_decay": best_report["weight_decay"],
        "batch_size": int(batch_size),
    }
    files["pytorch_evaluation.json"].write_text(json.dumps(best_report, indent=2), encoding="utf-8")
    return best_report
