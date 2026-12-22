import json,joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
from src.config import ARTIFACTS,REPORTS,FEATURES,TARGET,SEED
from src.data import load_processed,run_etl
from src.preprocessing import build_preprocessor
from src.pytorch_model import CropMLP

def train_pytorch(df=None,epochs=80,batch_size=64,patience=12):
    df=load_processed() if df is None else df
    torch.manual_seed(SEED); np.random.seed(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X,y=df[FEATURES],df[TARGET].astype(str)
    Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    Xa,Xv,ya,yv=train_test_split(Xtrain,ytrain,test_size=.15,random_state=SEED,stratify=ytrain)
    prep=build_preprocessor(); xa=prep.fit_transform(Xa).astype(np.float32); xv=prep.transform(Xv).astype(np.float32); xt=prep.transform(Xtest).astype(np.float32)
    enc=LabelEncoder(); ya=enc.fit_transform(ya); yv=enc.transform(yv); yt=enc.transform(ytest)
    def make_loader(a,b,shuffle):
        ds=TensorDataset(torch.tensor(np.asarray(a),dtype=torch.float32),torch.tensor(np.asarray(b),dtype=torch.long))
        return DataLoader(ds,batch_size=batch_size,shuffle=shuffle,num_workers=0,drop_last=bool(shuffle and len(ds)>batch_size))
    train_loader=make_loader(xa,ya,True); val_loader=make_loader(xv,yv,False)
    model=CropMLP(xa.shape[1],len(enc.classes_)).to(device); optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss()
    best=float("inf"); best_state=None; wait=0; history={"train_loss":[],"validation_loss":[]}
    for epoch in range(epochs):
        model.train(); tl=[]
        for xb,yb in train_loader:
            xb,yb=xb.to(device),yb.to(device); optimizer.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); optimizer.step(); tl.append(loss.item())
        model.eval(); vl=[]
        with torch.no_grad():
            for xb,yb in val_loader: vl.append(loss_fn(model(xb.to(device)),yb.to(device)).item())
        tr=float(np.mean(tl)); va=float(np.mean(vl)); history["train_loss"].append(tr); history["validation_loss"].append(va)
        if va<best:
            best=va; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=patience: break
    if best_state is None: raise RuntimeError("No valid checkpoint was produced.")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad(): pred_idx=model(torch.tensor(np.asarray(xt),dtype=torch.float32).to(device)).argmax(1).cpu().numpy()
    pred=enc.inverse_transform(pred_idx); labels=enc.classes_.tolist()
    p,r,f,_=precision_recall_fscore_support(ytest,pred,average="weighted",zero_division=0)
    report={"task":"multiclass_classification","device":str(device),"epochs_trained":len(history["train_loss"]),
      "test_accuracy":float(accuracy_score(ytest,pred)),"precision_weighted":float(p),"recall_weighted":float(r),"f1_weighted":float(f),
      "classification_report":classification_report(ytest,pred,output_dict=True,zero_division=0),
      "classes":labels,"confusion_matrix":confusion_matrix(ytest,pred,labels=labels).tolist(),"history":history}
    torch.save({"state_dict":model.cpu().state_dict(),"input_dim":int(xa.shape[1]),"classes":labels},ARTIFACTS/"pytorch_crop_model.pt")
    joblib.dump(prep,ARTIFACTS/"pytorch_preprocessor.joblib")
    (ARTIFACTS/"pytorch_classes.json").write_text(json.dumps(labels,indent=2),encoding="utf-8")
    (REPORTS/"pytorch_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(history["train_loss"],label="Train"); ax.plot(history["validation_loss"],label="Validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy"); ax.legend(); fig.tight_layout()
    fig.savefig(REPORTS/"pytorch_loss_curve.png",dpi=140); plt.close(fig)
    return report

if __name__=="__main__":
    run_etl(); print(train_pytorch()["test_accuracy"])
