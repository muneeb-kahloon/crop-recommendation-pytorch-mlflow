import json,joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
from src.config import ARTIFACTS,REPORTS,FEATURES,TARGET,SEED
from src.data import load_processed,run_etl
from src.preprocessing import build_preprocessor

def train_models(df=None):
    df=load_processed() if df is None else df
    X,y=df[FEATURES],df[TARGET].astype(str)
    if y.nunique()<2: raise ValueError("Need at least two target classes.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    models={"Random Forest":RandomForestClassifier(n_estimators=250,class_weight="balanced",random_state=SEED,n_jobs=-1),
      "Extra Trees":ExtraTreesClassifier(n_estimators=250,class_weight="balanced",random_state=SEED,n_jobs=-1),
      "Gradient Boosting":GradientBoostingClassifier(random_state=SEED),
      "Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced")}
    rows=[]; fitted={}
    for name,est in models.items():
        pipe=Pipeline([("preprocessor",build_preprocessor()),("model",est)])
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        p,r,f,_=precision_recall_fscore_support(yte,pred,average="weighted",zero_division=0)
        rows.append({"model":name,"accuracy":float(accuracy_score(yte,pred)),"precision_weighted":float(p),"recall_weighted":float(r),"f1_weighted":float(f)})
        fitted[name]=pipe
    scores=pd.DataFrame(rows).sort_values("f1_weighted",ascending=False)
    best=str(scores.iloc[0]["model"]); pipe=fitted[best]; pred=pipe.predict(Xte); labels=sorted(y.unique())
    report={"task":"multiclass_classification","target":TARGET,"features":FEATURES,"best_model":best,"test_rows":len(yte),
      "metrics":scores.to_dict("records"),"classification_report":classification_report(yte,pred,output_dict=True,zero_division=0),
      "classes":labels,"confusion_matrix":confusion_matrix(yte,pred,labels=labels).tolist()}
    joblib.dump(pipe,ARTIFACTS/"sklearn_best_pipeline.joblib")
    scores.to_csv(REPORTS/"sklearn_model_comparison.csv",index=False)
    (REPORTS/"sklearn_evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(9,5)); scores.set_index("model")[["accuracy","precision_weighted","recall_weighted","f1_weighted"]].plot.bar(ax=ax)
    ax.set_ylim(0,1.05); ax.set_ylabel("Score"); fig.tight_layout(); fig.savefig(REPORTS/"sklearn_comparison.png",dpi=140); plt.close(fig)
    cm=confusion_matrix(yte,pred,labels=labels)
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(labels)),labels,rotation=45,ha="right"); ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); fig.colorbar(im,ax=ax); fig.tight_layout()
    fig.savefig(REPORTS/"sklearn_confusion_matrix.png",dpi=140); plt.close(fig)
    return report

if __name__=="__main__":
    run_etl(); result=train_models(); print("Best model:",result["best_model"])
