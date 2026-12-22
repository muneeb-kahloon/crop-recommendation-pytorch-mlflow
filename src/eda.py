import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import REPORTS,FEATURES,TARGET
from src.data import load_processed,run_etl

def create_eda(df=None):
    df=load_processed() if df is None else df
    summary={"shape":list(df.shape),"dtypes":{k:str(v) for k,v in df.dtypes.items()},
      "describe":json.loads(df[FEATURES].describe(include="all").to_json()),
      "class_counts":{str(k):int(v) for k,v in df[TARGET].value_counts().items()},
      "missing":{k:int(v) for k,v in df.isna().sum().items()},
      "correlations":json.loads(df.select_dtypes("number").corr().to_json())}
    (REPORTS/"eda_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(9,5)); df[TARGET].value_counts().sort_values().plot.barh(ax=ax)
    ax.set_title("Crop class distribution"); ax.set_xlabel("Samples")
    fig.tight_layout(); fig.savefig(REPORTS/"class_distribution.png",dpi=140); plt.close(fig)
    num=df.select_dtypes("number")
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(num.corr(),vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(num.columns)),num.columns,rotation=45,ha="right")
    ax.set_yticks(range(len(num.columns)),num.columns); fig.colorbar(im,ax=ax)
    fig.tight_layout(); fig.savefig(REPORTS/"correlation_heatmap.png",dpi=140); plt.close(fig)
    return summary
