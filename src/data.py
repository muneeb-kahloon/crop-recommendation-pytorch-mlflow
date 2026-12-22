import json
import pandas as pd\nimport numpy as np
from src.config import RAW_DATA,PROCESSED,REPORTS,FEATURES,TARGET

def load_raw(path=RAW_DATA):
    if not path.exists(): raise FileNotFoundError(f"Dataset not found: {path}")
    df=pd.read_csv(path)
    missing=set(FEATURES+[TARGET])-set(df.columns)
    if missing: raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df

def clean(df):
    df=df[FEATURES+[TARGET]].copy()
    for c in FEATURES:
        if c=="soil_texture":\n            values=df[c].astype("object").str.strip()\n            df[c]=values.where(values.notna() & values.ne(""),np.nan)
        else: df[c]=pd.to_numeric(df[c],errors="coerce")
    df[TARGET]=df[TARGET].astype("string").str.strip()
    return df.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)

def run_etl(path=RAW_DATA):
    raw=load_raw(path); df=clean(raw)
    df.to_csv(PROCESSED/"crop_recommendation_clean.csv",index=False)
    report={"raw_rows":len(raw),"clean_rows":len(df),"features":FEATURES,"target":TARGET,
            "classes":sorted(df[TARGET].dropna().unique().tolist()),
            "missing_after_cleaning":{k:int(v) for k,v in df.isna().sum().items()},
            "task":"multiclass_classification"}
    (REPORTS/"etl_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return df,report

def load_processed():
    p=PROCESSED/"crop_recommendation_clean.csv"
    return pd.read_csv(p) if p.exists() else run_etl()[0]
