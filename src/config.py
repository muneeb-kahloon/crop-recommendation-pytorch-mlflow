from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW_DATA=ROOT/"data/raw/crop_recommendation.csv"
PROCESSED=ROOT/"data/processed"
ARTIFACTS=ROOT/"artifacts"
REPORTS=ROOT/"reports"
SEED=42
TARGET="label"
NUMERIC=["N","P","K","temperature","humidity","ph","rainfall"]
CATEGORICAL=["soil_texture"]
FEATURES=NUMERIC+CATEGORICAL
for p in (PROCESSED,ARTIFACTS,REPORTS): p.mkdir(parents=True,exist_ok=True)
