from src.data import load_raw,clean
from src.config import FEATURES,TARGET

def test_dataset_schema_and_classes():
    df=clean(load_raw())
    assert set(FEATURES+[TARGET]).issubset(df.columns)
    assert len(df)>0
    assert df[TARGET].nunique()==7

def test_clean_removes_duplicates():
    df=clean(load_raw().head(10))
    assert not df.duplicated().any()
