from src.data import load_raw,clean,run_etl
from src.config import FEATURES,TARGET
from src.train_sklearn import train_models
from src.train_pytorch import train_pytorch
from src.predict import predict_sklearn,predict_pytorch

def test_dataset_schema_and_classes():
    df=clean(load_raw())
    assert set(FEATURES+[TARGET]).issubset(df.columns)
    assert len(df)>0
    assert df[TARGET].nunique()==7

def test_clean_removes_duplicates():
    df=clean(load_raw().head(10))
    assert not df.duplicated().any()

def test_models_train_save_load_and_predict():
    frame,_=run_etl()
    ml=train_models(frame)
    assert ml["best_model"] in {"Random Forest","Extra Trees","Gradient Boosting","Logistic Regression"}
    dl=train_pytorch(frame,epochs=3,batch_size=128,patience=2)
    assert 0<=dl["test_accuracy"]<=1
    sample=frame.iloc[0][FEATURES].to_dict()
    assert predict_sklearn(sample)["prediction"] in set(frame[TARGET])
    assert predict_pytorch(sample)["prediction"] in set(frame[TARGET])
