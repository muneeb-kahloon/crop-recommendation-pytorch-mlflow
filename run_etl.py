from src.data import run_etl
from src.eda import create_eda
if __name__=="__main__":
    frame,report=run_etl()
    print(report)
    print("EDA:",create_eda(frame)["shape"])
