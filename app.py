import json
import pandas as pd
import streamlit as st
from src.config import RAW_DATA,PROCESSED,REPORTS
from src.data import run_etl,load_processed
from src.eda import create_eda
from src.train_sklearn import train_models
from src.train_pytorch import train_pytorch
from src.predict import predict_sklearn,predict_pytorch

st.set_page_config(page_title="AgriVision Crop Intelligence",page_icon="🌱",layout="wide")
st.markdown("""<style>.block-container{max-width:1250px;padding-top:1.5rem}
.hero{padding:25px;border-radius:18px;background:linear-gradient(120deg,#123b2b,#18734c);color:white}
.hero h1{color:white;margin:0}.hero p{color:#d8f5e5;margin:6px 0 0}
[data-testid="stMetric"]{background:white;padding:14px;border:1px solid #e5eee8;border-radius:12px}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🌱 AgriVision Crop Intelligence</h1><p>Integrated ETL · EDA · Scikit-learn · PyTorch Deep Learning</p></div>',unsafe_allow_html=True)
with st.sidebar:
    st.title("Workspace")
    page=st.radio("Navigate",["Overview","Data & ETL","Exploratory Analysis","Scikit-learn","PyTorch","Prediction Studio","Model Comparison"])
    st.caption("Task detected: seven-class crop recommendation.")

def report(name):
    p=REPORTS/name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

if page=="Overview":
    st.subheader("One connected machine-learning workflow")
    a,b,c=st.columns(3); a.metric("Phases","3"); b.metric("Input features","8"); c.metric("Crop classes","7")
    st.write("The source CSV target is a crop category. Models therefore recommend a crop (multiclass classification); they do not predict numeric yield.")
    st.write("Raw dataset → cleaning and preprocessing → EDA → Scikit-learn and PyTorch training → manual predictions.")
    st.info("The source repository also contains image disease-detection code, but its PlantVillage training directory is not tracked in the source tree. The image classifier is therefore not claimed as a working integrated feature here.")
elif page=="Data & ETL":
    st.subheader("Phase 1 · Data extraction, cleaning and loading")
    st.caption(f"Source: {RAW_DATA}")
    if st.button("Run ETL",type="primary"):
        try:
            df,meta=run_etl(); st.success(f"Saved {len(df):,} cleaned rows."); st.json(meta)
        except Exception as e: st.error(str(e))
    try:
        df=load_processed(); st.metric("Processed rows",f"{len(df):,}")
        st.dataframe(df.head(30),use_container_width=True)
        st.download_button("Download processed CSV",df.to_csv(index=False),"crop_recommendation_clean.csv","text/csv")
    except Exception as e: st.warning(str(e))
elif page=="Exploratory Analysis":
    st.subheader("Phase 1 · EDA and visualizations")
    if st.button("Generate EDA reports and graphs"):
        try:
            df,_=run_etl(); summary=create_eda(df); st.success("EDA reports created."); st.json({"shape":summary["shape"],"class_counts":summary["class_counts"]})
        except Exception as e: st.error(str(e))
    summary=report("eda_summary.json")
    if summary:
        a,b=st.columns(2); a.metric("Rows",summary["shape"][0]); b.metric("Columns",summary["shape"][1])
        st.write("Crop label distribution"); st.json(summary["class_counts"])
        for filename in ["class_distribution.png","correlation_heatmap.png"]:
            p=REPORTS/filename
            if p.exists(): st.image(str(p),caption=filename)
    else: st.info("Generate the EDA report to view graphs.")
elif page=="Scikit-learn":
    st.subheader("Phase 2 · Traditional machine learning")
    st.write("Random Forest, Extra Trees, Gradient Boosting and Logistic Regression. Preprocessing is fitted on training data only.")
    if st.button("Train and evaluate Scikit-learn models",type="primary"):
        try:
            with st.spinner("Training models..."):
                run_etl(); result=train_models()
            st.success("Training complete. Best model: "+result["best_model"]); st.json(result["metrics"])
        except Exception as e: st.error(str(e))
    result=report("sklearn_evaluation.json")
    if result:
        st.metric("Best model",result["best_model"]); st.dataframe(pd.DataFrame(result["metrics"]),use_container_width=True)
        for filename in ["sklearn_comparison.png","sklearn_confusion_matrix.png"]:
            p=REPORTS/filename
            if p.exists(): st.image(str(p),caption=filename)
elif page=="PyTorch":
    st.subheader("Phase 3 · Deep learning neural network")
    epochs=st.slider("Maximum epochs",10,200,80,10); batch=st.selectbox("Batch size",[16,32,64,128],index=2)
    st.write("MLP with ReLU, BatchNorm, Dropout, Adam, CrossEntropyLoss, DataLoader, early stopping and automatic GPU/CPU selection.")
    if st.button("Train PyTorch network",type="primary"):
        try:
            with st.spinner("Training neural network..."):
                run_etl(); result=train_pytorch(epochs=epochs,batch_size=batch)
            st.success("Training complete on "+result["device"]); st.json({k:v for k,v in result.items() if k not in ("history","classification_report","confusion_matrix")})
        except Exception as e: st.error(str(e))
    result=report("pytorch_evaluation.json")
    if result:
        a,b,c=st.columns(3); a.metric("Test accuracy",f'{result["test_accuracy"]:.1%}'); b.metric("Weighted F1",f'{result["f1_weighted"]:.1%}'); c.metric("Epochs",result["epochs_trained"])
        p=REPORTS/"pytorch_loss_curve.png"
        if p.exists(): st.image(str(p),caption="Training and validation loss")
elif page=="Prediction Studio":
    st.subheader("Manual crop recommendation")
    with st.form("crop_inputs"):
        cols=st.columns(4); vals={}
        specs=[("N","Nitrogen",85),("P","Phosphorus",45),("K","Potassium",40),("temperature","Temperature °C",24),("humidity","Humidity %",72),("ph","Soil pH",6.4),("rainfall","Rainfall mm",120)]
        for i,(key,label,default) in enumerate(specs):
            with cols[i%4]: vals[key]=st.number_input(label,value=float(default),min_value=0.0)
        with cols[3]: vals["soil_texture"]=st.selectbox("Soil texture",["Loam","Sandy Loam","Clay Loam","Silt Loam","Sandy","Heavy Clay"])
        submit=st.form_submit_button("Predict with both models",type="primary")
    if submit:
        results=[]
        for label,fn in [("Scikit-learn",predict_sklearn),("PyTorch",predict_pytorch)]:
            try:
                r=fn(vals); results.append({"Model":label,"Recommended crop":r["prediction"],"Confidence":r["confidence"]})
            except Exception as e: st.warning(label+": "+str(e))
        if results:
            st.dataframe(pd.DataFrame(results),use_container_width=True)
            if len(results)==2:
                if results[0]["Recommended crop"]==results[1]["Recommended crop"]: st.success("Both models recommend "+results[0]["Recommended crop"]+".")
                else: st.warning("The models disagree. Compare their validation reports before using the result.")
elif page=="Model Comparison":
    st.subheader("Held-out model evaluation")
    ml=report("sklearn_evaluation.json"); dl=report("pytorch_evaluation.json"); rows=[]
    if ml:
        best=next(x for x in ml["metrics"] if x["model"]==ml["best_model"])
        rows.append({"Model":"Scikit-learn · "+ml["best_model"],"Accuracy":best["accuracy"],"Weighted F1":best["f1_weighted"]})
    if dl: rows.append({"Model":"PyTorch neural network","Accuracy":dl["test_accuracy"],"Weighted F1":dl["f1_weighted"]})
    if rows: st.dataframe(pd.DataFrame(rows),use_container_width=True)
    else: st.info("Train both model families to see measured comparison results.")
    st.caption("Scores are calculated from held-out data; no results are hard-coded.")
