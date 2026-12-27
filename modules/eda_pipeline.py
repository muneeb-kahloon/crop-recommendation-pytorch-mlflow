import pandas as pd
import streamlit as st
from api_client import run_csv_pipeline_via_api

def render_eda_dashboard():
    st.subheader("Phase 1 — Repository CSV ETL and EDA")
    st.caption("The tabular workflow uses database/crop_recommendation.csv. PlantVillage image ETL is a separate optional image workflow.")
    with st.expander("FastAPI endpoint"):
        st.code("POST /api/pipeline/run?drop_duplicates=true&fill_numeric_missing=true&include_records=true")
    if st.button("🚀 Run CSV ETL + EDA",type="primary",key="phase3_csv_eda"):
        try:
            with st.spinner("Calling the mounted FastAPI endpoint..."):
                df,meta=run_csv_pipeline_via_api()
            st.session_state["phase3_clean_df"]=df
            st.session_state["phase3_etl_meta"]=meta
            st.success("CSV extracted, validated, cleaned, saved and reloaded.")
        except Exception as exc: st.error(f"ETL failed: {exc}")
    df=st.session_state.get("phase3_clean_df"); meta=st.session_state.get("phase3_etl_meta")
    if df is None: st.info("Run the CSV ETL to display the cleaned dataset and EDA."); return
    a,b,c=st.columns(3); a.metric("Raw rows",meta["raw_rows"]); b.metric("Clean rows",meta["clean_rows"]); c.metric("Classes",len(meta["classes"]))
    st.caption(f'Saved: {meta["saved_csv"]} · index=False · reload verified')
    st.dataframe(df.head(40),use_container_width=True)
    st.subheader("Crop class counts"); st.bar_chart(df["label"].value_counts())
    st.subheader("Feature correlation"); st.dataframe(df.select_dtypes(include="number").corr().round(2),use_container_width=True)
    st.subheader("Missing values"); st.dataframe(df.isna().sum().rename("Missing").to_frame())
    st.subheader("Ask a new EDA question")
    q=st.selectbox("Question",["Most frequent crop","Average temperature","Average pH by crop"],key="phase3_eda_q")
    if q=="Most frequent crop":
        v=df.label.value_counts(); st.success(f"{v.index[0]}: {v.iloc[0]} records")
    elif q=="Average temperature": st.success(f'Average temperature: {df.temperature.mean():.2f} °C')
    else: st.dataframe(df.groupby("label").ph.mean().sort_values(ascending=False).to_frame("Average pH"))
