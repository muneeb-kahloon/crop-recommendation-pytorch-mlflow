"""Repository CSV ETL and structured EDA dashboard."""
import pandas as pd
import streamlit as st
from pydantic import ValidationError
from api.main import CropRecord
from api_client import run_csv_pipeline_via_api


def render_eda_dashboard():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F172A,#1E293B);padding:1.8rem;border-radius:16px;color:white;margin-bottom:1.2rem">
      <h1 style="color:white;margin:0">📊 ETL + Structured EDA</h1>
      <p style="color:#CBD5E1;margin:.4rem 0 0">GitHub CSV · FastAPI · Pydantic · pandas · CSV reload · Exploratory analysis</p>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Tabular source: database/crop_recommendation.csv. PlantVillage image processing is a separate workflow.")

    with st.expander("API endpoint, query parameters and Pydantic validation"):
        st.code("POST /api/pipeline/run?drop_duplicates=true&fill_numeric_missing=true&include_records=true")
        st.write("The API key is sent in the X-API-Key header. HTTP 200 means success; 401 means an invalid key; 422 means invalid data; 500 means a server-side error.")
        st.code(
            "class CropRecord(BaseModel):\n"
            "    N: float = Field(ge=0)\n"
            "    humidity: float = Field(ge=0, le=100)\n"
            "    ph: float = Field(ge=0, le=14)\n"
            "    label: str = Field(min_length=1)",
            language="python",
        )
        invalid = {"N":80,"P":40,"K":30,"temperature":25,"humidity":70,"ph":15,"rainfall":120,"soil_texture":"Loam","label":"Rice"}
        try:
            CropRecord.model_validate(invalid)
            st.error("Invalid demonstration record was unexpectedly accepted.")
        except ValidationError:
            st.warning("Rejected demonstration record: pH = 15 violates the allowed range 0–14.")

    if st.button("🚀 Run Pipeline", type="primary", key="repository_csv_pipeline"):
        try:
            with st.spinner("Reading the committed CSV, validating, cleaning, saving and reloading..."):
                frame, metadata = run_csv_pipeline_via_api()
            st.session_state["crop_pipeline_df"] = frame
            st.session_state["crop_pipeline_metadata"] = metadata
            st.session_state.pop("crop_pipeline_error", None)
            st.success("Pipeline completed and the saved CSV was reloaded successfully.")
        except Exception as exc:
            st.session_state.pop("crop_pipeline_df", None)
            st.session_state["crop_pipeline_error"] = f"{type(exc).__name__}: {exc}"
            st.error("CSV pipeline failed: " + st.session_state["crop_pipeline_error"])

    if st.session_state.get("crop_pipeline_error"):
        st.warning("Previous pipeline error: " + st.session_state["crop_pipeline_error"])

    frame = st.session_state.get("crop_pipeline_df")
    metadata = st.session_state.get("crop_pipeline_metadata")
    if frame is None or metadata is None:
        st.info("Click Run Pipeline. The application reads the CSV already committed in GitHub; no file upload is required.")
        return

    if metadata.get("api_warning"):
        st.warning("FastAPI connection note: " + str(metadata["api_warning"]) + " The same repository ETL ran locally inside Streamlit as a fallback.")
    stats = st.columns(4)
    stats[0].metric("Source rows", f'{metadata.get("raw_rows", 0):,}')
    stats[1].metric("Clean rows", f'{metadata.get("clean_rows", len(frame)):,}')
    stats[2].metric("Duplicates removed", f'{metadata.get("duplicates_removed", 0):,}')
    stats[3].metric("Crop classes", len(metadata.get("classes", [])))
    st.caption(
        f'Mode: {metadata.get("api_transport", "FastAPI")} · Saved: {metadata.get("saved_csv", "not reported")} · '
        f'index=False · reload verified: {metadata.get("reload_verified", False)}. '
        "Each run overwrites the processed CSV rather than appending, so reruns do not add duplicate rows."
    )
    st.dataframe(frame.head(50), use_container_width=True)
    st.download_button("Download cleaned CSV", frame.to_csv(index=False), "crop_recommendation_clean.csv", "text/csv")
    st.subheader("Cleaning audit")
    st.write("Rows removed because target label was missing:", max(0, metadata.get("rows_removed", 0) - metadata.get("duplicates_removed", 0)))
    audit = pd.DataFrame({
        "Data type": frame.dtypes.astype(str),
        "Missing after cleaning": frame.isna().sum(),
    })
    st.dataframe(audit, use_container_width=True)

    st.subheader("Structured EDA")
    left, right = st.columns(2)
    with left:
        st.write("Crop class distribution")
        st.bar_chart(frame["label"].value_counts().rename_axis("Crop").to_frame("Records"))
    with right:
        st.write("Numeric feature correlation")
        st.dataframe(frame.select_dtypes(include="number").corr().round(2), use_container_width=True)
    st.write("Feature summary")
    st.dataframe(frame.describe(include="all").transpose(), use_container_width=True)

    st.subheader("Ask a new EDA question")
    question = st.selectbox("Choose a question", [
        "Which crop has the most records?",
        "What is the average temperature?",
        "Which numeric feature has the highest average?",
        "What is the average pH for each crop?",
    ], key="eda_live_question")
    if question == "Which crop has the most records?":
        counts = frame["label"].value_counts()
        st.success(f"{counts.index[0]} has the most records ({int(counts.iloc[0])}).")
    elif question == "What is the average temperature?":
        st.success(f'Average temperature: {frame["temperature"].mean():.2f} °C')
    elif question == "Which numeric feature has the highest average?":
        means = frame.select_dtypes(include="number").mean().sort_values(ascending=False)
        st.success(f"{means.index[0]} has the largest numeric mean ({means.iloc[0]:.2f}).")
    else:
        st.dataframe(frame.groupby("label")["ph"].mean().sort_values(ascending=False).rename("Average pH").to_frame(), use_container_width=True)
