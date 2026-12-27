import json
import pandas as pd
import streamlit as st

from src.config import ROOT, RAW_DATA, PROCESSED, REPORTS
from src.data import load_processed
from src.eda import create_eda
from src.train_sklearn import train_models
from src.train_pytorch import tune_pytorch
import mlflow
from src.predict import predict_sklearn, predict_pytorch
from api_client import run_csv_pipeline_via_api

st.set_page_config(page_title="AgriVision AI | Phase 3 Deep Learning", page_icon="🌱", layout="wide")
st.markdown("""
    <div class="hero-light">
        <h1>🌱 AgriVision AI — Enterprise Smart Agriculture Suite</h1>
        <p>Integrated agricultural intelligence · Dataset ETL · EDA · Machine Learning · Deep Learning</p>
    </div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("""
        <div class="brand-wrap">
            <div>
                <div class="brand-title">AgriVision <span class="brand-pill">AI</span></div>
                <div class="brand-tag">Enterprise Smart<br>Agriculture Platform</div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    nav_items = [
        "📊  Dashboard Overview",
        "🤖  AI Farming Assistant",
        "🌿  Crop Disease Detection",
        "🧪  Soil pH & Health Analysis",
        "💊  Fertilizer Recommendations",
        "🌤️  Climate & Weather Advice",
        "🌾  Crop Suitability Guidance",
        "ℹ️  About Project",
        "📊  EDA & Data Pipeline",
        "🧹  Phase 1 Dataset ETL",
        "🖼️  PlantVillage Image ETL",
        "🧠  Phase 2 Model Training & Prediction",
        "🧠  Phase 2 MobileNetV2",
        "🔬  Phase 3 Deep Learning & MLflow",
        "🎯  Prediction Studio",
        "📈  Model Comparison",
    ]
    NAV_TO_PAGE = {
        nav_items[0]:"Overview",
        nav_items[1]:"Phase 1 · AI Farming Assistant",
        nav_items[2]:"Phase 1 · Disease Detection",
        nav_items[3]:"Phase 1 · Soil Health",
        nav_items[4]:"Phase 1 · Fertilizer Recommendations",
        nav_items[5]:"Phase 1 · Weather Advisory",
        nav_items[6]:"Phase 1 · Crop Suitability",
        nav_items[7]:"Overview",
        nav_items[8]:"Exploratory Analysis",
        nav_items[9]:"Data & ETL",
        nav_items[10]:"Phase 1 · PlantVillage ETL",
        nav_items[11]:"Phase 2 · Scikit-learn",
        nav_items[12]:"Phase 2 · MobileNetV2",
        nav_items[13]:"Phase 3 · PyTorch + MLflow",
        nav_items[14]:"Prediction Studio",
        nav_items[15]:"Model Comparison",
    }
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = nav_items[0]
    st.markdown('<div class="nav-heading">Main Menu</div>', unsafe_allow_html=True)
    for i, item in enumerate(nav_items):
        active = st.session_state.nav_page == item
        if st.button(item, key=f"phase3_nav_{i}", use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.nav_page = item
            st.rerun()
    navigation = st.session_state.nav_page
    page = NAV_TO_PAGE[navigation]
    st.markdown("---")
    st.markdown("""
        <div style="background-color:#F1F5F9;border:1px solid #CBD5E1;padding:.85rem;border-radius:12px;color:#334155;font-size:.85rem;line-height:1.7;">
            <span class="status-dot"></span><b>System Status:</b> Ready<br>
            <b>Model Core:</b> PyTorch + MLflow
        </div>
    """, unsafe_allow_html=True)

nav_key = navigation.strip()


def report(name):
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

def run_api_etl():
    """Request CSV extraction/cleaning from FastAPI, then persist its response for local model training."""
    df, metadata = run_csv_pipeline_via_api()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "crop_recommendation_clean.csv", index=False)
    # Generate EDA from the exact cleaned frame returned by the pipeline.
    from src.eda import create_eda
    eda_summary = create_eda(df)
    metadata["eda_generated"] = True
    metadata["eda_shape"] = eda_summary["shape"]
    (REPORTS / "etl_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return df, metadata

def show_image_etl():
    from modules.plantvillage_pipeline import extract_dataset_zip, locate_raw_dataset, run_etl_and_eda, PROCESSED_ROOT
    st.subheader("Phase 1 — PlantVillage dataset extraction, cleaning and EDA")
    st.write("Upload a ZIP containing one folder per leaf-image class, or place the extracted dataset under data/raw/PlantVillage/<class_name>/<images>.")
    uploaded = st.file_uploader("PlantVillage dataset ZIP", type=["zip"], key="plantvillage_zip")
    source = None
    if uploaded is not None and st.button("Extract ZIP and run Phase 1 ETL", type="primary"):
        try:
            with st.spinner("Extracting and validating leaf images..."):
                source = extract_dataset_zip(uploaded)
                result = run_etl_and_eda(source)
            st.session_state["plantvillage_etl_report"] = result
            st.success("Phase 1 image ETL completed.")
        except Exception as exc:
            st.error(f"ETL failed: {exc}")
    elif st.button("Run ETL from local data/raw folder"):
        try:
            with st.spinner("Finding and cleaning the PlantVillage dataset..."):
                result = run_etl_and_eda(locate_raw_dataset())
            st.session_state["plantvillage_etl_report"] = result
            st.success("Phase 1 image ETL completed.")
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get("plantvillage_etl_report")
    report_path = Path("database/etl_eda_report.json")
    if result is None and report_path.exists():
        result = json.loads(report_path.read_text(encoding="utf-8"))
    if result:
        a,b,c = st.columns(3)
        a.metric("Valid images", f'{result["valid_images"]:,}')
        b.metric("Classes", result["classes"])
        c.metric("Corrupted images skipped", result["corrupted_images"])
        csv_path = PROCESSED_ROOT / "class_distribution.csv"
        if csv_path.exists():
            dist = pd.read_csv(csv_path)
            st.bar_chart(dist.set_index("Class_Name")["Image_Count"])
            st.dataframe(dist, use_container_width=True)
            st.download_button("Download image class distribution", dist.to_csv(index=False), "plantvillage_class_distribution.csv", "text/csv")
    else:
        st.info("No PlantVillage dataset has been processed in this session yet.")
    with st.expander("How the image ETL works"):
        st.markdown("1. Extract the ZIP safely. 2. Find class folders. 3. Verify image readability. 4. Skip corrupted files. 5. Convert valid images to RGB JPEG. 6. Save cleaned images under data/processed/PlantVillage and generate a class-distribution CSV.")
        st.caption("The dataset is not bundled in GitHub. Upload your own dataset. The uploader has a per-file limit set by Streamlit Cloud.")

def show_disease_detection():
    st.subheader("Phase 1 — Original crop disease detection")
    st.write("Upload a clear leaf photograph. The original Phase 1 classifier is downloaded from the Phase 1 repository on first use and checked against its expected Git object hash.")
    uploaded = st.file_uploader("Leaf image", type=["jpg","jpeg","png","webp"], key="disease_image")
    if uploaded and st.button("Analyze leaf image", type="primary"):
        try:
            from modules.disease_detection import predict_crop_disease
            from PIL import Image
            uploaded.seek(0)
            leaf_image = Image.open(uploaded).convert("RGB")
            with st.spinner("Loading the original disease model and analyzing the image..."):
                result = predict_crop_disease(leaf_image)
            if result.get("is_non_plant"):
                st.warning(result["warning_message"])
            else:
                st.success(result["full_disease_name"])
                st.metric("Model confidence", f'{result["confidence"]:.2f}%')
                if result.get("is_uncertain"):
                    st.warning("The model is uncertain. Please seek confirmation from a qualified crop specialist.")
                st.write("**Crop:**", result["crop"])
                st.write("**Condition:**", result["condition"])
                st.write("**Symptoms:**", result["symptoms"])
                st.write("**Possible cause:**", result["cause"])
                st.write("**Management information:**", result["treatment"])
        except Exception as exc:
            st.error(f"Disease analysis failed: {exc}")

def show_farming_tools(tool_choice=None):
    st.subheader("Phase 1 — " + (tool_choice or "Smart farming assistant and agronomic tools"))
    available_tools = ["AI Farming Assistant","Soil & Fertilizer Guidance","Crop Suitability","Weather Advisory"]
    tool = tool_choice if tool_choice in available_tools else st.radio(
        "Choose a tool", available_tools, horizontal=True, key="farming_tool_selector"
    )
    if tool == "AI Farming Assistant":
        query = st.text_input("Ask an agriculture question")
        if st.button("Get guidance") and query.strip():
            from modules.smart_assistant import process_assistant_query
            st.json(process_assistant_query(query))
            st.caption("This assistant uses predefined topic routing; it is not a generative AI chatbot.")
    elif tool == "Soil & Fertilizer Guidance":
        db = json.loads(Path("database/crop_agronomic_db.json").read_text(encoding="utf-8"))
        crop = st.selectbox("Crop", list(db.keys()))
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.5, 0.1)
        soil = st.selectbox("Soil texture", ["Loam","Sandy Loam","Clay Loam","Silt Loam","Sandy","Heavy Clay"])
        n = st.number_input("Nitrogen (mg/kg)", 0.0, 500.0, 120.0)
        p = st.number_input("Phosphorus (mg/kg)", 0.0, 300.0, 20.0)
        k = st.number_input("Potassium (mg/kg)", 0.0, 500.0, 130.0)
        if st.button("Evaluate soil and nutrients"):
            from modules.soil_fertilizer import evaluate_soil_and_fertilizer
            st.json(evaluate_soil_and_fertilizer(crop, ph, soil, n, p, k))
    elif tool == "Crop Suitability":
        ph = st.number_input("Field soil pH", 0.0, 14.0, 6.5, 0.1, key="suit_ph")
        soil = st.selectbox("Field soil texture", ["Loam","Sandy Loam","Clay Loam","Silt Loam","Sandy","Heavy Clay"], key="suit_soil")
        water = st.selectbox("Water availability", ["Low","Medium","High"])
        if st.button("Rank suitable crops"):
            from modules.crop_suitability import rank_crop_suitability
            rows = rank_crop_suitability(ph, soil, water)
            st.dataframe(pd.DataFrame([{"Crop":x["crop"],"Score":x["score"],"Status":x["status"],"Description":x["description"]} for x in rows]), use_container_width=True)
    else:
        city = st.text_input("City", "Lahore")
        if st.button("Fetch weather and generate advisory"):
            from modules.weather_advisory import fetch_live_weather, generate_weather_advisory
            weather = fetch_live_weather(city)
            if weather.get("success"):
                st.json(weather)
                st.write(generate_weather_advisory(live_weather=weather))
            else:
                st.warning(weather.get("error","Weather data unavailable."))

if page == "Overview":
    st.markdown("""
        <div class="hero-light">
            <h1>📊 Smart Agriculture Dashboard</h1>
            <p>Integrated AI platform for crop data preparation, agronomic analysis, machine learning and deep learning predictions.</p>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("""
        <div class="stat-strip">
            <div class="stat-tile"><div class="stat-value">3</div><div class="stat-label">Integrated project phases</div></div>
            <div class="stat-tile"><div class="stat-value">PyTorch</div><div class="stat-label">Deep learning framework</div></div>
            <div class="stat-tile"><div class="stat-value">MLflow</div><div class="stat-label">Experiment tracking</div></div>
            <div class="stat-tile"><div class="stat-value">CSV</div><div class="stat-label">Shared crop dataset</div></div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-title">Agricultural AI Modules</div>', unsafe_allow_html=True)
    cards = [
        ("🧹","Phase 1 · Dataset ETL","Extract and clean the repository crop CSV."),
        ("📊","EDA & Data Pipeline","Explore crop classes, feature distributions and correlations."),
        ("🧠","Phase 2 · Model Training","Train and evaluate the Scikit-learn baseline."),
        ("🔬","Phase 3 · Deep Learning","Train a PyTorch neural network and track experiments."),
        ("🎯","Prediction Studio","Compare predictions from trained models."),
        ("🖼️","PlantVillage Image ETL","Keep leaf-image processing separate from crop CSV ETL."),
    ]
    cols=st.columns(3)
    for idx,(icon,title,desc) in enumerate(cards):
        with cols[idx%3]:
            st.markdown(f'<div class="agri-card module-card"><h3>{icon} {title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)

    st.subheader("Three connected development phases")
    a,b,c = st.columns(3)
    a.metric("Phases", "3"); b.metric("Model families", "3+"); c.metric("Main app", "Streamlit")
    st.markdown("""
    - **Phase 1:** PlantVillage image ETL, EDA, disease classification, soil/fertilizer guidance, crop suitability and weather advisory.
    - **Phase 2:** scikit-learn crop recommendation models and MobileNetV2 image transfer learning.
    - **Phase 3:** PyTorch multilayer perceptron with input, hidden and output layers; MLflow records parameters, metrics and artifacts.
    """)
    st.info("The crop recommendation CSV predicts a crop category. It does not contain a numeric yield target, so this project does not claim yield-in-tonnes forecasting.")
    st.write("PlantVillage images must be uploaded by the user; large datasets and trained model files are not committed to the repository.")

elif page == "Phase 1 · PlantVillage ETL":
    from pathlib import Path
    show_image_etl()
elif page == "Phase 1 · Disease Detection":
    show_disease_detection()
elif page == "Phase 1 · AI Farming Assistant":
    from pathlib import Path
    show_farming_tools("AI Farming Assistant")
elif page == "Phase 1 · Soil Health":
    from pathlib import Path
    show_farming_tools("Soil & Fertilizer Guidance")
elif page == "Phase 1 · Fertilizer Recommendations":
    from pathlib import Path
    show_farming_tools("Soil & Fertilizer Guidance")
elif page == "Phase 1 · Weather Advisory":
    from pathlib import Path
    show_farming_tools("Weather Advisory")
elif page == "Phase 1 · Crop Suitability":
    from pathlib import Path
    show_farming_tools("Crop Suitability")
elif page == "Phase 1 · Agronomic EDA":
    from modules.eda_pipeline import render_eda_dashboard
    render_eda_dashboard()

elif page == "Data & ETL":
    st.subheader("Phase 1 — Tabular crop recommendation ETL")
    st.caption(f"Source CSV: {RAW_DATA}")
    if st.button("Run tabular ETL", type="primary"):
        try:
            df, meta = run_api_etl(); st.success(f"Saved {len(df):,} cleaned rows."); st.json(meta)
        except Exception as exc: st.error(str(exc))
    try:
        df = load_processed(); st.metric("Processed rows", f"{len(df):,}")
        st.dataframe(df.head(30), use_container_width=True)
        st.download_button("Download processed CSV", df.to_csv(index=False), "crop_recommendation_clean.csv", "text/csv")
    except Exception as exc: st.warning(str(exc))

elif page == "Exploratory Analysis":
    from modules.eda_pipeline import render_eda_dashboard
    render_eda_dashboard()

elif page == "Phase 2 · Scikit-learn":
    st.subheader("Phase 2 — Traditional machine learning")
    st.write("Random Forest, Extra Trees, Gradient Boosting and Logistic Regression. Preprocessing is fitted on training data only.")
    if st.button("Train and evaluate scikit-learn models", type="primary"):
        try:
            with st.spinner("Training models..."):
                run_api_etl(); result = train_models()
            st.success("Training complete. Best model: " + result["best_model"]); st.json(result["metrics"])
        except Exception as exc: st.error(str(exc))
    result = report("sklearn_evaluation.json")
    if result:
        st.metric("Best model", result["best_model"]); st.dataframe(pd.DataFrame(result["metrics"]), use_container_width=True)
        for filename in ["sklearn_comparison.png","sklearn_confusion_matrix.png"]:
            path = REPORTS / filename
            if path.exists(): st.image(str(path), caption=filename)

elif page == "Phase 2 · MobileNetV2":
    st.subheader("Phase 2 — Train a PlantVillage image classifier")
    st.write("MobileNetV2 is a separate leaf-image classifier. It does not use or depend on the Random Forest crop-CSV model; it requires the PlantVillage image ETL dataset and its own MobileNetV2 training.")
    from modules.plantvillage_pipeline import PROCESSED_ROOT, train_mobilenetv2, predict_leaf_image
    data_dir = PROCESSED_ROOT / "PlantVillage"
    if not data_dir.exists():
        st.warning("MobileNetV2 needs image data, not the crop recommendation CSV. Run PlantVillage Image ETL first; your completed Random Forest training does not replace this image dataset.")
    else:
        epochs = st.slider("Training epochs", 1, 15, 5)
        batch = st.selectbox("Batch size", [8,16,32], index=1)
        if st.button("Train MobileNetV2", type="primary"):
            try:
                with st.spinner("Training MobileNetV2..."):
                    result = train_mobilenetv2(epochs=epochs, batch_size=batch)
                st.success("Image model training completed.")
                x,y = st.columns(2); x.metric("Training accuracy", f'{result["final_training_accuracy"]:.1%}'); y.metric("Validation accuracy", f'{result["final_validation_accuracy"]:.1%}')
                st.json({"epochs":result["epochs"],"classes":result["classes"],"model_path":result["model_path"]})
            except Exception as exc:
                import traceback
                st.error(f"MobileNetV2 training failed: {type(exc).__name__}: {exc}")
                with st.expander("Technical error details for debugging"):
                    st.code(traceback.format_exc(), language="text")
    st.divider()
    st.subheader("Predict a leaf image with the trained MobileNetV2 model")
    image = st.file_uploader("Leaf image for MobileNetV2", type=["jpg","jpeg","png","webp"], key="mobilenet_predict")
    if image and st.button("Predict image class"):
        try:
            st.image(image, caption="Uploaded leaf image", width=260)
            predictions = predict_leaf_image(image)
            st.success(f'Predicted class: {predictions[0]["class"]}')
            st.dataframe(pd.DataFrame(predictions), use_container_width=True)
        except Exception as exc: st.error(str(exc))

elif page == "Phase 3 · PyTorch + MLflow":
    st.subheader("Phase 3 — Deep Learning Studio")
    st.caption("One dashboard for all three phases: Phase 1 CSV ETL + EDA → Phase 2 scikit-learn training → Phase 3 PyTorch neural network + MLflow + prediction.")

    action_cols = st.columns(3)
    with action_cols[0]:
        run_clicked = st.button("1. 🚀 Run Pipeline (Phase 1 ETL + EDA)", type="primary", use_container_width=True, key="p3_run_pipeline")
    with action_cols[1]:
        train_clicked = st.button("2. 🧠 Train Model (Phase 2 ML)", use_container_width=True, key="p3_train_model")
    with action_cols[2]:
        build_clicked = st.button("3. 🏗️ Build Neural Networks (Phase 3 DL)", use_container_width=True, key="p3_build_network")

    # Define training controls before button handlers use them (Streamlit executes top-to-bottom).
    settings_cols = st.columns(3)
    with settings_cols[0]:
        epochs = st.slider("Maximum training epochs", 10, 160, 60, 10, key="p3_epochs")
    with settings_cols[1]:
        batch = st.selectbox("Batch size", [16, 32, 64, 128], index=2, key="p3_batch")
    with settings_cols[2]:
        patience = st.slider("Early-stopping patience", 3, 20, 10, key="p3_patience")

    if run_clicked:
        try:
            with st.spinner("Extracting, validating, cleaning and saving the repository CSV..."):
                clean_df, etl_meta = run_api_etl()
            st.session_state["p3_clean_df"] = clean_df
            st.session_state["p3_etl_meta"] = etl_meta
            st.session_state["p3_eda_summary"] = {
                "shape": [len(clean_df), len(clean_df.columns)]
            }
            st.session_state.pop("p3_network_summary", None)
            st.session_state.pop("p3_training_result", None)
            st.session_state.pop("p3_ml_training_result", None)
            st.success("Phase 1 ETL + EDA completed. The cleaned repository CSV is ready for Phase 2 and Phase 3.")
        except Exception as exc:
            for stale_key in ("p3_clean_df", "p3_etl_meta", "p3_eda_summary", "p3_network_summary", "p3_training_result", "p3_ml_training_result"):
                st.session_state.pop(stale_key, None)
            st.error(f"Pipeline failed: {type(exc).__name__}: {exc}")

    clean_df = st.session_state.get("p3_clean_df")
    etl_meta = st.session_state.get("p3_etl_meta")
    if etl_meta:
        if etl_meta.get("api_warning"):
            st.warning("FastAPI connection note: " + str(etl_meta["api_warning"]) + " The repository ETL fallback was used.")
        metrics = st.columns(4)
        metrics[0].metric("Source rows", f'{etl_meta.get("raw_rows", 0):,}')
        metrics[1].metric("Clean rows", f'{etl_meta.get("clean_rows", 0):,}')
        metrics[2].metric("Duplicates removed", f'{etl_meta.get("duplicates_removed", 0):,}')
        metrics[3].metric("Crop classes", len(etl_meta.get("classes", [])))
        st.caption(f"Mode: {etl_meta.get('api_transport', 'FastAPI')} · Saved: {etl_meta.get('saved_csv', 'not reported')} · Reload verified: {etl_meta.get('reload_verified', False)}")
    if clean_df is None:
        st.info("Start with Run Pipeline. Training and network construction become available after extraction.")
    else:
        eda_summary = st.session_state.get("p3_eda_summary")
        if eda_summary:
            st.markdown("### EDA generated from the cleaned training data")
            e1, e2 = st.columns(2)
            e1.metric("EDA rows", f'{eda_summary["shape"][0]:,}')
            e2.metric("EDA columns", eda_summary["shape"][1])
            eda_cols = st.columns(2)
            with eda_cols[0]:
                st.caption("Crop label distribution")
                st.bar_chart(clean_df["label"].value_counts().sort_values())
            with eda_cols[1]:
                st.caption("Numeric feature correlation")
                st.dataframe(clean_df.select_dtypes(include="number").corr().round(2), use_container_width=True)
        with st.expander("Preview cleaned training data", expanded=False):
            st.dataframe(clean_df.head(25), use_container_width=True)
            st.download_button("Download cleaned CSV", clean_df.to_csv(index=False), "crop_recommendation_clean.csv", "text/csv", key="p3_download_clean")

    # Accept Phase 2 training performed either in this integrated dashboard or on
    # the dedicated Phase 2 page. The saved model + evaluation report are authoritative.
    from src.config import ARTIFACTS
    ml_result = st.session_state.get("p3_ml_training_result") or report("sklearn_evaluation.json")
    phase2_model_exists = (ARTIFACTS / "sklearn_best_pipeline.joblib").exists() and ml_result is not None
    if ml_result:
        st.markdown("### Phase 2 — Scikit-learn model evaluation")
        st.metric("Best Phase 2 model", ml_result["best_model"])
        st.dataframe(pd.DataFrame(ml_result["metrics"]), use_container_width=True)
        if phase2_model_exists:
            st.success("Phase 2 model found on disk. You do not need to train Random Forest again.")

    if build_clicked:
        if clean_df is None:
            st.warning("Run Pipeline first so the architecture uses the real cleaned data.")
        elif not phase2_model_exists:
            st.warning("Phase 2 model artifact was not found. Train the Scikit-learn model once, then return here.")
        else:
            try:
                from src.config import FEATURES, TARGET
                from src.preprocessing import build_preprocessor
                from src.pytorch_model import CropMLP
                prep = build_preprocessor()
                transformed = prep.fit_transform(clean_df[FEATURES])
                input_dim = int(transformed.shape[1])
                feature_names = prep.get_feature_names_out().tolist()
                class_names = sorted(clean_df[TARGET].astype(str).unique().tolist())
                network = CropMLP(input_dim, len(class_names))
                parameter_count = sum(p.numel() for p in network.parameters() if p.requires_grad)
                st.session_state["p3_network_summary"] = {
                    "input_features": input_dim, "feature_names": feature_names,
                    "hidden_1": 128, "hidden_2": 64,
                    "output_classes": len(class_names), "class_names": class_names,
                    "parameters": int(parameter_count)
                }
                st.success("Phase 3 neural network constructed from the cleaned Phase 1 dataset.")
                with st.spinner("Training the PyTorch neural network and logging the experiment to MLflow..."):
                    from src.train_pytorch import train_pytorch
                    dl_result = train_pytorch(
                        df=clean_df, epochs=epochs, batch_size=batch, patience=patience
                    )
                st.session_state["p3_training_result"] = dl_result
                st.success("Phase 3 deep-learning training completed. Checkpoint and MLflow run saved.")
            except Exception as exc:
                st.error(f"Network construction failed: {type(exc).__name__}: {exc}")

    network_summary = st.session_state.get("p3_network_summary")
    if network_summary:
        st.markdown("### Actual PyTorch neural-network architecture")
        st.caption("This is a neuron-level view of the model built from the cleaned dataset. Every circle is a neuron and every connecting line represents a dense trainable connection.")
        from src.network_diagram import draw_network_architecture
        architecture_fig = draw_network_architecture(
            network_summary["feature_names"],
            network_summary["class_names"],
            hidden_sizes=(network_summary["hidden_1"], network_summary["hidden_2"]),
        )
        st.pyplot(architecture_fig, use_container_width=True)
        import matplotlib.pyplot as plt
        plt.close(architecture_fig)
        layer_cols = st.columns(4)
        layer_specs = [
            ("INPUT", f'{network_summary["input_features"]} neurons', "Scaled numeric values + one-hot soil texture"),
            ("HIDDEN 1", "128 neurons", "Linear → ReLU → BatchNorm → Dropout(0.25)"),
            ("HIDDEN 2", "64 neurons", "Linear → ReLU → BatchNorm → Dropout(0.15)"),
            ("OUTPUT", f'{network_summary["output_classes"]} neurons', "One logit for each crop class"),
        ]
        for col, (heading, dimension, detail) in zip(layer_cols, layer_specs):
            with col:
                st.markdown(f"**{heading}**")
                st.metric(heading, dimension)
                st.caption(detail)
        st.info(f'Trainable parameters: {network_summary["parameters"]:,} · Output classes: {", ".join(network_summary["class_names"])}')
        with st.expander("Exact PyTorch layer sequence and explanation"):
            st.code(
                f'Linear({network_summary["input_features"]}, 128) → ReLU → BatchNorm1d(128) → Dropout(0.25)\n'
                'Linear(128, 64) → ReLU → BatchNorm1d(64) → Dropout(0.15)\n'
                f'Linear(64, {network_summary["output_classes"]})',
                language="text",
            )
            st.markdown("""
            - **Input layer:** one value for every transformed feature; soil texture is one-hot encoded.
            - **Hidden layer 1:** 128 neurons learn combinations of the input features.
            - **ReLU:** adds non-linearity so the network can learn more than a linear relationship.
            - **Batch normalization:** normalizes hidden activations during training.
            - **Dropout:** randomly deactivates a proportion of hidden units during training to help reduce overfitting.
            - **Hidden layer 2:** 64 neurons learn a compact representation.
            - **Output layer:** one logit for each crop class. CrossEntropyLoss consumes logits; softmax is applied only to produce prediction probabilities.
            """)

    if train_clicked:
        if clean_df is None:
            st.warning("Run Pipeline first. Phase 2 must train on the cleaned CSV.")
        else:
            try:
                with st.spinner("Phase 2: training and evaluating scikit-learn models on the cleaned ETL data..."):
                    from src.train_sklearn import train_models
                    ml_result = train_models(df=clean_df)
                st.session_state["p3_ml_training_result"] = ml_result
                st.success("Phase 2 scikit-learn training completed. Best model: " + ml_result["best_model"])
            except Exception as exc:
                st.error(f"Phase 2 model training failed: {type(exc).__name__}: {exc}")

    # Only show results trained in this active Streamlit session; do not present an old report as a fresh run.
    result = st.session_state.get("p3_training_result")
    if result:
        st.markdown("### Model evaluation")
        a, b, c, d = st.columns(4)
        a.metric("Held-out accuracy", f'{result["test_accuracy"]:.1%}')
        b.metric("Weighted F1", f'{result["f1_weighted"]:.1%}')
        c.metric("Epochs trained", result["epochs_trained"])
        d.metric("Best validation loss", f'{result["best_validation_loss"]:.4f}')
        st.write("Best hyperparameters")
        st.json(result.get("best_hyperparameters", {"learning_rate": result.get("learning_rate"), "weight_decay": result.get("weight_decay")}))
        if result.get("tuning_trials"):
            st.write("Hyperparameter tuning trials")
            st.dataframe(pd.DataFrame(result["tuning_trials"]), use_container_width=True)
        st.caption("MLflow run ID: " + str(result.get("mlflow_run_id", "see experiment table below")))
        loss_path = REPORTS / "pytorch_loss_curve.png"
        if loss_path.exists():
            st.image(str(loss_path), caption="Training and validation loss")
    else:
        st.info("No trained PyTorch model yet. Use Train Model after running the pipeline.")

    with st.expander("Viva explanation: DataLoader, tensor shapes and training loop"):
        st.markdown("""
        - Dataset stores feature tensors and integer class labels; DataLoader creates mini-batches.
        - Input batch shape: (batch_size, input_features); labels shape: (batch_size,).
        - Network output shape: (batch_size, number_of_crop_classes).
        - zero_grad clears previous gradients; forward calculates logits; CrossEntropyLoss calculates classification loss.
        - backward calculates gradients; optimizer.step updates the weights.
        - Validation uses model.eval() and torch.no_grad() so gradients are not stored and dropout is disabled.
        - Early stopping retains the checkpoint with the lowest validation loss. The held-out test set is reserved for final evaluation.
        """)

    try:
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        runs = mlflow.search_runs(experiment_names=["AgriVision-PyTorch-Crop-Classifier"], order_by=["metrics.test_accuracy DESC"])
        if not runs.empty:
            st.markdown("### MLflow experiment tracking")
            visible = [c for c in ["run_id", "params.learning_rate", "params.weight_decay", "metrics.test_accuracy", "metrics.f1_weighted", "metrics.validation_loss"] if c in runs.columns]
            st.dataframe(runs[visible].head(10), use_container_width=True)
        else:
            st.caption("MLflow runs appear here after training.")
    except Exception as exc:
        st.warning(f"MLflow tracking is not available yet: {exc}")

    st.divider()
    st.subheader("Live prediction")
    st.caption("Enter a new field sample after training to get a crop recommendation.")
    with st.form("phase3_pytorch_prediction_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            pred_n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=300.0, value=80.0, key="p3_n")
            pred_p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=300.0, value=45.0, key="p3_p")
            pred_k = st.number_input("Potassium (K)", min_value=0.0, max_value=300.0, value=40.0, key="p3_k")
        with p2:
            pred_temp = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=24.0, key="p3_temp")
            pred_humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0, key="p3_humidity")
            pred_ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, key="p3_ph")
        with p3:
            pred_rain = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, value=150.0, key="p3_rain")
            pred_soil = st.selectbox("Soil texture", ["Clay Loam", "Silt Loam", "Loam", "Sandy Loam", "Sandy", "Heavy Clay"], key="p3_soil")
        predict_submitted = st.form_submit_button("🧠 Predict with PyTorch", type="primary")
    if predict_submitted:
        try:
            values = {"N": pred_n, "P": pred_p, "K": pred_k, "temperature": pred_temp, "humidity": pred_humidity, "ph": pred_ph, "rainfall": pred_rain, "soil_texture": pred_soil}
            prediction = predict_pytorch(values)
            st.success("Neural network recommendation: " + prediction["prediction"])
            st.metric("Prediction confidence", f'{prediction["confidence"]:.2%}')
        except Exception as exc:
            st.error(f"PyTorch prediction unavailable: {exc}. Run the pipeline and train the model first.")


elif page == "Prediction Studio":
    st.subheader("Manual crop recommendation")
    with st.form("crop_inputs"):
        cols = st.columns(4); vals = {}
        specs = [("N","Nitrogen",85),("P","Phosphorus",45),("K","Potassium",40),("temperature","Temperature °C",24),("humidity","Humidity %",72),("ph","Soil pH",6.4),("rainfall","Rainfall mm",120)]
        for i,(key,label,default) in enumerate(specs):
            with cols[i%4]: vals[key] = st.number_input(label, value=float(default), min_value=0.0)
        with cols[3]: vals["soil_texture"] = st.selectbox("Soil texture", ["Loam","Sandy Loam","Clay Loam","Silt Loam","Sandy","Heavy Clay"])
        submit = st.form_submit_button("Predict with both models", type="primary")
    if submit:
        results = []
        for label,fn in [("Scikit-learn",predict_sklearn),("PyTorch",predict_pytorch)]:
            try:
                r = fn(vals); results.append({"Model":label,"Recommended crop":r["prediction"],"Confidence":r["confidence"]})
            except Exception as exc: st.warning(label + ": " + str(exc))
        if results:
            st.dataframe(pd.DataFrame(results), use_container_width=True)
            if len(results)==2 and results[0]["Recommended crop"]==results[1]["Recommended crop"]:
                st.success("Both models recommend " + results[0]["Recommended crop"] + ".")
            elif len(results)==2: st.warning("The models disagree. Compare their validation reports before using the result.")

elif page == "Model Comparison":
    st.subheader("Held-out model evaluation")
    ml = report("sklearn_evaluation.json"); dl = report("pytorch_evaluation.json"); rows = []
    if ml:
        best = next(x for x in ml["metrics"] if x["model"]==ml["best_model"])
        rows.append({"Model":"Scikit-learn · "+ml["best_model"],"Accuracy":best["accuracy"],"Weighted F1":best["f1_weighted"]})
    if dl: rows.append({"Model":"PyTorch neural network","Accuracy":dl["test_accuracy"],"Weighted F1":dl["f1_weighted"]})
    if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else: st.info("Train both model families to see measured comparison results.")
    st.caption("Scores are calculated from held-out data; no results are hard-coded.")
