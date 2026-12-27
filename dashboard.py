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
    st.subheader("Phase 1 — Tabular exploratory data analysis")
    if st.button("Generate EDA reports and graphs"):
        try:
            df,_ = run_api_etl(); summary = create_eda(df); st.success("EDA reports created."); st.json({"shape":summary["shape"],"class_counts":summary["class_counts"]})
        except Exception as exc: st.error(str(exc))
    summary = report("eda_summary.json")
    if summary:
        a,b = st.columns(2); a.metric("Rows",summary["shape"][0]); b.metric("Columns",summary["shape"][1])
        st.write("Crop label distribution"); st.json(summary["class_counts"])
        for filename in ["class_distribution.png","correlation_heatmap.png"]:
            path = REPORTS / filename
            if path.exists(): st.image(str(path), caption=filename)
    else: st.info("Generate the EDA report to view graphs.")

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
    st.write("MobileNetV2 transfer learning trains a classification head using the cleaned Phase 1 image folders.")
    from modules.plantvillage_pipeline import PROCESSED_ROOT, train_mobilenetv2, predict_leaf_image
    data_dir = PROCESSED_ROOT / "PlantVillage"
    if not data_dir.exists():
        st.warning("Run Phase 1 PlantVillage ETL first.")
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
            except Exception as exc: st.error(f"Training failed: {exc}")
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
    st.subheader("Phase 3 — PyTorch neural network with MLflow experiment tracking")
    st.markdown("""
    **Network architecture**
    - **Input layer:** one node for each transformed input feature (numeric features plus encoded soil-texture features).
    - **Hidden layer 1:** 128 neurons → ReLU → Batch Normalization → Dropout (0.25).
    - **Hidden layer 2:** 64 neurons → ReLU → Batch Normalization → Dropout (0.15).
    - **Output layer:** one logit per crop class; Softmax is applied for prediction.
    """)
    st.code("Input (n features) → Linear(n, 128) → ReLU → BatchNorm → Dropout\n"
            "→ Linear(128, 64) → ReLU → BatchNorm → Dropout\n"
            "→ Linear(64, number of crop classes) → Output logits", language="text")
    st.graphviz_chart("""
    digraph CropMLP {
      rankdir=LR;
      graph [bgcolor="transparent", nodesep="0.35", ranksep="0.65"];
      node [shape=ellipse, style=filled, fontname="Arial", fontsize=10, color="#64748b"];
      edge [color="#94a3b8", arrowsize=0.5];
      subgraph cluster_input { label="INPUT LAYER"; color="#60a5fa"; style="rounded";
        i1 [label="N, P, K"]; i2 [label="Temp, Humidity"]; i3 [label="pH, Rainfall"]; i4 [label="Soil texture\n(encoded)"];
      }
      subgraph cluster_h1 { label="HIDDEN LAYER 1 · 128"; color="#a78bfa"; style="rounded";
        h11 [label="Neuron 1"]; h12 [label="Neuron 2"]; h13 [label="..."]; h14 [label="Neuron 128"];
      }
      subgraph cluster_h2 { label="HIDDEN LAYER 2 · 64"; color="#c084fc"; style="rounded";
        h21 [label="Neuron 1"]; h22 [label="Neuron 2"]; h23 [label="..."]; h24 [label="Neuron 64"];
      }
      subgraph cluster_out { label="OUTPUT LAYER"; color="#34d399"; style="rounded";
        o1 [label="Crop class 1"]; o2 [label="Crop class 2"]; o3 [label="..."]; o4 [label="Crop class N"];
      }
      i1 -> h11; i2 -> h12; i3 -> h13; i4 -> h14;
      h11 -> h21; h12 -> h22; h13 -> h23; h14 -> h24;
      h21 -> o1; h22 -> o2; h23 -> o3; h24 -> o4;
    }
    """, use_container_width=True)
    st.caption("Conceptual layer diagram; the trained model uses fully connected weights between every neuron in adjacent layers.")
    epochs = st.slider("Maximum epochs", 10, 200, 80, 10)
    batch = st.selectbox("Batch size", [16,32,64,128], index=2)
    patience = st.slider("Early-stopping patience", 3, 25, 12)
    st.write("Training uses DataLoader batches, Adam, CrossEntropyLoss, validation-based early stopping and automatic GPU/CPU selection.")
    with st.expander("Training loop and tensor shapes — viva explanation"):
        st.markdown("""
        - **Dataset / DataLoader:** stores feature tensors and class-index labels, then returns mini-batches.
        - **Input batch:** `xb` has shape `(batch_size, input_features)`; labels `yb` have shape `(batch_size,)`.
        - **Forward pass:** the network returns logits with shape `(batch_size, number_of_crop_classes)`.
        - **zero_grad():** clears gradients from the previous batch.
        - **Loss:** CrossEntropyLoss compares logits with the correct integer class labels.
        - **backward():** calculates gradients for trainable weights.
        - **step():** Adam updates weights using those gradients.
        - **Validation:** model.eval() switches to evaluation behavior; torch.no_grad() avoids storing gradients.
        """)
    if st.button("Train PyTorch network and log MLflow run", type="primary"):
        try:
            with st.spinner("Training the neural network and logging the experiment..."):
                run_api_etl(); result = tune_pytorch(epochs=epochs, batch_size=batch, patience=patience)
            st.success("Training completed and MLflow run recorded.")
            a,b,c = st.columns(3)
            a.metric("Test accuracy", f'{result["test_accuracy"]:.1%}')
            b.metric("Weighted F1", f'{result["f1_weighted"]:.1%}')
            c.metric("Epochs trained", result["epochs_trained"])
            st.write("**Network dimensions**")
            st.json({"input_layer_features":result["input_dim"],"hidden_layers":result["hidden_layers"],"output_layer_classes":result["output_dim"],"class_names":result["classes"]})
            st.code(result["mlflow_run_id"])
            st.caption("MLflow experiment: AgriVision-PyTorch-Crop-Classifier · two learning-rate trials are logged as separate runs.")
            st.write("**Hyperparameter search results**")
            st.dataframe(pd.DataFrame(result.get("tuning_trials", [])), use_container_width=True)
            st.write("**Best hyperparameters**")
            st.json(result.get("best_hyperparameters", {}))
        except Exception as exc: st.error(f"Training failed: {exc}")
    result = report("pytorch_evaluation.json")
    if result:
        a,b,c = st.columns(3)
        a.metric("Saved test accuracy", f'{result["test_accuracy"]:.1%}')
        b.metric("Saved weighted F1", f'{result["f1_weighted"]:.1%}')
        c.metric("Epochs trained", result["epochs_trained"])
        st.json({"input_dim":result.get("input_dim"),"hidden_layers":result.get("hidden_layers"),"output_dim":result.get("output_dim"),"mlflow_run_id":result.get("mlflow_run_id")})
        path = REPORTS / "pytorch_loss_curve.png"
        if path.exists(): st.image(str(path), caption="PyTorch training and validation loss")
    try:
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        mlflow_runs = mlflow.search_runs(
            experiment_names=["AgriVision-PyTorch-Crop-Classifier"],
            order_by=["metrics.test_accuracy DESC"],
        )
        if not mlflow_runs.empty:
            st.subheader("MLflow experiment comparison")
            visible = [c for c in ["run_id","params.learning_rate","params.weight_decay","metrics.test_accuracy","metrics.f1_weighted","metrics.validation_loss"] if c in mlflow_runs.columns]
            st.dataframe(mlflow_runs[visible].head(10), use_container_width=True)
            st.caption("The prediction helper loads the best run's logged PyTorch model from MLflow before predicting.")
        else:
            st.info("Train the network to create MLflow runs.")
    except Exception as exc:
        st.warning(f"MLflow run comparison is not available yet: {exc}")

    st.divider()
    st.subheader("🌾 Predict with the trained deep-learning network")
    st.caption("Enter new field measurements. The trained PyTorch network returns its predicted crop and confidence.")
    with st.form("phase3_pytorch_prediction_form"):
        p1,p2,p3 = st.columns(3)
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
            pred_soil = st.selectbox("Soil texture", ["Clay Loam","Silt Loam","Loam","Sandy Loam","Sandy","Heavy Clay"], key="p3_soil")
        predict_submitted = st.form_submit_button("🧠 Predict with PyTorch", type="primary")
    if predict_submitted:
        try:
            values = {
                "N":pred_n,"P":pred_p,"K":pred_k,"temperature":pred_temp,
                "humidity":pred_humidity,"ph":pred_ph,"rainfall":pred_rain,
                "soil_texture":pred_soil
            }
            prediction = predict_pytorch(values)
            st.success("Neural network recommendation: " + prediction["prediction"])
            st.metric("Prediction confidence", f'{prediction["confidence"]:.2%}')
        except Exception as exc:
            st.error(f"PyTorch prediction unavailable: {exc}. Train the neural network first.")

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
