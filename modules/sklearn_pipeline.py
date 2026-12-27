"""Streamlit interface for Phase 2 crop model training and prediction."""
import json
import pandas as pd
import streamlit as st
from modules.phase2_model import (
    DATA_PATH, METRICS_PATH, MODEL_PATH, SOIL_TEXTURES,
    load_model, predict_crop, train_model
)

def render_sklearn_suitability():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#064E3B,#059669);padding:1.8rem;border-radius:16px;color:white;margin-bottom:1.2rem">
      <h1 style="color:white;margin:0">🌱 Phase 2 — ML Crop Recommendation</h1>
      <p style="color:#D1FAE5;margin:.4rem 0 0">Train a scikit-learn model, evaluate it, and predict crops from soil and climate inputs.</p>
    </div>
    """, unsafe_allow_html=True)
    st.warning(
        "The bundled CSV is synthetic demonstration data. Scores on this generated dataset "
        "do not establish real-world farming accuracy. Replace it with validated field observations."
    )
    st.subheader("1. Train / retrain the model")
    if st.button("🚀 Train scikit-learn model", type="primary", use_container_width=True):
        with st.spinner("Training Random Forest pipeline and evaluating held-out data..."):
            try:
                result = train_model()
                st.success("Model trained and saved.")
                st.write({
                    "Rows": result["dataset_rows"],
                    "Accuracy (%)": result["accuracy"],
                    "Weighted F1 (%)": result["weighted_f1"],
                    "Classes": result["classes"],
                })
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    st.caption(f"Dataset: {DATA_PATH.name} · Model: {MODEL_PATH.name}")
    st.divider()
    st.subheader("2. Enter soil and climate values")
    with st.form("phase2_prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n = st.number_input("Nitrogen (N)", 0.0, 200.0, 85.0)
            p = st.number_input("Phosphorus (P)", 0.0, 200.0, 45.0)
        with c2:
            k = st.number_input("Potassium (K)", 0.0, 200.0, 40.0)
            ph = st.number_input("Soil pH", 0.0, 14.0, 6.4, step=0.1)
        with c3:
            temp = st.number_input("Temperature (°C)", -5.0, 60.0, 24.0)
            humidity = st.number_input("Humidity (%)", 0.0, 100.0, 72.0)
        with c4:
            rain = st.number_input("Rainfall (mm)", 0.0, 1000.0, 120.0)
            texture = st.selectbox("Soil texture", SOIL_TEXTURES)
        submitted = st.form_submit_button("🔍 Predict suitable crop", use_container_width=True)
    if submitted:
        values = {
            "N": n, "P": p, "K": k, "temperature": temp,
            "humidity": humidity, "ph": ph, "rainfall": rain,
            "soil_texture": texture
        }
        try:
            fitted = load_model()
            predicted, ranking = predict_crop(values, fitted)
            st.success(f"Predicted crop: **{predicted}**")
            st.caption("Confidence is a model score, not a guarantee of crop success.")
            table = pd.DataFrame(ranking).rename(
                columns={"crop": "Crop", "confidence": "Model confidence (%)"}
            )
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.bar_chart(pd.DataFrame(ranking).set_index("crop"))
        except FileNotFoundError as exc:
            st.info(str(exc))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    if METRICS_PATH.exists():
        st.divider()
        st.subheader("3. Held-out evaluation")
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            a, b, c = st.columns(3)
            a.metric("Accuracy", f"{metrics['accuracy']}%")
            b.metric("Weighted F1", f"{metrics['weighted_f1']}%")
            c.metric("Test rows", str(metrics["test_rows"]))
            st.caption(
                f"{metrics['dataset_rows']} total rows · Classes: {', '.join(metrics['classes'])}"
            )
            matrix = pd.DataFrame(
                metrics["confusion_matrix"],
                index=metrics["classes"],
                columns=metrics["classes"]
            )
            st.dataframe(matrix, use_container_width=True)
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Could not read metrics: {exc}")
