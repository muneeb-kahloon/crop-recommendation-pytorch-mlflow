import os
import json
import hashlib
import numpy as np
import requests
from PIL import Image, ImageOps
import tensorflow as tf

MODEL_PATH = os.path.join("models", "crop_disease_model.h5")
CLASS_INDICES_PATH = os.path.join("database", "class_indices.json")
DISEASE_INFO_PATH = os.path.join("database", "disease_info.json")

_model = None
_class_indices = None
_disease_info = None
MODEL_URL = "https://raw.githubusercontent.com/muneeb-kahloon/Crop-Yield-Detection/main/models/crop_disease_model.h5"
MODEL_GIT_BLOB_SHA = "3a0471e6a4295211d235508f7a5f062b4352913e"

def _ensure_model_file():
    """Download the exact Phase 1 model artifact when it is not bundled locally."""
    if os.path.exists(MODEL_PATH):
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    response = requests.get(MODEL_URL, timeout=(15, 180))
    response.raise_for_status()
    model_bytes = response.content
    git_blob_header = f"blob {len(model_bytes)}\0".encode("utf-8")
    actual_sha = hashlib.sha1(git_blob_header + model_bytes).hexdigest()
    if actual_sha != MODEL_GIT_BLOB_SHA:
        raise RuntimeError("Downloaded Phase 1 model failed its integrity check.")
    temporary_path = MODEL_PATH + ".download"
    with open(temporary_path, "wb") as model_file:
        model_file.write(model_bytes)
    os.replace(temporary_path, MODEL_PATH)

def load_resources():
    global _model, _class_indices, _disease_info
    if _model is None:
        # Retrieve the original Phase 1 model only when it is not already local.
        # _ensure_model_file verifies the exact Git blob SHA before the model loads.
        _ensure_model_file()
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)

        with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as file:
            _class_indices = json.load(file)

        with open(DISEASE_INFO_PATH, "r", encoding="utf-8") as file:
            _disease_info = json.load(file)
def is_plant_like_image(img_pil):
    """
    Analyzes image color spectrum to filter out timing diagrams, schematics,
    charts, and non-plant objects.
    """
    img_hsv = img_pil.convert("HSV")
    hsv_array = np.array(img_hsv)
    
    h = hsv_array[:, :, 0] # Hue (0 - 255)
    s = hsv_array[:, :, 1] # Saturation (0 - 255)
    
    # Saturation check for diagrams and drawings
    if np.mean(s) < 14.0:
        return False
        
    # Plant/Leaf Hue Range Check (Green, Yellow, Golden, Brown)
    plant_hue_pixels = np.sum((h >= 15) & (h <= 115) & (s > 20))
    if (plant_hue_pixels / h.size) < 0.05:
        return False
        
    return True

def predict_crop_disease(image_input):
    """
    Predicts disease across all supported crops, field plants, and fruit trees.
    """
    load_resources()
    
    if isinstance(image_input, str):
        img = Image.open(image_input)
    else:
        img = image_input
        
    img_oriented = ImageOps.exif_transpose(img)
    img_rgb = img_oriented.convert("RGB")
    
    # Step 1: Reject diagrams, schematics, or non-plant images
    if not is_plant_like_image(img_rgb):
        return {
            "is_non_plant": True,
            "is_uncertain": True,
            "confidence": 0.0,
            "warning_title": "⚠️ Non-Plant Image Detected",
            "warning_message": "The uploaded file appears to be a diagram, schematic, chart, or non-plant object. Please upload a clear photograph of a real crop leaf or plant sample."
        }
    
    # Step 2: Preprocess and Run AI Model Prediction
    img_resized = img_rgb.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = _model.predict(img_array, verbose=0)
    probs = predictions[0]
    
    predicted_idx_int = int(np.argmax(probs))
    predicted_idx_str = str(predicted_idx_int)
    confidence = float(probs[predicted_idx_int] * 100)
    
    raw_class_name = _class_indices.get(predicted_idx_str, "Unknown")
    
    is_uncertain = confidence < 45.0
    info = _disease_info.get(raw_class_name, None)
    
    # Proper Parsing for both Standard (Plant___Disease) and Non-standard Kaggle folder names
    parts = raw_class_name.split("___")
    if len(parts) > 1:
        crop_name = parts[0].replace("_", " ")
        condition_name = parts[1].replace("_", " ")
    else:
        crop_name = "Crop Sample"
        condition_name = raw_class_name.replace("_", " ")
    
    if info:
        disease_display_name = info.get("disease_name", f"{crop_name} - {condition_name}")
        symptoms = info.get("symptoms", "Visual symptom analysis available for this condition.")
        cause = info.get("cause", "Pathogen activity identified on foliage.")
        treatment = info.get("treatment", "Apply standard recommended management practices.")
    else:
        disease_display_name = f"{crop_name} - {condition_name}"
        symptoms = f"Visual symptoms observed on foliage matching {condition_name}."
        cause = f"Condition or stress related to {condition_name}."
        treatment = "Inspect foliage, isolate affected leaves, and apply appropriate crop protection."
    
    return {
        "is_non_plant": False,
        "is_uncertain": is_uncertain,
        "raw_class_name": raw_class_name,
        "crop": crop_name,
        "condition": condition_name,
        "full_disease_name": disease_display_name,
        "confidence": confidence,
        "symptoms": symptoms,
        "cause": cause,
        "treatment": treatment
    }