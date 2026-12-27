from __future__ import annotations
import json, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = ROOT / "data" / "raw"
PROCESSED_ROOT = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
DATABASE_DIR = ROOT / "database"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
for folder in (RAW_ROOT, PROCESSED_ROOT, MODEL_DIR, DATABASE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def _find_class_root(base: Path) -> Path:
    candidates = [base] + [p for p in base.rglob("*") if p.is_dir() and len(p.relative_to(base).parts) <= 3]
    best, best_count = None, 0
    for candidate in candidates:
        try:
            folders = [p for p in candidate.iterdir() if p.is_dir() and p.name != "__MACOSX"]
            count = sum(any(f.is_file() and f.suffix.lower() in EXTS for f in d.iterdir()) for d in folders)
        except (OSError, PermissionError):
            continue
        if count > best_count:
            best, best_count = candidate, count
    if best is None or best_count < 2:
        raise ValueError("Dataset must contain at least two class folders, each with leaf images.")
    return best

def extract_dataset_zip(uploaded_file) -> Path:
    destination = RAW_ROOT / "uploaded_dataset"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    zip_path = RAW_ROOT / "plantvillage_upload.zip"
    zip_path.write_bytes(uploaded_file.getvalue())
    with zipfile.ZipFile(zip_path) as archive:
        entries = archive.infolist()
        if sum(x.file_size for x in entries) > 3 * 1024**3:
            raise ValueError("Uncompressed dataset exceeds the 3 GB safety limit.")
        for item in entries:
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Unsafe path detected in ZIP archive.")
        archive.extractall(destination)
    return _find_class_root(destination)

def locate_raw_dataset() -> Path:
    """
    Find the dataset using the same folder-first convention as Phase 1.

    Preferred layout:
        data/raw/PlantVillage/<class_name>/<image files>

    Also accepts the original Phase 1 fallback:
        data/raw/<class_name>/<image files>

    ZIP uploads remain supported as an additional option and are checked
    only after the standard Phase 1 folders.
    """
    phase1_candidates = (
        RAW_ROOT / "PlantVillage",
        RAW_ROOT,
    )
    for candidate in phase1_candidates:
        if candidate.exists() and candidate.is_dir():
            try:
                return _find_class_root(candidate)
            except (ValueError, OSError, PermissionError):
                continue

    # Optional ZIP-upload location; this does not replace the Phase 1 folder path.
    uploaded_candidate = RAW_ROOT / "uploaded_dataset"
    if uploaded_candidate.exists() and uploaded_candidate.is_dir():
        try:
            return _find_class_root(uploaded_candidate)
        except (ValueError, OSError, PermissionError):
            pass

    raise FileNotFoundError(
        "No PlantVillage class folders were found. Use the Phase 1 layout "
        "data/raw/PlantVillage/<class_name>/<images>, or the fallback "
        "data/raw/<class_name>/<images>. You can also upload a ZIP file."
    )

def run_etl_and_eda(source_dir: Path | None = None) -> dict:
    source = Path(source_dir) if source_dir else locate_raw_dataset()
    output = PROCESSED_ROOT / "PlantVillage"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    rows, examples = [], {}
    valid_total = corrupt_total = 0
    for class_dir in sorted(p for p in source.iterdir() if p.is_dir() and p.name != "__MACOSX"):
        target = output / class_dir.name
        target.mkdir()
        count = 0
        for path in sorted(class_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    out = target / (path.stem + ".jpg")
                    im.convert("RGB").save(out, quality=95)
                count += 1
                examples.setdefault(class_dir.name, out)
            except (UnidentifiedImageError, OSError, ValueError):
                corrupt_total += 1
        if count:
            rows.append({"Class_Name": class_dir.name, "Image_Count": count})
            valid_total += count
    if len(rows) < 2:
        raise ValueError("At least two classes with valid images are required.")
    df = pd.DataFrame(rows).sort_values("Image_Count", ascending=False).reset_index(drop=True)
    csv_path = PROCESSED_ROOT / "class_distribution.csv"
    df.to_csv(csv_path, index=False)
    chart_path = PROCESSED_ROOT / "class_distribution.png"
    grid_path = PROCESSED_ROOT / "sample_images_grid.png"
    # Charts are rendered by Streamlit in app.py; no plotting package is needed.
    chart_path = None
    grid_path = None
    report = {"source_directory": str(source), "processed_directory": str(output),
              "classes": len(df), "valid_images": valid_total, "corrupted_images": corrupt_total,
              "class_distribution_csv": str(csv_path), "class_distribution_chart": str(chart_path),
              "sample_grid": str(grid_path)}
    (DATABASE_DIR / "etl_eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

def train_mobilenetv2(epochs: int = 5, batch_size: int = 16, image_size: int = 224) -> dict:
    """Train MobileNetV2 using a TensorFlow-native image pipeline.

    Avoids Keras' directory loader/Pillow copy-mode edge cases on Streamlit Cloud.
    """
    import tensorflow as tf
    import random

    data_dir = PROCESSED_ROOT / "PlantVillage"
    if not data_dir.exists():
        raise FileNotFoundError("Run PlantVillage image ETL before training MobileNetV2.")

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name != "__MACOSX")
    class_names = [p.name for p in class_dirs]
    if len(class_names) < 2:
        raise ValueError("At least two PlantVillage image classes are required.")

    paths, labels = [], []
    for label, folder in enumerate(class_dirs):
        class_files = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTS
        ]
        if len(class_files) < 2:
            raise ValueError(f"Class '{folder.name}' needs at least two valid images.")
        paths.extend(str(p) for p in class_files)
        labels.extend([label] * len(class_files))

    # Deterministic, class-wise split: every class appears in train and validation.
    rng = random.Random(42)
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    for label in range(len(class_names)):
        pairs = [(p, y) for p, y in zip(paths, labels) if y == label]
        rng.shuffle(pairs)
        split_at = max(1, min(len(pairs) - 1, int(len(pairs) * 0.8)))
        train_pairs, val_pairs = pairs[:split_at], pairs[split_at:]
        train_paths.extend(p for p, _ in train_pairs)
        train_labels.extend(y for _, y in train_pairs)
        val_paths.extend(p for p, _ in val_pairs)
        val_labels.extend(y for _, y in val_pairs)

    def decode_image(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [image_size, image_size])
        image = tf.cast(image, tf.float32)
        return image, tf.one_hot(label, depth=len(class_names))

    def make_dataset(file_paths, file_labels, training):
        ds = tf.data.Dataset.from_tensor_slices((file_paths, file_labels))
        if training:
            ds = ds.shuffle(len(file_paths), seed=42, reshuffle_each_iteration=True)
        ds = ds.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_dataset(train_paths, train_labels, True)
    val_ds = make_dataset(val_paths, val_labels, False)

    # Pretrained MobileNetV2 feature extractor and a trainable classification head.
    base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="leaf_image")
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.25, name="dropout")(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax", name="disease_classes")(x)
    model = tf.keras.Model(inputs, outputs, name="PlantVillage_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(epochs),
        callbacks=callbacks,
        verbose=1,
    )

    model_path = MODEL_DIR / "plantvillage_mobilenetv2.keras"
    model.save(model_path)
    (DATABASE_DIR / "plantvillage_class_indices.json").write_text(
        json.dumps({str(i): name for i, name in enumerate(class_names)}, indent=2),
        encoding="utf-8",
    )
    metrics = {
        "model": "MobileNetV2 transfer learning",
        "epochs": len(history.history.get("accuracy", [])),
        "classes": class_names,
        "training_images": len(train_paths),
        "validation_images": len(val_paths),
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
        "final_training_accuracy": float(history.history["accuracy"][-1]),
        "final_validation_accuracy": float(history.history["val_accuracy"][-1]),
        "final_training_loss": float(history.history["loss"][-1]),
        "final_validation_loss": float(history.history["val_loss"][-1]),
        "model_path": str(model_path),
        "training_curves": None,
    }
    (DATABASE_DIR / "image_model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics

def predict_leaf_image(image_file) -> list[dict]:
    import tensorflow as tf
    model_path = MODEL_DIR / "plantvillage_mobilenetv2.keras"
    class_path = DATABASE_DIR / "plantvillage_class_indices.json"
    if not model_path.exists() or not class_path.exists():
        raise FileNotFoundError("The separate MobileNetV2 image model has not been trained yet. Run PlantVillage Image ETL, then Train MobileNetV2. The Phase 2 Random Forest CSV model is a different model and cannot classify leaf images.")
    model = tf.keras.models.load_model(model_path)
    with Image.open(image_file) as im:
        image = im.convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    probabilities = model.predict(np.expand_dims(array, 0), verbose=0)[0]
    class_map = json.loads(class_path.read_text(encoding="utf-8"))
    indices = np.argsort(probabilities)[::-1][:5]
    return [{"class": class_map[str(int(i))], "confidence": float(probabilities[i])} for i in indices]
