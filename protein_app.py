import os
import cv2
import numpy as np
import tensorflow as tf
import streamlit as st
import json
from pathlib import Path

# reduce TF logging and warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

st.set_page_config(page_title="Automated Protein Localization", layout="wide")

# -----------------------------
# Page: Combined — Overview, Models, Preprocessing (text), Prediction UI
# -----------------------------

# --- Long textual content (project page) ---
PROJECT_MARKDOWN = r"""
# Automated Protein Localization — Preprocessing, Models & Prediction

## Project overview

**Automated Protein Localization in Microscopic Images using Deep Learning**

This project builds a reproducible preprocessing pipeline and UI for the Human Protein Atlas (blue-cell tiles) dataset. The pipeline prepares grayscale microscopy tiles for deep learning by performing validation, normalization, denoising, feature enhancement, augmentation (train only), and class-specific color mapping for visualization.

**Goals**

- Provide a clear, auditable preprocessing pipeline for microscopy tiles.
- Visualize dataset composition and class imbalance.
- Produce a fixed, model-ready dataset (train / valid / test) and a JSON processing report.
- Offer a minimal inference UI to run single-image and folder-level predictions using saved models.

---

## Dataset (summary)

**Source:** Human Protein Atlas — Blue cell tile dataset (Kaggle).

**Original dataset (as provided):**

- Total folders: **19**
- Total images: **248,271**
- Total size: **~3,073 MB**

**Filtered / 70-15-15 split (original provided split):**

- Total folders (across train/valid/test): **57**
- Total images: **248,271** (same images, split)
- Total size: **~3,073 MB**

**10% working subset (used for rapid experimentation / UI):**

- Train: **17,370** images — size ≈ **214.56 MB**
- Valid: **3,716** images — size ≈ **45.16 MB**
- Test: **3,741** images — size ≈ **46.54 MB**
- **Total (10% subset): 24,827 images**

> Tip: the app uses the 10% subset for fast local runs; you can switch to the full split when ready.

---

## What you will see on this page

- **Dataset summary & preprocessing controls** — top-level counts and sizes; options to tune target size, color mapping & augmentation.
- **Model descriptions & results** — summaries for the custom CNN and ResNet50 runs, training metrics and recommendations.
- **Single-image prediction** — upload an image or provide a local path and compare CNN vs ResNet predictions.
- **Folder / class prediction** — provide a folder (single class or parent with class subfolders) to run batch inference and get a downloadable JSON summary.

---

## Preprocessing pipeline (brief)

Every image goes through the following stages (train images may receive augmentation):

1. **Load & validation** — grayscale read, reject tiny or near-uniform images.
2. **Normalization & contrast** — histogram equalization + CLAHE.
3. **Denoising** — Gaussian + bilateral filtering.
4. **Resize** — to chosen target size (e.g., 128×128 or 224×224).
5. **Feature enhancement** — unsharp masking + morphological opening.
6. **Augmentation (train only)** — random rotation, flips, brightness/contrast, noise.
7. **Color mapping** — optional class-index-based colormap for visualization.
8. **Saving & report** — saved to `output_dir/{split}/{class}/` and `preprocessing_report.json`.

(For full code of the preprocessor, use the separate preprocessing module you already have — the UI here documents the controls and offers a placeholder to run the pipeline.)

---

## Model description — Architectures, training, and results

This project includes two model experiments for automated protein localization on the processed 10% subset.

### Common training setup
- **Image size:** `128 × 128` (RGB / 3 channels)
- **Batch size:** `32`
- **Loss:** `categorical_crossentropy`
- **Optimizer:** `Adam` (learning rate `1e-4`)
- **Epochs:** `10` (both experiments)
- **Classes:** `18` protein-localization classes
- **Dataset counts used (10% subset):**
  - Train: **6251** files
  - Validation: **3506** files
  - Test: **3554** files

**Class names:**
`["actin_filaments","aggresome","centrosome","cytosol","endoplasmic_reticulum","golgi_apparatus","intermediate_filaments","microtubules","mitochondria","negative","nuclear_bodies","nuclear_membrane","nuclear_speckles","nucleoli","nucleoli_fibrillar_center","nucleoplasm","plasma_membrane","vesicles"]`

---

### Experiment A — Custom CNN (from-scratch)
**Architecture (stack summary):**
- Conv2D(32) → Conv2D(32) → MaxPool
- Conv2D(64) → Conv2D(64) → MaxPool
- Conv2D(128) → Conv2D(128) → MaxPool
- Conv2D(256) → Conv2D(256) → MaxPool
- Dropout(0.25) → Flatten → Dense(1024, relu) → Dropout(0.4) → Dense(18, softmax)

**Parameters:** ~**10.63M** total params (all trainable).
**Training results (10 epochs):**
- **Train accuracy:** `0.9970`
- **Validation accuracy:** `0.9906`
- **Test accuracy:** `0.9927`

---

### Experiment B — ResNet50 (transfer learning)
**Architecture (transfer learning):**
- Pretrained `ResNet50` (ImageNet weights, `include_top=False`, `pooling='avg'`) as feature extractor (frozen).
- Flatten → Dense(512, relu) → Dense(18, softmax)

**Parameters:** ~**24.65M** total, with ~**1.06M** trainable top-layer params.
**Training results (10 epochs):**
- **Train accuracy:** `0.9989`
- **Validation accuracy:** `0.9812`
- **Test accuracy:** `0.9783`

---

## Notes & recommendations
- Keep original raw data untouched; version processed outputs (e.g., `processed_v1`).
- Save `preprocessing_report.json` for reproducibility.
- Be cautious with deleting rare classes — consider augmentation first.
- For transfer learning, consider unfreezing backbone layers for fine-tuning.
- Use Grad-CAM / saliency maps for explainability.

---

"""

# Render the main markdown in the left column
left, right = st.columns([2,1])
with left:
    st.markdown(PROJECT_MARKDOWN)

# -----------------------------
# Prediction functions — EXACT as provided (kept verbatim)
# -----------------------------

def cnn_predict(image_path,
                model=None,
                model_path=r"D:\10perimg\processed\training_outputs\protein_classifier.keras"):

    # Load model only if not provided (to avoid repeated retracing)
    if model is None:
        model = tf.keras.models.load_model(model_path)

    # Reading Image (same as your code)
    img = cv2.imread(image_path)

    # Preprocess image
    image = tf.keras.preprocessing.image.load_img(image_path, target_size=(128,128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])   # conversion of image to a batch

    # Prediction
    prediction = model.predict(input_arr, verbose=0)
    result_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    class_name = [
        "actin_filaments",
        "aggresome",
        "centrosome",
        "cytosol",
        "endoplasmic_reticulum",
        "golgi_apparatus",
        "intermediate_filaments",
        "microtubules",
        "mitochondria",
        "negative",
        "nuclear_bodies",
        "nuclear_membrane",
        "nuclear_speckles",
        "nucleoli",
        "nucleoli_fibrillar_center",
        "nucleoplasm",
        "plasma_membrane",
        "vesicles"
    ]

    model_prediction = class_name[result_index]
    print("CNN prediction:", model_prediction, "| confidence:", confidence)
    return model_prediction, confidence


def res_net_predict(image_path,
                model=None,
                model_path=r"D:\10perimg\processed\training_outputs\resnet_model.keras"):

    # Load model only if not provided (to avoid repeated retracing)
    if model is None:
        model = tf.keras.models.load_model(model_path)

    # Reading Image (same as your code)
    img = cv2.imread(image_path)

    # Preprocess image
    image = tf.keras.preprocessing.image.load_img(image_path, target_size=(128,128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])   # conversion of image to a batch

    # Prediction
    prediction = model.predict(input_arr, verbose=0)
    result_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    class_name = [
        "actin_filaments",
        "aggresome",
        "centrosome",
        "cytosol",
        "endoplasmic_reticulum",
        "golgi_apparatus",
        "intermediate_filaments",
        "microtubules",
        "mitochondria",
        "negative",
        "nuclear_bodies",
        "nuclear_membrane",
        "nuclear_speckles",
        "nucleoli",
        "nucleoli_fibrillar_center",
        "nucleoplasm",
        "plasma_membrane",
        "vesicles"
    ]

    model_prediction = class_name[result_index]
    print("ResNet prediction:", model_prediction, "| confidence:", confidence)
    return model_prediction, confidence


def compare_models_on_image(image_path,
                            cnn_model_path=r"D:\10perimg\processed\training_outputs\protein_classifier.keras",
                            resnet_model_path=r"D:\10perimg\processed\training_outputs\resnet_model.keras"):
    # load both models once
    cnn_model = tf.keras.models.load_model(cnn_model_path)
    resnet_model = tf.keras.models.load_model(resnet_model_path)

    # Get predictions + confidences using same exact operations, passing model objects
    cnn_pred, cnn_conf = cnn_predict(image_path, model=cnn_model)
    res_pred, res_conf = res_net_predict(image_path, model=resnet_model)

    # Decide which model is "better" for this image by higher confidence
    if cnn_conf > res_conf:
        print("\nResult: CNN has higher confidence on this image.")
        best_model = "CNN"
        best_prediction = cnn_pred
        best_confidence = cnn_conf
    elif res_conf > cnn_conf:
        print("\nResult: ResNet has higher confidence on this image.")
        best_model = "ResNet"
        best_prediction = res_pred
        best_confidence = res_conf
    else:
        print("\nResult: Both models have equal confidence on this image.")
        best_model = "Tie"
        best_prediction = cnn_pred  # arbitrary
        best_confidence = cnn_conf

    print("Best model:", best_model, "| Predicted class:", best_prediction, "| Confidence:", best_confidence)
    return best_model, best_prediction, best_confidence

# -----------------------------
# Batch & folder prediction code (kept verbatim with minor wrapper naming)
# -----------------------------
CNN_MODEL_PATH = r"D:\10perimg\processed\training_outputs\protein_classifier.keras"
RESNET_MODEL_PATH = r"D:\10perimg\processed\training_outputs\resnet_model.keras"
VALID_DIR = r"D:\10perimg\processed\valid"

CLASS_NAMES = [
    "actin_filaments", "aggresome", "centrosome", "cytosol", "endoplasmic_reticulum",
    "golgi_apparatus", "intermediate_filaments", "microtubules", "mitochondria",
    "negative", "nuclear_bodies", "nuclear_membrane",
    "nuclear_speckles", "nucleoli", "nucleoli_fibrillar_center", "nucleoplasm",
    "plasma_membrane", "vesicles"
]

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
VALID_IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# load models once (but allow the exact verbatim predict functions to load too if called without model)
@st.cache_resource
def load_models(cnn_path=CNN_MODEL_PATH, resnet_path=RESNET_MODEL_PATH):
    cnn_m = tf.keras.models.load_model(cnn_path)
    res_m = tf.keras.models.load_model(resnet_path)
    return cnn_m, res_m

cnn_model_cache, resnet_model_cache = None, None
try:
    cnn_model_cache, resnet_model_cache = load_models()
except Exception as e:
    # models might be missing; UI will still allow user to set paths
    print("[WARN] Could not load models at default paths:", e)


def _load_image_as_array(path, target_size=IMG_SIZE):
    img = tf.keras.preprocessing.image.load_img(path, target_size=target_size)
    arr = tf.keras.preprocessing.image.img_to_array(img).astype(np.float32)
    return arr


def predict_batch_on_files(file_paths, model):
    probs_list = []
    for i in range(0, len(file_paths), BATCH_SIZE):
        batch_files = file_paths[i:i+BATCH_SIZE]
        batch_arr = np.stack([_load_image_as_array(p) for p in batch_files], axis=0)
        preds = model.predict(batch_arr, verbose=0)
        probs_list.append(preds)
    if len(probs_list) == 0:
        return np.zeros((0, len(CLASS_NAMES)))
    return np.concatenate(probs_list, axis=0)


def predict_folder(folder_path, true_class_name=None, cnn_model=None, resnet_model=None):
    if true_class_name is None:
        true_class_name = os.path.basename(os.path.normpath(folder_path))

    files = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path)
                    if os.path.isfile(os.path.join(folder_path, f)) and f.lower().endswith(VALID_IMG_EXTS)])

    if len(files) == 0:
        print(f"[WARN] No image files found in {folder_path}")
        return {"folder": folder_path, "count": 0, "files": [], "summary": {}}

    # get probs from both models
    # prefer cached models if provided
    m_cnn = cnn_model if cnn_model is not None else cnn_model_cache
    m_res = resnet_model if resnet_model is not None else resnet_model_cache
    if m_cnn is None or m_res is None:
        # fallback: load from defaults
        m_cnn = tf.keras.models.load_model(CNN_MODEL_PATH)
        m_res = tf.keras.models.load_model(RESNET_MODEL_PATH)

    cnn_probs = predict_batch_on_files(files, m_cnn)
    resnet_probs = predict_batch_on_files(files, m_res)

    cnn_pred_idx = np.argmax(cnn_probs, axis=1)
    res_pred_idx = np.argmax(resnet_probs, axis=1)
    cnn_conf = np.max(cnn_probs, axis=1)
    res_conf = np.max(resnet_probs, axis=1)

    results = []
    correct_cnn = 0
    correct_res = 0
    for i, f in enumerate(files):
        cnn_label = CLASS_NAMES[int(cnn_pred_idx[i])]
        res_label = CLASS_NAMES[int(res_pred_idx[i])]
        is_cnn_correct = (cnn_label == true_class_name)
        is_res_correct = (res_label == true_class_name)
        if is_cnn_correct: correct_cnn += 1
        if is_res_correct: correct_res += 1
        results.append({
            "file": f,
            "cnn_label": cnn_label,
            "cnn_confidence": float(cnn_conf[i]),
            "cnn_correct": bool(is_cnn_correct),
            "resnet_label": res_label,
            "resnet_confidence": float(res_conf[i]),
            "resnet_correct": bool(is_res_correct)
        })

    n = len(files)
    summary = {
        "true_class": true_class_name,
        "n_images": n,
        "cnn_correct_count": int(correct_cnn),
        "resnet_correct_count": int(correct_res),
        "cnn_accuracy": float(correct_cnn / n),
        "resnet_accuracy": float(correct_res / n)
    }

    print(f"Folder: {folder_path} | true_class={true_class_name} | images={n} | "
          f"CNN_acc={summary['cnn_accuracy']:.4f} | ResNet_acc={summary['resnet_accuracy']:.4f}")

    return {"folder": folder_path, "count": n, "files": results, "summary": summary}


def predict_all_valid(valid_dir=VALID_DIR, cnn_model=None, resnet_model=None):
    class_folders = [os.path.join(valid_dir, cls) for cls in CLASS_NAMES]
    overall = {
        "total_images": 0,
        "cnn_correct_total": 0,
        "resnet_correct_total": 0,
        "per_class": {}
    }

    for folder in class_folders:
        if not os.path.isdir(folder):
            print(f"[WARN] Missing folder for class (skipping): {folder}")
            continue
        res = predict_folder(folder, cnn_model=cnn_model, resnet_model=resnet_model)
        s = res["summary"]
        overall["total_images"] += s["n_images"]
        overall["cnn_correct_total"] += s["cnn_correct_count"]
        overall["resnet_correct_total"] += s["resnet_correct_count"]
        overall["per_class"][s["true_class"]] = s

    total = overall["total_images"] if overall["total_images"] > 0 else 1
    overall["cnn_overall_accuracy"] = overall["cnn_correct_total"] / total
    overall["resnet_overall_accuracy"] = overall["resnet_correct_total"] / total

    print("\n=== OVERALL VALIDATION SUMMARY ===")
    print(f"Total images evaluated: {overall['total_images']}")
    print(f"CNN overall accuracy   : {overall['cnn_overall_accuracy']:.4f} "
          f"({overall['cnn_correct_total']}/{overall['total_images']})")
    print(f"ResNet overall accuracy : {overall['resnet_overall_accuracy']:.4f} "
          f"({overall['resnet_correct_total']}/{overall['total_images']})")

    return overall

# -----------------------------
# Streamlit UI: Prediction panel (right column)
# -----------------------------
with right:
    st.header("🔬 Prediction — Single & Batch")
    st.markdown("Use this panel to run single-image prediction or batch folder prediction. Models are editable in the sidebar.")

# Sidebar: model paths and folders
st.sidebar.header("Model & folder settings")
cnn_path = st.sidebar.text_input("CNN model path", value=CNN_MODEL_PATH)
resnet_path = st.sidebar.text_input("ResNet model path", value=RESNET_MODEL_PATH)
valid_dir_input = st.sidebar.text_input("Validation/folder base path", value=VALID_DIR)

# Buttons to (re)load models
if st.sidebar.button("Load models into cache"):
    try:
        cnn_model_cache, resnet_model_cache = load_models(cnn_path, resnet_path)
        st.sidebar.success("Models loaded into cache")
    except Exception as e:
        st.sidebar.error(f"Failed to load models: {e}")

# Single image prediction area
st.subheader("Single-image prediction")
col1, col2 = st.columns([1,2])
with col1:
    uploaded_file = st.file_uploader("Upload image for prediction", type=["png","jpg","jpeg","tif","tiff","bmp"])
    single_path_input = st.text_input("Or enter path to a local image file (server path)")
    run_single = st.button("Run prediction on single image")
with col2:
    preview_placeholder = st.empty()

if run_single:
    img_path = None
    if uploaded_file is not None:
        tmp = Path(st.session_state.get('tmp_dir', './tmp'))
        tmp.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp / uploaded_file.name
        with open(tmp_file, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        img_path = str(tmp_file)
    elif single_path_input:
        img_path = single_path_input
    else:
        st.error("Provide an uploaded image or a local image path.")

    if img_path and os.path.exists(img_path):
        preview_placeholder.image(img_path, caption="Input image", use_column_width=True)
        try:
            best_model, best_prediction, best_conf = compare_models_on_image(img_path, cnn_model_path=cnn_path, resnet_model_path=resnet_path)
            st.success(f"Best model: {best_model} — Predicted: {best_prediction} (confidence: {best_conf:.4f})")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.error("Image path not found: " + str(img_path))

st.markdown("---")
# Folder prediction area
st.subheader("Folder / class prediction")
folder_path = st.text_input("Enter path to a folder containing class subfolders or a single class folder", value=valid_dir_input)
run_folder = st.button("Run batch prediction for folder")

if run_folder:
    if not folder_path:
        st.error("Provide folder path")
    elif not os.path.exists(folder_path):
        st.error("Folder path does not exist on server: " + folder_path)
    else:
        st.info("Starting batch prediction. This may take a while depending on model size and image count.")
        try:
            # if folder_path is a parent containing class subfolders, run predict_all_valid
            is_parent = all(os.path.isdir(os.path.join(folder_path, cls)) for cls in CLASS_NAMES)
            if is_parent:
                overall = predict_all_valid(valid_dir=folder_path)
                st.write("### Overall summary")
                st.json(overall)
                st.download_button("Download overall summary (JSON)", data=json.dumps(overall, indent=2), file_name="batch_prediction_summary.json")
            else:
                # treat as single class folder
                folder_res = predict_folder(folder_path)
                st.write("### Folder summary")
                st.json(folder_res['summary'])
                st.download_button("Download folder results (JSON)", data=json.dumps(folder_res, indent=2), file_name="folder_prediction_results.json")
        except Exception as e:
            st.error(f"Batch prediction failed: {e}")

st.markdown("---")
st.caption("Models & paths are editable in the sidebar. Prediction functions are preserved exactly as provided.")
